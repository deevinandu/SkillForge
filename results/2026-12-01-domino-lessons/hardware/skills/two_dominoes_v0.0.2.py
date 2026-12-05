"""Stand two fallen dominoes by carrying each with a sideways hand, then push the first over.

Per domino: pinch it from above across a short horizontal axis near the top end of its long axis,
lift, rotate the hand rigidly so the domino ends up upright (R1 = Rd1 Rd^T R0), lower it onto the
spot while servoing the observed domino xy, release and back off along the approach axis.
When both stand, push the back one over toward +x with the closed gripper pointing down.
"""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.grasp import DOWN, quat_to_mat


def mat_to_quat(R):
    t = float(np.trace(R))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q, dtype=float)
    return q / np.linalg.norm(q)


def slerp_step(q0, q1, max_ang):
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    d = min(1.0, d)
    ang = 2 * np.arccos(d)
    if ang < 1e-6:
        return q1.copy(), ang
    t = min(1.0, max_ang / ang)
    if ang < 1e-3:
        q = (1 - t) * q0 + t * q1
    else:
        th = ang / 2
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q), ang


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Scratch:
    name = "scratch"
    version = "0.0.2"

    hold_off = 0.012  # tcp distance from the held end of the long axis
    tilt = 1.2
    hover_z = 0.10
    max_step = 0.02
    max_rot = 0.08
    carry_hover = 0.09
    max_attempts = 8

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        names = [o.name for o in task.scene.objects]
        self.names = names
        self.size = {n: np.asarray(task.scene.object(n).size, dtype=float) for n in names}
        spots = {}
        for n in names:
            try:
                spots[n] = np.asarray(task.scene.region("spot_" + n).center, dtype=float)
            except Exception:
                spots[n] = np.asarray(task.scene.object(n).pose.pos, dtype=float)
        order = sorted(names, key=lambda n: -spots[n][0])  # front (far) domino first
        self.order = order
        self.back = order[-1]
        self.place = {}
        for i, n in enumerate(order):
            p = spots[n][:2].copy()
            p[0] += 0.006 if i < len(order) - 1 or len(order) == 1 else -0.01
            self.place[n] = p
        self.f = {}
        self.q = {}
        self.ph = "pick_next"
        self.n = 0
        self.cur = None
        self.pl = None
        self.attempts = {n: 0 for n in names}
        self.staged = set()
        self.nudged = set()
        self.y_lo, self.y_hi = -0.115, 0.165
        self.q_push = mat_to_quat(np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
        self.stage_xy = (0.38, 0.07)
        self.tdir = np.pi / 2
        self.log = []
        self.low_ok = 0
        self.lastcmd = None

    # ------------------------------------------------------------------ helpers
    def _update(self, obs):
        for n, o in obs.objects.items():
            p = np.asarray(o.pos, dtype=float)
            if n not in self.f or np.linalg.norm(p - self.f[n]) > 0.02:
                self.f[n] = p.copy()
            else:
                self.f[n] = 0.6 * self.f[n] + 0.4 * p
            self.q[n] = np.asarray(o.quat, dtype=float)

    def _standing(self, n):
        if n not in self.q:
            return False
        R = quat_to_mat(self.q[n])
        return R[2, 2] > 0.96

    def _go(self, obs, pos, quat, grip, step=None, rot=None):
        step = self.max_step if step is None else step
        rot = self.max_rot if rot is None else rot
        d = np.asarray(pos, dtype=float) - obs.ee_pos
        dist = float(np.linalg.norm(d))
        cmd = obs.ee_pos + d * min(1.0, step / max(dist, 1e-9))
        q, ang = slerp_step(obs.ee_quat, quat, rot)
        self.pos_err = dist
        self.rot_err = ang
        return Action(mode="ee", ee_pos=cmd, ee_quat=q, gripper=float(grip))

    def _set(self, ph):
        self.ph = ph
        self.n = 0
        self.sub = 0
        self.log.append(ph)

    def _plan(self, n):
        Rd = quat_to_mat(self.q[n])
        size = self.size[n]
        c = self.f[n].copy()
        zn = float(np.sum(np.abs(Rd[2, :]) * size))
        if abs(c[2] - zn) < 0.02:
            c[2] = zn
        v = int(np.argmax(np.abs(Rd[2, :])))
        p = 0 if v != 0 else 1
        w = Rd[:, p].copy()
        w[2] = 0.0
        nw = np.linalg.norm(w)
        w = w / nw if nw > 1e-6 else np.array([0.0, 1.0, 0.0])
        h0 = -Rd[:, 2].copy()
        h0[2] = 0.0
        nh = np.linalg.norm(h0)
        h0 = h0 / nh if nh > 1e-6 else np.array([1.0, 0.0, 0.0])
        zh = np.cos(self.tilt) * np.array([0.0, 0.0, -1.0]) + np.sin(self.tilt) * h0
        tgt_y = self.place[n][1]
        Rdn = quat_to_mat(DOWN)
        best = None
        for s in (1.0, -1.0):
            yh = s * w
            xh = np.cross(yh, zh)
            R0 = np.column_stack([xh, yh, zh])
            xh0 = xh.copy()
            xh0[2] = 0.0
            cx0 = float(xh0[0] / max(np.linalg.norm(xh0), 1e-9))
            for yaw in (0.0, np.pi):
                R1 = rz(yaw) @ Rd.T @ R0
                a = R1[:, 2]
                e1 = self._roll_err(R1, np.array([self.place[n][0], self.place[n][1], 0.0]))
                e0 = self._roll_err(R0, c)
                score = 1.5 * cx0 + 1.5 * a[0] - 1.0 * max(a[1], 0.0) - 1.5 * (e0 + e1) / np.pi
                if best is None or score > best[0]:
                    best = (score, R0, R1)
        _, R0, R1 = best
        off = Rd[:, 2] * (size[2] - self.hold_off)
        ee_to_c = -R0.T @ off
        return {"Rd": Rd, "R0": R0, "R1": R1, "q0": mat_to_quat(R0), "q1": mat_to_quat(R1),
                "off": off, "ee_to_c": ee_to_c, "a": R1[:, 2].copy(),
                "place_xy": self.place[n].copy(), "zrest": float(size[2])}

    def _need_stage(self, n):
        Rd = quat_to_mat(self.q[n])
        if abs(Rd[2, 2]) > 0.5:
            return False
        h = Rd[:2, 2]
        h = h / max(np.linalg.norm(h), 1e-9)
        return bool(h[0] * np.cos(self.tdir) + h[1] * np.sin(self.tdir) < 0.7)

    def _plan_stage(self, n):
        """Re-lay the domino flat at a staging spot with its long axis along +y (hand tilt then points -y)."""
        Rd = quat_to_mat(self.q[n])
        size = self.size[n]
        v = int(np.argmax(np.abs(Rd[2, :])))
        p = 0 if v != 0 else 1
        w = Rd[:, p].copy()
        w[2] = 0.0
        w = w / max(np.linalg.norm(w), 1e-9)
        zh = np.array([0.0, 0.0, -1.0])
        psi = np.arctan2(Rd[1, 2], Rd[0, 2])
        d = (self.tdir - psi + np.pi) % (2 * np.pi) - np.pi

        def wrap(a):
            return (a + np.pi) % (2 * np.pi) - np.pi

        best = None
        for s in (1.0, -1.0):
            xh = np.cross(s * w, zh)
            y0 = np.arctan2(xh[1], xh[0])
            worst = max(abs(wrap(y0)), abs(wrap(y0 + d)))
            if best is None or worst < best[0]:
                best = (worst, np.column_stack([xh, s * w, zh]))
        R0 = best[1]
        R1 = rz(d) @ R0
        off = Rd[:, 2] * (size[2] - self.hold_off)
        ee_to_c = -R0.T @ off
        zn = float(np.sum(np.abs(Rd[2, :]) * size))
        return {"Rd": Rd, "R0": R0, "R1": R1, "q0": mat_to_quat(R0), "q1": mat_to_quat(R1),
                "off": off, "ee_to_c": ee_to_c, "a": R1[:, 2].copy(),
                "place_xy": np.array(self.stage_xy), "zrest": zn}

    @staticmethod
    def _roll_err(Rh, where):
        """Angle between the hand x axis and the neutral one (radial direction projected off the approach)."""
        a, x = Rh[:, 2], Rh[:, 0]
        r = np.array([where[0], where[1], 0.0])
        r = r / max(np.linalg.norm(r), 1e-9)
        pr = r - float(r @ a) * a
        if np.linalg.norm(pr) < 0.3:
            up = np.array([0.0, 0.0, 1.0])
            pr = up - float(up @ a) * a
        pr = pr / np.linalg.norm(pr)
        return float(np.arccos(np.clip(float(x @ pr), -1.0, 1.0)))

    def _grasp_pos(self, n):
        pl = self.pl
        c = self.f[n].copy()
        zn = float(np.sum(np.abs(pl["Rd"][2, :]) * self.size[n]))
        if abs(c[2] - zn) < 0.02:
            c[2] = zn
        g = c + pl["off"]
        g[2] = max(g[2], 0.011)
        return g

    def _bottom(self, n):
        R = quat_to_mat(self.q[n])
        return float(self.f[n][2] - np.sum(np.abs(R[2, :]) * self.size[n]))

    # ------------------------------------------------------------------ main
    def act(self, obs: Observation) -> Action:
        self._update(obs)
        self.n += 1
        ph = self.ph
        ee = obs.ee_pos

        if ph == "pick_next":
            nxt = None
            for n in self.order:
                if not self._standing(n):
                    nxt = n
                    break
            if nxt is None:
                self._set("p_hover")
                return self.act_hold(obs, 0.0)
            if self.attempts[nxt] >= self.max_attempts:
                self._set("p_hover")
                return self.act_hold(obs, 0.0)
            self.cur = nxt
            yd = float(self.f[nxt][1])
            if nxt not in self.nudged and (yd < self.y_lo or yd > self.y_hi) and abs(quat_to_mat(self.q[nxt])[2, 2]) < 0.5:
                self.nudged.add(nxt)
                sgn = 1.0 if yd < 0 else -1.0
                self.nz = {"x": float(self.f[nxt][0]), "y0": yd - sgn * 0.03, "y1": -0.10 if yd < 0 else 0.15}
                self._set("n_hover")
                return self.act_hold(obs, 1.0)
            if nxt not in self.staged and self._need_stage(nxt):
                self.staged.add(nxt)
                self.pl = self._plan_stage(nxt)
            else:
                self.attempts[nxt] += 1
                self.pl = self._plan(nxt)
            self._set("hover")
            return self.act_hold(obs, 0.0)

        n = self.cur
        pl = self.pl

        if ph == "hover":
            g = self._grasp_pos(n)
            tgt = np.array([g[0], g[1], self.hover_z])
            act = self._go(obs, tgt, pl["q0"], 0.0)
            if (self.pos_err < 0.012 and self.rot_err < 0.05) or self.n > 300:
                self._set("descend")
            return act
        if ph.startswith("n_"):
            z = self.nz
            qp = self.q_push
            if ph == "n_hover":
                act = self._go(obs, np.array([z["x"], z["y0"], 0.12]), qp, 1.0)
                if (self.pos_err < 0.012 and self.rot_err < 0.05) or self.n > 300:
                    self._set("n_low")
            elif ph == "n_low":
                act = self._go(obs, np.array([z["x"], z["y0"], 0.013]), qp, 1.0, step=0.01)
                if self.pos_err < 0.006 or self.n > 100:
                    self._set("n_push")
            elif ph == "n_push":
                act = self._go(obs, np.array([z["x"], z["y1"], 0.013]), qp, 1.0, step=0.006)
                if self.pos_err < 0.006 or self.n > 150:
                    self._set("n_up")
            else:
                act = self._go(obs, np.array([ee[0], ee[1], 0.16]), qp, 1.0, step=0.015)
                if ee[2] > 0.14 or self.n > 60:
                    self._set("settle")
            return act
        if ph == "descend":
            g = self._grasp_pos(n)
            xy_err = float(np.linalg.norm(g[:2] - ee[:2]))
            z = g[2] if xy_err < 0.006 else max(ee[2] - 0.0, g[2])
            if xy_err >= 0.006:
                z = ee[2]
            tgt = np.array([g[0], g[1], z])
            act = self._go(obs, tgt, pl["q0"], 0.0, step=0.01)
            if (np.linalg.norm(g - ee) < 0.005) or self.n > 200:
                self._set("close")
                self.hold_at = ee.copy()
                self.c0z = float(self.f[n][2])
            return act
        if ph == "close":
            act = Action(mode="ee", ee_pos=self.hold_at, ee_quat=pl["q0"], gripper=1.0)
            if self.n >= 14:
                self._set("lift")
                self.lift_xy = ee[:2].copy()
            return act
        if ph == "lift":
            tgt = np.array([self.lift_xy[0], self.lift_xy[1], 0.11])
            act = self._go(obs, tgt, pl["q0"], 1.0, step=0.01)
            if self.n > 6 and obs.gripper_width < 0.004:
                self._set("reopen")
                return act
            if abs(ee[2] - 0.11) < 0.01 or self.n > 100:
                d = float(np.linalg.norm(self.f[n] - ee))
                if d > 0.06 or obs.gripper_width < 0.004:
                    self._set("reopen")
                else:
                    self._set("carry")
            return act
        if ph == "reopen":
            act = Action(mode="ee", ee_pos=ee.copy(), ee_quat=obs.ee_quat, gripper=0.0)
            if self.n >= 10:
                self._set("rise_open")
            return act
        if ph == "rise_open":
            tgt = np.array([ee[0], ee[1], 0.18])
            act = self._go(obs, tgt, DOWN, 0.0, step=0.015)
            if ee[2] > 0.16 or self.n > 60:
                self._set("pick_next")
            return act
        if ph == "carry":
            tx, ty = pl["place_xy"]
            c_t = np.array([tx, ty, pl["zrest"] + 0.003 + self.carry_hover])
            tgt = c_t - pl["R1"] @ pl["ee_to_c"]
            d = float(np.linalg.norm(self.f[n] - ee))
            if d > 0.07 and self.n > 5:
                self._set("reopen")
                return self.act_hold(obs, 1.0)
            act = self._go(obs, tgt, pl["q1"], 1.0)
            if (self.pos_err < 0.01 and self.rot_err < 0.03) or self.n > 300:
                self._set("lower")
                self.low_ok = 0
            return act
        if ph == "lower":
            tx, ty = pl["place_xy"]
            c = self.f[n]
            exy = np.array([tx, ty]) - c[:2]
            step_xy = np.clip(0.5 * exy, -0.006, 0.006)
            bot = self._bottom(n)
            dz = np.clip(0.5 * (0.004 - bot), -0.008, 0.008)
            if bot > 0.04:
                dz = -0.008
            tgt = np.array([ee[0] + step_xy[0], ee[1] + step_xy[1], ee[2] + dz])
            act = self._go(obs, tgt, pl["q1"], 1.0, step=0.02)
            d = float(np.linalg.norm(self.f[n] - ee))
            if d > 0.07 and self.n > 5:
                self._set("reopen")
                return act
            if bot < 0.008 and np.linalg.norm(exy) < 0.006:
                self.low_ok += 1
            else:
                self.low_ok = 0
            if self.low_ok >= 3 or self.n > 300:
                self._dbg(n, obs, "REL")
                self._set("release")
                self.hold_at = ee.copy()
            return act
        if ph == "release":
            act = Action(mode="ee", ee_pos=self.hold_at, ee_quat=pl["q1"], gripper=0.0)
            if self.n >= 14:
                self._dbg(n, obs, "OPEN")
                self._set("backoff")
                self.back_from = ee.copy()
            return act
        if ph == "backoff":
            tgt = self.back_from - pl["a"] * 0.10
            act = self._go(obs, tgt, pl["q1"], 0.0, step=0.01)
            if self.pos_err < 0.01 or self.n > 60:
                self._set("rise")
            return act
        if ph == "rise":
            tgt = np.array([ee[0], ee[1], 0.2])
            act = self._go(obs, tgt, pl["q1"], 0.0, step=0.015)
            if ee[2] > 0.18 or self.n > 60:
                self._set("settle")
            return act
        if ph == "settle":
            act = Action(mode="ee", ee_pos=ee.copy(), ee_quat=obs.ee_quat, gripper=0.0)
            if self.n >= 8:
                self._dbg(n, obs, "SETTLED")
                self._set("pick_next")
            return act

        # ---- push the back domino over toward +x with the closed gripper pointing down
        b = self.back
        c = self.f[b]
        if ph == "p_hover":
            tgt = np.array([c[0] - 0.07, c[1], 0.15])
            act = self._go(obs, tgt, DOWN, 1.0)
            if (self.pos_err < 0.01 and self.rot_err < 0.05) or self.n > 300:
                self._set("p_low")
            return act
        if ph == "p_low":
            tgt = np.array([c[0] - 0.04, c[1], 0.043])
            act = self._go(obs, tgt, DOWN, 1.0, step=0.012)
            if self.pos_err < 0.006 or self.n > 150:
                self._set("p_push")
                self.push_x = c[0]
            return act
        if ph == "p_push":
            tgt = np.array([self.push_x + 0.035, c[1], 0.043])
            act = self._go(obs, tgt, DOWN, 1.0, step=0.012)
            if self.pos_err < 0.006 or self.n > 120:
                self._set("p_end")
            return act
        if ph == "p_end":
            tgt = np.array([ee[0], ee[1], 0.2])
            return self._go(obs, tgt, DOWN, 1.0, step=0.02)
        return self.act_hold(obs, 0.0)

    def _dbg(self, n, obs, tag):
        self.log.append("%s[%s %s q%s ee%s]" % (tag, n[-1], np.round(obs.objects[n].pos, 3).tolist(),
                                                 np.round(obs.objects[n].quat, 2).tolist(), np.round(obs.ee_pos, 3).tolist()))

    def act_hold(self, obs, grip):
        return Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=float(grip))
