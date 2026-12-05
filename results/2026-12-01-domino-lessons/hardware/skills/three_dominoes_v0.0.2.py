"""Rebuild fallen dominoes: pinch each, carry it rigidly to upright on its spot, then push the row."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.grasp import DOWN, quat_to_mat


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def slerp_step(q0, q1, max_ang):
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    d = min(1.0, d)
    ang = 2 * np.arccos(d)
    if ang < 1e-6:
        return q1.copy(), ang
    f = min(1.0, max_ang / ang)
    th = np.arccos(d)
    if th < 1e-6:
        return q1.copy(), ang
    q = (np.sin((1 - f) * th) * q0 + np.sin(f * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q), ang


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def roll_pen(R):
    a = R[:, 2]
    ex = np.array([1.0, 0, 0])
    xn = ex - np.dot(ex, a) * a
    if np.linalg.norm(xn) < 0.2:
        ey = np.array([0, 1.0, 0])
        xn = ey - np.dot(ey, a) * a
    xn = unit(xn)
    return 1.0 - float(np.dot(R[:, 0], xn))


class Scratch:
    name = "scratch"
    version = "0.0.2"

    tilt = 0.9
    hold_off = 0.012
    hover_z = 0.10
    carry_hover = 0.09
    max_step = 0.02
    max_rot = 0.08
    max_attempts = 8
    phase_timeout = 160
    stage_x = 0.55
    stage_y = 0.09
    stage_phi = -np.pi / 2
    stand_dz = 0.0
    stage_min = 2.0

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        sc = task.scene
        names = [o.name for o in sc.objects if not o.fixed]
        self.spot = {}
        for n in names:
            r = sc.region("spot_" + n)
            self.spot[n] = np.array(r.center, float)
        self.order = sorted(names, key=lambda n: -self.spot[n][0])
        self.log = []
        self.size = {n: np.array(sc.object(n).size, float) for n in names}
        self.tcen = {}
        for i, n in enumerate(self.order):
            dx = -0.014 if i == len(self.order) - 1 else 0.006
            s = self.spot[n]
            self.tcen[n] = np.array([s[0] + dx, s[1], self.size[n][2]])
        self.pos = {}
        self.attempts = {n: 0 for n in names}
        self.flattened = set()
        self.staged = set()
        self.mode = "stand"
        self.integ = np.zeros(2)
        self.phase = "pick_next"
        self.cnt = 0
        self.cur = None
        self.log = []
        self.q_cmd = None
        self.ee_to_c = None
        self.park = None

    # ---------------------------------------------------------------- helpers
    def _update(self, obs):
        for n, o in obs.objects.items():
            p = np.asarray(o.pos, float)
            if n in self.pos and np.linalg.norm(p - self.pos[n]) < 0.02:
                self.pos[n] = 0.6 * self.pos[n] + 0.4 * p
            else:
                self.pos[n] = p.copy()

    def _rot(self, obs, n):
        return quat_to_mat(np.asarray(obs.objects[n].quat, float))

    def _standing(self, obs, n):
        return self._rot(obs, n)[2, 2] > 0.9

    def _goto(self, obs, tgt, q, grip, step=None, rot=None):
        step = self.max_step if step is None else step
        rot = self.max_rot if rot is None else rot
        d = tgt - obs.ee_pos
        dist = float(np.linalg.norm(d))
        self.last_goto = (np.round(tgt, 3).tolist(), np.round(obs.ee_pos, 3).tolist(), round(dist, 3), np.round(q, 2).tolist(), np.round(obs.ee_quat, 2).tolist())
        pos = obs.ee_pos + d * min(1.0, step / (dist + 1e-9))
        qn, ang = slerp_step(obs.ee_quat, q, rot)
        if tgt[1] < -0.04 and ang > 0.2 and obs.ee_pos[1] > -0.03:
            pos = obs.ee_pos.copy()
        return Action(mode="ee", ee_pos=pos, ee_quat=qn, gripper=grip), dist, ang

    def _set(self, ph):
        self.phase = ph
        self.cnt = 0
        self.log.append(ph[:4] + (str(self.cur)[-1] if self.cur else "") + self.mode[:2])

    # ---------------------------------------------------------------- grasp planning
    def _plan(self, obs, n):
        p = self.pos[n].copy()
        R = self._rot(obs, n)
        hx, hy, hz = self.size[n]
        bx, by, bz = R[:, 0], R[:, 1], R[:, 2]
        if abs(bx[2]) < abs(by[2]):
            c_b, n_b = bx, by
        else:
            c_b, n_b = by, bx
        n_down = -np.sign(n_b[2] if abs(n_b[2]) > 1e-6 else 1.0) * n_b
        a = unit(np.cos(self.tilt) * n_down - np.sin(self.tilt) * bz)
        zrest = abs(bx[2]) * hx + abs(by[2]) * hy + abs(bz[2]) * hz
        tcp = p + bz * (hz - self.hold_off)
        tcp[2] = zrest + self.stand_dz
        cands = []
        for sg in (1.0, -1.0):
            y = sg * c_b
            x = np.cross(y, a)
            R0 = np.stack([x, y, a], axis=1)
            for yaw in (0.0, np.pi):
                Rd1 = rz(yaw)
                R1 = Rd1 @ R.T @ R0
                a1 = R1[:, 2]
                sc = 3.0 * (roll_pen(R0) + roll_pen(R1))
                sc += 0.4 * max(a[1], 0) + 0.4 * max(a1[1], 0) + 3.0 * max(-a1[0], 0.0)
                if p[1] < -0.08:
                    sc += 1.0 * abs(R0[1, 1])
                if p[1] > 0.12:
                    sc += 0.3 * abs(R0[1, 1])
                cands.append((sc, R0, Rd1))
        cands.sort(key=lambda c: c[0])
        _, R0, Rd1 = cands[(self.attempts[n] - 1) % len(cands)]
        self.mode = "stand"
        self.R0 = R0
        self.Rd1 = Rd1
        self.q0 = mat_to_quat(R0)
        self.tcp_g = tcp
        self.tc = self.tcen[n].copy()
        self.half_v = hz
        self.carry_h = self.carry_hover
        self.tc_hold = self.hold_off

    def _plan_stage(self, obs, n):
        """Straight-down pinch of a flat domino, re-lay it with its long axis along +y."""
        p = self.pos[n].copy()
        R = self._rot(obs, n)
        hx, hy, hz = self.size[n]
        by, bz = R[:, 1], R[:, 2]
        a = np.array([0.0, 0.0, -1.0])
        phi = float(np.arctan2(bz[1], bz[0]))
        dlt = self.stage_phi - phi
        dlt = (dlt + np.pi) % (2 * np.pi) - np.pi
        cands = []
        for cd, w in ((by, 0.0), (bz, 0.3)):
            for sg in (1.0, -1.0):
                y = sg * cd
                y = unit(np.array([y[0], y[1], 0.0]))
                x = np.cross(y, a)
                R0 = np.stack([x, y, a], axis=1)
                R1s = rz(dlt) @ R0
                side = 8.0 * abs(R0[1, 1]) if p[1] < -0.04 else 0.0
                cands.append((roll_pen(R0) + roll_pen(R1s) + w + side, R0))
        cands.sort(key=lambda c: c[0])
        R0 = cands[(self.attempts[n] - 1) % len(cands)][1]
        self.mode = "stage"
        self.R0 = R0
        self.Rd1 = rz(dlt) @ R
        self.q0 = mat_to_quat(R0)
        tcp = p.copy()
        tcp[2] = hx + 0.004
        self.tcp_g = tcp
        self.tc = np.array([self.stage_x, self.stage_y, hx])
        self.half_v = hx
        self.carry_h = 0.06
        self.tc_hold = None

    def _grasp_point(self, obs, n):
        R = self._rot(obs, n)
        hz = self.size[n][2]
        if self.mode == "stage":
            tcp = self.pos[n].copy()
            tcp[2] = self.tcp_g[2]
            return tcp
        tcp = self.pos[n] + R[:, 2] * (hz - self.hold_off)
        tcp[2] = self.tcp_g[2]
        return tcp

    # ---------------------------------------------------------------- main
    def act(self, obs: Observation) -> Action:
        self._update(obs)
        if obs.t > 1e9:
            raise RuntimeError("DBG " + " ".join(f"{k[-1]}:{np.round(v[:2],2).tolist()}" for k, v in self.dbg0.items()) + " | " + str(self.dbg_ab[:2]))
        if not hasattr(self, "dbg0"):
            self.dbg0 = {k: v.copy() for k, v in self.pos.items()}
        if self.park is None:
            self.park = obs.ee_pos.copy()
        self.cnt += 1
        ph = self.phase
        ee = obs.ee_pos
        if ph != "pick_next" and ph != "done" and self.cnt > self.phase_timeout and not ph.startswith("push"):
            self._abort()
            ph = self.phase
        return getattr(self, "_ph_" + ph)(obs)

    def _abort(self):
        self.dbg_ab = getattr(self, "dbg_ab", []) + [(self.phase, self.mode, str(self.cur)[-1], np.round(self.tcp_g, 3).tolist(), np.round(self.pos[self.cur], 3).tolist(), self.attempts[self.cur], self.log[-6:])]
        if self.cur is not None:
            self.attempts[self.cur] += 1
        self._set("recover")

    def _ph_pick_next(self, obs):
        for n in self.order:
            if n not in obs.objects:
                continue
            if self._standing(obs, n):
                continue
            if self.attempts[n] >= self.max_attempts:
                continue
            self.cur = n
            R = self._rot(obs, n)
            if abs(R[2, 1]) > 0.7 and n not in self.flattened:
                self.flattened.add(n)
                self._start_flatten(obs, n)
                self._set("fl_hover")
                return self._ph_fl_hover(obs)
            self.attempts[n] += 1
            if abs(R[2, 0]) > 0.7 and R[1, 2] < self.stage_min and n not in self.staged:
                self.staged.add(n)
                self._plan_stage(obs, n)
            else:
                self._plan(obs, n)
            self.integ = np.zeros(2)
            self._set("hover")
            return self._ph_hover(obs)
        self._set("push_hover")
        return self._ph_push_hover(obs)

    def _ph_hover(self, obs):
        n = self.cur
        g = self._grasp_point(obs, n)
        tgt = g + np.array([0, 0, self.hover_z])
        # rise first if low
        if obs.ee_pos[2] < 0.12 and np.linalg.norm(obs.ee_pos[:2] - tgt[:2]) > 0.05:
            tgt2 = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.18])
            act, _, _ = self._goto(obs, tgt2, obs.ee_quat, 0.0)
            return act
        act, dist, ang = self._goto(obs, tgt, self.q0, 0.0)
        if dist < 0.02 and (ang < 0.15 or (ang < 0.45 and self.cnt > 40)):
            self._set("descend")
        return act

    def _ph_descend(self, obs):
        n = self.cur
        g = self._grasp_point(obs, n)
        err = g[:2] - obs.ee_pos[:2]
        exy = float(np.linalg.norm(err))
        self.integ = np.clip(self.integ + 0.15 * err, -0.02, 0.02)
        tgt = np.array([g[0] + self.integ[0], g[1] + self.integ[1], obs.ee_pos[2]])
        if exy < 0.008:
            tgt[2] = max(g[2], obs.ee_pos[2] - 0.01)
        act, dist, ang = self._goto(obs, tgt, self.q0, 0.0, step=0.012)
        if exy < 0.008 and abs(obs.ee_pos[2] - g[2]) < 0.004:
            self._set("close")
        return act

    def _ph_close(self, obs):
        act = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=self.q0, gripper=1.0)
        if self.cnt >= 14:
            self.lift_xy = obs.ee_pos[:2].copy()
            self._set("lift")
        return act

    def _ph_lift(self, obs):
        tgt = np.array([self.lift_xy[0], self.lift_xy[1], 0.12])
        act, dist, ang = self._goto(obs, tgt, self.q0, 1.0, step=0.012)
        if dist < 0.01:
            n = self.cur
            far = float(np.linalg.norm(self.pos[n] - obs.ee_pos))
            if obs.gripper_width < 0.004 or far > 0.06:
                self.log.append("miss")
                self._set("recover")
                return act
            Rh = quat_to_mat(obs.ee_quat)
            Rd = self._rot(obs, n)
            self.ee_to_c = Rh.T @ (self.pos[n] - obs.ee_pos)
            self.R1 = self.Rd1 @ Rd.T @ Rh
            self.q1 = mat_to_quat(self.R1)
            self._set("carry")
        return act

    def _tcp_for(self, c):
        return c - self.R1 @ self.ee_to_c

    def _ph_carry(self, obs):
        n = self.cur
        c = self.tc + np.array([0, 0, self.carry_h])
        tgt = self._tcp_for(c)
        act, dist, ang = self._goto(obs, tgt, self.q1, 1.0)
        if self._lost(obs):
            return self._lost_act(obs)
        if dist < 0.015 and (ang < 0.12 or (ang < 0.45 and self.cnt > 40)):
            self._set("lower")
            self.ok = 0
        return act

    def _lost(self, obs):
        n = self.cur
        return float(np.linalg.norm(self.pos[n] - obs.ee_pos)) > 0.08

    def _lost_act(self, obs):
        self.attempts[self.cur] += 0
        self._set("recover")
        return Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)

    def _ph_lower(self, obs):
        n = self.cur
        hz = self.half_v
        t = self.tc
        p = self.pos[n]
        exy = t[:2] - p[:2]
        dxy = np.clip(0.5 * exy, -0.006, 0.006)
        bottom = p[2] - hz
        dz = float(np.clip(0.5 * (0.004 - bottom), -0.008, 0.008))
        # when xy error is large do not descend
        if np.linalg.norm(exy) > 0.012:
            dz = max(dz, 0.0) if bottom < 0.03 else dz
        tgt = obs.ee_pos + np.array([dxy[0], dxy[1], dz])
        act, _, _ = self._goto(obs, tgt, self.q1, 1.0, step=0.02)
        if self._lost(obs):
            return self._lost_act(obs)
        if bottom < 0.008 and np.linalg.norm(exy) < 0.006:
            self.ok += 1
        else:
            self.ok = 0
        if self.ok >= 3:
            self._set("open")
        return act

    def _ph_open(self, obs):
        act = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=self.q1, gripper=0.0)
        if self.cnt >= 14:
            self.rel = obs.ee_pos.copy()
            self._set("backoff")
        return act

    def _ph_backoff(self, obs):
        a1 = self.R1[:, 2]
        tgt = self.rel - 0.10 * a1
        act, dist, ang = self._goto(obs, tgt, self.q1, 0.0, step=0.015)
        if dist < 0.01:
            self._set("rise")
        return act

    def _ph_rise(self, obs):
        tgt = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.20])
        q = obs.ee_quat if obs.ee_pos[1] < -0.04 else DOWN
        act, dist, ang = self._goto(obs, tgt, q, 0.0)
        if dist < 0.01:
            self._set("wait")
        return act

    def _ph_wait(self, obs):
        act = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        if self.cnt >= 8:
            self._set("pick_next")
        return act

    def _ph_recover(self, obs):
        tgt = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.18])
        q = obs.ee_quat if obs.ee_pos[1] < -0.04 else DOWN
        act, dist, ang = self._goto(obs, tgt, q, 0.0)
        if self.cnt < 10:
            act = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        elif dist < 0.01 or self.cnt > 60:
            self._set("pick_next")
        return act

    # ---------------------------------------------------------------- push
    def _ph_push_hover(self, obs):
        n = self.order[-1]
        p = self.pos.get(n, self.tcen[n])
        tgt = np.array([p[0] - 0.07, p[1], 0.15])
        if obs.ee_pos[2] < 0.12 and np.linalg.norm(obs.ee_pos[:2] - tgt[:2]) > 0.05:
            tgt2 = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.18])
            act, _, _ = self._goto(obs, tgt2, obs.ee_quat, 1.0)
            return act
        act, dist, ang = self._goto(obs, tgt, DOWN, 1.0)
        if dist < 0.01 and ang < 0.05:
            self._set("push_drop")
        return act

    def _ph_push_drop(self, obs):
        n = self.order[-1]
        p = self.pos[n]
        tgt = np.array([p[0] - 0.04, p[1], 0.043])
        act, dist, ang = self._goto(obs, tgt, DOWN, 1.0, step=0.015)
        if dist < 0.006:
            self.push_x = p[0] + 0.035
            self._set("push")
        return act

    def _ph_push(self, obs):
        tgt = np.array([self.push_x, obs.ee_pos[1], 0.043])
        act, dist, ang = self._goto(obs, tgt, DOWN, 1.0, step=0.012)
        if dist < 0.006 or self.cnt > 80:
            self._set("push_rise")
        return act

    def _ph_push_rise(self, obs):
        tgt = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.2])
        act, dist, ang = self._goto(obs, tgt, DOWN, 1.0)
        if dist < 0.01:
            self._set("done")
        return act

    def _ph_done(self, obs):
        return Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)

    # ---------------------------------------------------------------- flatten side-lying dominoes
    def _start_flatten(self, obs, n):
        p = self.pos[n].copy()
        R = self._rot(obs, n)
        d = R[:, 0].copy()
        d[2] = 0.0
        d = unit(d)
        e1 = p[1] + 0.06 * d[1]
        e2 = p[1] - 0.06 * d[1]
        if abs(e2) < abs(e1):
            d = -d
        self.fl_dir = d
        self.fl_start = np.array([p[0] - 0.03 * d[0], p[1] - 0.03 * d[1], 0.022])
        self.fl_end = np.array([p[0] + 0.035 * d[0], p[1] + 0.035 * d[1], 0.022])
        yaw = 0.0 if p[1] > -0.05 else np.pi / 2
        self.fl_q = mat_to_quat(rz(yaw) @ quat_to_mat(DOWN))

    def _ph_fl_hover(self, obs):
        tgt = self.fl_start + np.array([0, 0, 0.10])
        if obs.ee_pos[2] < 0.12 and np.linalg.norm(obs.ee_pos[:2] - tgt[:2]) > 0.05:
            tgt2 = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.16])
            act, _, _ = self._goto(obs, tgt2, obs.ee_quat, 1.0)
            return act
        act, dist, ang = self._goto(obs, tgt, self.fl_q, 1.0)
        if dist < 0.02 and ang < 0.15:
            self._set("fl_drop")
        return act

    def _ph_fl_drop(self, obs):
        act, dist, ang = self._goto(obs, self.fl_start, self.fl_q, 1.0, step=0.012)
        if dist < 0.006:
            self._set("fl_push")
        return act

    def _ph_fl_push(self, obs):
        act, dist, ang = self._goto(obs, self.fl_end, self.fl_q, 1.0, step=0.008)
        if dist < 0.006 or self.cnt > 60:
            self._set("fl_rise")
        return act

    def _ph_fl_rise(self, obs):
        tgt = np.array([obs.ee_pos[0], obs.ee_pos[1], 0.16])
        act, dist, ang = self._goto(obs, tgt, self.fl_q, 1.0)
        if dist < 0.01:
            self._set("pick_next")
        return act
