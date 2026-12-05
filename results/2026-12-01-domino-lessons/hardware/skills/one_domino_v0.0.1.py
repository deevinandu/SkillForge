"""Stand a fallen domino up on its spot by carrying it with the hand turned sideways, then push it over.

Pick the domino from above (pinching across its short horizontal axis, near one end of its long
axis), carry it to the spot while rotating the hand so the long axis becomes vertical, set it down,
release, back off, then sweep the closed gripper through its top in +x so it falls down the lane.
"""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.grasp import DOWN, quat_to_mat


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def _slerp_step(q0: np.ndarray, q1: np.ndarray, max_ang: float) -> tuple[np.ndarray, float]:
    """Move q0 toward q1 by at most max_ang radians. Returns (quat, remaining angle)."""
    q0 = q0 / np.linalg.norm(q0)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    ang = 2 * np.arccos(min(1.0, d))
    if ang < 1e-6:
        return q1.copy(), 0.0
    f = min(1.0, max_ang / ang)
    th = ang / 2
    q = (np.sin((1 - f) * th) * q0 + np.sin(f * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q), ang


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Scratch:
    name = "scratch"
    version = "0.0.1"

    hover_z = 0.16
    hold_off = 0.012  # tcp this far from the held end of the domino along its long axis
    max_step = 0.02  # metres per command
    max_rot = 0.08  # radians per command
    max_tries = 4

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        spec = task.scene.object(task.success.object)
        self.obj = spec.name
        self.half = np.asarray(spec.size, dtype=float)  # thin, mid, long half extents
        self.spot = np.asarray(task.scene.region("spot_domino_1").center, dtype=float)
        self.stand_z = float(self.half[2])
        self.Rdown = quat_to_mat(DOWN)
        self.phase = "init"
        self.n = 0
        self.tries = 0
        self.samples: list[np.ndarray] = []
        self.plan: dict = {}
        self.log: list[str] = []
        self.q_down = np.asarray(DOWN, dtype=float)
        self.hold_pos = None
        self.push_x = None

    # ------------------------------------------------------------------ helpers

    def _go(self, obs, pos, quat, grip, tol=0.008, ang_tol=0.06, step=None):
        """Command a bounded step toward (pos, quat). Returns (action, arrived)."""
        pos = np.asarray(pos, dtype=float)
        step = self.max_step if step is None else step
        d = pos - obs.ee_pos
        dist = float(np.linalg.norm(d))
        cmd = obs.ee_pos + d * min(1.0, step / dist) if dist > 1e-9 else pos
        q, ang = _slerp_step(np.asarray(obs.ee_quat, dtype=float), np.asarray(quat, dtype=float), self.max_rot)
        arrived = dist < tol and ang < ang_tol
        return Action(mode="ee", ee_pos=cmd, ee_quat=q, gripper=grip), arrived

    def _go_seq(self, obs, wps, grip, **kw):
        pass

    def _next(self, phase):
        self.phase, self.n = phase, 0

    def _tilt(self, obs):
        o = obs.objects[self.obj]
        zax = quat_to_mat(np.asarray(o.quat, dtype=float))[:, 2]
        return float(np.arccos(np.clip(zax[2], -1, 1)))

    def _plan_grasp(self, obs):
        o = obs.objects[self.obj]
        c = np.mean(self.samples, axis=0)
        Rd = quat_to_mat(np.asarray(o.quat, dtype=float))
        l = Rd[:, 2].copy()
        l[2] = 0.0
        l /= max(np.linalg.norm(l), 1e-9)
        # which local axis is vertical decides the pinch (thin or mid axis horizontal)
        vert = int(np.argmax(np.abs(Rd[2, :])))
        a0 = np.arctan2(self.Rdown[1, 0], self.Rdown[0, 0])
        psi_base = np.arctan2(l[1], l[0]) - a0
        cands = []
        for dpsi in (0.0, np.pi):
            R0 = _rz(psi_base + dpsi) @ self.Rdown
            for Rd1 in (np.eye(3), _rz(np.pi)):
                R1 = Rd1 @ Rd.T @ R0
                z1 = R1[:, 2]
                if abs(z1[2]) > 0.3:
                    continue
                score = z1[0] - 0.5 * z1[1] + 0.1 * R0[0, 0] + 0.05 * (R0[1, 0])
                cands.append((score, R0, R1))
        if not cands:
            R0 = _rz(psi_base) @ self.Rdown
            cands = [(0.0, R0, Rd @ Rd.T @ R0)]
        cands.sort(key=lambda c: -c[0])
        # the alternative (opposite-yaw) orientations hit IK limits more often: always take the best
        _, R0, R1 = cands[0]
        l_world = Rd[:, 2]
        h = self.hold_off
        half_vert = float(self.half[vert])
        ee_grasp = c + h * l_world
        ee_grasp[2] = half_vert + 0.004
        ee_grasp[2] = max(ee_grasp[2], 0.012)
        self.plan = dict(R0=R0, R1=R1, q0=_mat_to_quat(R0), q1=_mat_to_quat(R1), ee_grasp=ee_grasp, vert=vert)

    # ------------------------------------------------------------------ main

    def act(self, obs: Observation) -> Action:
        self.n += 1
        p = self.phase
        ee = obs.ee_pos
        if self.obj not in obs.objects:
            return Action(mode="ee", ee_pos=ee.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        opos = np.asarray(obs.objects[self.obj].pos, dtype=float)
        hv = self.hover_z

        if p == "init":
            self.samples.append(opos.copy())
            if self.n >= 6:
                self._plan_grasp(obs)
                self._next("above")
            return Action(mode="ee", ee_pos=ee.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)

        P = self.plan
        if p == "above":
            tgt = np.array([P["ee_grasp"][0], P["ee_grasp"][1], hv])
            a, ok = self._go(obs, tgt, P["q0"], 0.0, tol=0.01)
            if ok or self.n > 150:
                self._next("down")
            return a
        if p == "down":
            tgt = P["ee_grasp"].copy()
            a, ok = self._go(obs, tgt, P["q0"], 0.0, tol=0.004, step=0.01)
            if ok or self.n > 120:
                self._next("close")
            return a
        if p == "close":
            a = Action(mode="ee", ee_pos=P["ee_grasp"].copy(), ee_quat=P["q0"].copy(), gripper=1.0)
            if self.n >= 14:
                self.z_before = float(opos[2])
                self._next("lift")
            return a
        if p == "lift":
            tgt = np.array([ee[0], ee[1], hv])
            tgt[:2] = P["ee_grasp"][:2]
            a, ok = self._go(obs, tgt, P["q0"], 1.0, tol=0.01, step=0.01)
            if ok or self.n > 100:
                held = np.linalg.norm(opos[:2] - ee[:2]) < 0.05 and opos[2] > 0.05
                if held:
                    self._next("carry")
                else:
                    self.tries += 1
                    self.samples = []
                    self._next("reopen")
            return a
        if p == "reopen":
            a = Action(mode="ee", ee_pos=ee.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
            if self.n >= 10:
                self._next("init")
            return a
        if p == "done":
            tgt = np.array([ee[0], ee[1], 0.2])
            a, _ = self._go(obs, tgt, self.q_down, 0.0, step=0.01)
            return a
        h = self.hold_off
        # ee pose so that the held domino's centre is at c_t (hand frame offset is rigid)
        R0, R1 = P["R0"], P["R1"]
        l_world = None
        # offset from ee to domino centre in the hand frame is constant: use the planned grasp
        ee_to_c_hand = R0.T @ (np.mean(self.samples, axis=0) - P["ee_grasp"]) if self.samples else np.zeros(3)
        ee_to_c_hand = R0.T @ (np.array([0, 0, 0.0]) - np.zeros(3)) + ee_to_c_hand
        off_final = R1 @ ee_to_c_hand  # ee -> centre, final orientation

        if p == "carry":
            c_t = np.array([self.spot[0], self.spot[1], self.stand_z + 0.06])
            tgt = c_t - off_final
            a, ok = self._go(obs, tgt, P["q1"], 1.0, tol=0.012, ang_tol=0.08)
            if ok or self.n > 250:
                self._next("lower")
            return a
        if p == "lower":
            # servo the observed domino centre onto the spot while descending
            err = np.array([self.spot[0], self.spot[1], 0.0]) - np.array([opos[0], opos[1], 0.0])
            err = np.clip(err, -0.01, 0.01)
            floor = self.stand_z + 0.002 - off_final[2]
            tgt = np.array([ee[0] + err[0] * 0.5, ee[1] + err[1] * 0.5, max(ee[2] - 0.004, floor)])
            a, _ = self._go(obs, tgt, P["q1"], 1.0, tol=0.003, step=0.006)
            if ee[2] <= floor + 0.002 or self.n > 150:
                self.release_at = ee.copy()
                self._next("release")
            return a
        if p == "release":
            a = Action(mode="ee", ee_pos=self.release_at.copy(), ee_quat=P["q1"].copy(), gripper=0.0)
            if self.n >= 14:
                self._next("back")
            return a
        if p == "back":
            d = P["R1"][:, 2].copy()
            d[2] = 0
            d /= max(np.linalg.norm(d), 1e-9)
            tgt = self.release_at - d * 0.10
            a, ok = self._go(obs, tgt, P["q1"], 0.0, tol=0.01, step=0.01)
            if ok or self.n > 60:
                self._next("rise")
            return a
        if p == "rise":
            tgt = np.array([ee[0], ee[1], hv])
            a, ok = self._go(obs, tgt, P["q1"], 0.0, tol=0.015)
            if ok or self.n > 60:
                if self._tilt(obs) > 0.3 or abs(opos[0] - self.spot[0]) > 0.04 or abs(opos[1] - self.spot[1]) > 0.04:
                    self.tries += 1
                    self.samples = []
                    self._next("init" if self.tries < self.max_tries else "done")
                    self.plan = {}
                    if self.phase == "init":
                        self.plan = {}
                else:
                    self._next("pushpre")
            return a
        if p == "pushpre":
            tgt = np.array([self.spot[0] - 0.09, self.spot[1], hv])
            a, ok = self._go(obs, tgt, self.q_down, 1.0, tol=0.012, ang_tol=0.1)
            if ok or self.n > 200:
                self._next("pushdown")
            return a
        if p == "pushdown":
            tgt = np.array([self.spot[0] - 0.09, self.spot[1], 0.042])
            a, ok = self._go(obs, tgt, self.q_down, 1.0, tol=0.006, step=0.01)
            if ok or self.n > 80:
                self._next("push")
            return a
        if p == "push":
            tx = min(ee[0] + 0.012, self.spot[0] + 0.07)
            tgt = np.array([tx, self.spot[1], 0.042])
            a, _ = self._go(obs, tgt, self.q_down, 1.0, tol=0.004, step=0.012)
            if self._tilt(obs) > 0.7 or self.n > 120:
                self._next("done")
            return a
        # done: lift away
        tgt = np.array([ee[0], ee[1], 0.2])
        a, _ = self._go(obs, tgt, self.q_down, 0.0, step=0.01)
        return a
