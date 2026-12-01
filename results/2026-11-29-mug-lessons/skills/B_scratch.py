"""Hang a mug by its handle on an inclined peg: rim pinch, turn to the peg, thread, lower, release."""

from __future__ import annotations

import math

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _quat(R: np.ndarray) -> np.ndarray:
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    _, v = np.linalg.eigh(K)
    x, y, z, w = v[:, -1]
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


_DOWN = np.diag([1.0, -1.0, -1.0])  # tool z down, fingers close along tool y


class Scratch:
    name = "scratch"
    version = "0.0.1"

    grasp_depth = 0.035  # TCP below the rim
    preshape = 0.4  # 48 mm opening: the inner finger stays clear of the far wall
    turn_rate = 0.8  # rad/s
    wrist_limit = 2.0  # rad from the starting wrist yaw
    carry_z = 0.37
    pre_d = -0.035  # hole position along the peg, measured inward from the tip
    end_d = 0.018  # shallow: the hand clears the post and side peg, the mug slides down by itself
    lower = 0.025

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        mug = task.scene.object(task.success.object)
        peg = task.scene.object(task.success.support)
        self.mug_name = mug.name
        self.R_o, self.half, wall = mug.size
        hd = mug.mug_handle()
        # centre of the handle opening in the mug frame
        self.hole = np.array([self.R_o + (hd.reach - 2 * hd.radius) / 2, 0.0, (hd.top + hd.bottom) / 2])
        self.rim_r = self.R_o - wall / 2
        axis = _mat(peg.pose.quat)[:, 2]
        if axis[2] < 0:
            axis = -axis
        self.tip = np.array(peg.pose.pos) + peg.size[1] * axis
        self.u = axis  # from the post out to the tip
        self.across = math.atan2(axis[1], axis[0])
        self.home_yaw = None
        self.attempts = 0
        self.good = self.bad = self.wait = 0
        self.log: list[str] = []
        self._start("plan")

    # ------------------------------------------------------------ helpers
    def _start(self, phase: str) -> None:
        self.phase = phase
        self.k = 0

    def _peg(self, d: float) -> np.ndarray:
        return self.tip - d * self.u

    def _move(self, goal: np.ndarray, speed: float) -> np.ndarray:
        step = goal - self.sp
        n = float(np.linalg.norm(step))
        m = speed / self.task.control_hz
        self.sp = goal.copy() if n <= m else self.sp + step * (m / n)
        return self.sp

    def _there(self, obs, goal, tol=0.008, patience=40) -> bool:
        if np.linalg.norm(self.sp - goal) > 1e-6:
            self.wait = 0
            return False
        self.wait += 1
        return np.linalg.norm(obs.ee_pos - goal) < tol or self.wait > patience

    def _plan(self, obs) -> None:
        m = obs.objects[self.mug_name]
        R = _mat(m.quat)
        psi = math.atan2(R[1, 0], R[0, 0])
        p = np.array([m.pos[0], m.pos[1], self.half])
        best = None
        for phi_cost, phi in ((0.0, math.pi), (1.0, math.pi / 2), (1.0, -math.pi / 2)):
            for yaw_h in (self.across + math.pi / 2, self.across - math.pi / 2):
                short = _wrap(yaw_h - psi)
                for turn in (short, short - math.copysign(2 * math.pi, short)):
                    for flip in (math.pi / 2, -math.pi / 2):
                        start = _wrap(psi + phi + flip - self.home_yaw)
                        end = start + turn
                        over = max(0.0, abs(start) - self.wrist_limit) + max(0.0, abs(end) - self.wrist_limit)
                        # pinch point relative to the mug at the hang pose, along the peg toward its tip:
                        # negative puts the hand on the post's side, where it hits the post
                        toward_post = max(0.0, -math.cos(yaw_h + phi - self.across))
                        cost = 100 * over + 50 * toward_post + phi_cost + 0.3 * (abs(start) + abs(end))
                        if best is None or cost < best[0]:
                            best = (cost, self.home_yaw + start, phi, turn)
        _, yaw_g, phi, turn = best
        self.psi, self.turn = psi, turn
        self.R_g = _rz(yaw_g) @ _DOWN
        a = psi + phi
        self.grasp = p + np.array([self.rim_r * math.cos(a), self.rim_r * math.sin(a), self.half - self.grasp_depth])
        self.rel_p = None
        self.integ = np.zeros(3)
        self.log.append(f"plan psi={psi:.2f} phi={phi:.2f} turn={turn:.2f}")

    def _measure(self, obs, alpha=0.15) -> None:
        m = obs.objects[self.mug_name]
        Re = _mat(obs.ee_quat)
        p = Re.T @ (m.pos - obs.ee_pos)
        self.rel_R = Re.T @ _mat(m.quat)
        self.rel_p = p if self.rel_p is None else (1 - alpha) * self.rel_p + alpha * p

    def _hand(self, hole_target: np.ndarray, yaw: float):
        """Hand pose that puts the held mug upright at `yaw` with its handle opening at `hole_target`."""
        R_m = _rz(yaw)
        R_e = R_m @ self.rel_R.T
        p_m = hole_target - R_m @ self.hole
        return p_m - R_e @ self.rel_p, R_e

    def _hole_now(self, obs) -> np.ndarray:
        Re = _mat(obs.ee_quat)
        p_m = obs.ee_pos + Re @ self.rel_p
        return p_m + Re @ self.rel_R @ self.hole

    def _lost(self, obs) -> bool:
        m = obs.objects[self.mug_name]
        d = float(np.linalg.norm(m.pos - obs.ee_pos))
        return obs.gripper_width < 0.001 or d > 0.075

    # ------------------------------------------------------------ main
    def act(self, obs: Observation) -> Action:
        if self.home_yaw is None:
            R = _mat(obs.ee_quat)
            self.home_yaw = math.atan2(R[1, 0], R[0, 0])
            self.sp = obs.ee_pos.copy()
            self.wait = 0
        self.k += 1
        hz = self.task.control_hz
        ph = self.phase

        if ph in ("lift", "turn", "pre", "insert") and self._lost(obs):
            self.bad += 1
            if self.bad > 4:
                self.log.append(f"lost in {ph}")
                self.bad = 0
                self.attempts += 1
                self._start("recover")
                ph = "recover"
        else:
            self.bad = 0

        if ph == "plan":
            self._plan(obs)
            self._start("hover")
            ph = "hover"

        if ph == "recover":
            goal = np.array([self.sp[0], self.sp[1], self.carry_z])
            pos = self._move(goal, 0.2)
            if self._there(obs, goal, 0.02) and self.k > 20:
                self._start("plan")
            return Action(ee_pos=pos, ee_quat=obs.ee_quat.copy(), gripper=0.0)

        if ph == "hover":
            goal = self.grasp + [0, 0, 0.10]
            pos = self._move(goal, 0.35)
            # do not go down until the wrist has finished turning, or a finger sweeps the rim
            turned = float(np.trace(_mat(obs.ee_quat).T @ self.R_g)) > 1 + 2 * math.cos(0.05)
            if self._there(obs, goal) and self.k > 25 and (turned or self.k > 100):
                self._start("descend")
            return Action(ee_pos=pos, ee_quat=_quat(self.R_g), gripper=self.preshape)

        if ph == "descend":
            # integral term removes the controller's standing error at the thin wall
            if np.linalg.norm(obs.ee_pos - self.grasp) < 0.03:
                self.integ = np.clip(self.integ + 0.15 * (self.grasp - obs.ee_pos), -0.015, 0.015)
            pos = self._move(self.grasp, 0.15)
            if (self._there(obs, self.grasp, 0.003, 30)) and self.wait > 3:
                self._start("close")
            return Action(ee_pos=pos + self.integ, ee_quat=_quat(self.R_g), gripper=self.preshape)

        if ph == "close":
            pos = self.sp + self.integ
            if self.k > 12:
                self.sp = pos.copy()
                self._start("lift")
            return Action(ee_pos=pos, ee_quat=_quat(self.R_g), gripper=1.0)

        if ph == "lift":
            goal = np.array([self.grasp[0], self.grasp[1], self.carry_z])
            pos = self._move(goal, 0.15)
            if self._there(obs, goal, 0.015, 20):
                self._measure(obs, 1.0)
                self._start("turn")
            return Action(ee_pos=pos, ee_quat=_quat(self.R_g), gripper=1.0)

        if ph == "turn":
            self._measure(obs)
            f = min(1.0, self.k * self.turn_rate / hz / max(abs(self.turn), 1e-6))
            yaw = self.psi + f * self.turn
            # hole travels at carry height to a point out beyond the tip
            start = self._peg(self.pre_d) + np.array([-0.02, 0, 0.0])
            goal, R_e = self._hand(start, yaw)
            goal[2] = self.carry_z
            pos = self._move(goal, 0.2)
            if f >= 1.0 and self._there(obs, goal, 0.015, 20):
                self._start("pre")
            return Action(ee_pos=pos, ee_quat=_quat(R_e), gripper=1.0)

        yaw = self.psi + self.turn if self.rel_p is not None else 0.0

        if ph in ("pre", "insert", "lower"):
            if ph != "lower":
                self._measure(obs)
            if ph == "pre":
                target = self._peg(self.pre_d)
            elif ph == "insert":
                d = min(self.end_d, self.pre_d + 0.04 * self.k / hz)
                target = self._peg(d)
            else:
                target = self._peg(self.end_d) - [0, 0, min(self.lower, 0.03 * self.k / hz)]
            goal, R_e = self._hand(target, yaw)
            pos = self._move(goal, 0.15)
            err = target - self._hole_now(obs)
            if ph != "lower" and np.linalg.norm(err) < 0.035:
                self.integ = np.clip(self.integ + 0.1 * err, -0.03, 0.03)
            if ph == "pre":
                ok = np.linalg.norm(err[1:]) < 0.0035 and np.linalg.norm(err) < 0.008
                self.good = self.good + 1 if (ok and self.k > 3) else 0
                if self.good >= 4 or self.k > 80:
                    self.log.append(f"pre err={np.round(err, 4).tolist()} k={self.k}")
                    self._start("insert")
            elif ph == "insert":
                self.good = 0
                if d >= self.end_d and (np.linalg.norm(err) < 0.006 or self.k > (self.end_d - self.pre_d) / 0.04 * hz + 30):
                    self.log.append(f"insert err={np.round(err, 4).tolist()}")
                    self._start("lower")
            elif self.k > self.lower / 0.03 * hz + 10:
                self.sp = pos.copy()
                self.hold_q = _quat(R_e)
                self.out = pos + self.integ
                self._start("open")
            return Action(ee_pos=pos + self.integ, ee_quat=_quat(R_e), gripper=1.0)

        self.good = 0
        if ph == "open":
            if self.k > 10:
                self.sp = self.out.copy()
                self._start("retract")
            return Action(ee_pos=self.out, ee_quat=self.hold_q, gripper=0.0)

        if ph == "retract":
            goal = np.array([self.out[0], self.out[1], self.out[2] + 0.12])
            pos = self._move(goal, 0.12)
            if self._there(obs, goal, 0.02, 20):
                self.sp = pos.copy()
                self._start("away")
            return Action(ee_pos=pos, ee_quat=self.hold_q, gripper=0.0)

        # away: clear the tree, watch the mug, retry if it ended up back on the table
        goal = np.array([0.40, self.out[1], 0.45])
        pos = self._move(goal, 0.2)
        m = obs.objects[self.mug_name]
        if self.k > 60 and m.pos[2] < 0.06 and _mat(m.quat)[2, 2] > 0.95 and self.attempts < 2:
            self.attempts += 1
            self._start("plan")
        return Action(ee_pos=pos, ee_quat=self.hold_q, gripper=0.0)
