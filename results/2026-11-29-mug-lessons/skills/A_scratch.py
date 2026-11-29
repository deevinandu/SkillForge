"""Hang a mug by its handle on a stand peg: top-down wall grasp, carry upright with the handle
toward the peg, thread the loop along the peg (servoing on the observed mug), lower, release."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.grasp import DOWN, quat_from_axis_angle, quat_mul, quat_to_mat


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class Scratch:
    name = "scratch"
    version = "0.0.1"

    grasp_dz = 0.010 # TCP above the mug centre at grasp
    grasp_dx = 0.0  # grasp point along the mug's x (handle) axis
    pre_gap = 0.028 # loop plane this far (horizontally) before the peg tip
    depth = 0.030  # final loop position past the tip
    drop = 0.018  # lower the loop this far below the peg axis before opening
    squeeze = 0.90  # gripper command when holding (NOT 1.0: the pads would punch into the thin wall)

    def reset(self, task: TaskSpec) -> None:
        sc = task.scene
        mug = sc.object(task.success.object)
        peg = sc.object(task.success.support)
        self.mug = mug.name
        r, h, _ = mug.size
        hd = mug.mug_handle()
        # centre of the handle opening, in the mug frame
        self.loop = np.array([r + (hd.reach - 2 * hd.radius) / 2, 0.0, (hd.top + hd.bottom) / 2])
        axis = quat_to_mat(np.array(peg.pose.quat))[:, 2]
        if axis[2] < 0:
            axis = -axis  # from the peg's root to its tip
        self.tip = np.array(peg.pose.pos) + peg.size[1] * axis
        h2 = np.array([axis[0], axis[1], 0.0])
        self.out = h2 / np.linalg.norm(h2)  # horizontal, root -> tip
        self.slope = axis[2] / np.linalg.norm(h2)
        side = np.array([-self.out[1], self.out[0], 0.0])
        # the handle points from the mug body to the peg; the body sits on the robot-centre side
        if side[1] * (self.tip[1] - sc.robot.base_pose.pos[1]) < 0:
            side = -side
        self.hdir = side
        self.yaw_t = float(np.arctan2(side[1], side[0]))
        c = quat_to_mat(DOWN)[:, 1]
        self.close0 = float(np.arctan2(c[1], c[0]))
        self.log: list[str] = []
        self._restart()

    def _restart(self) -> None:
        self.phase, self.n = "observe", 0
        self.samples: list[np.ndarray] = []
        self.cmd = None
        self.alpha = 0.0
        self.bias = np.zeros(3)
        self.ybias = 0.0
        self.grip = 0.0
        self.err = np.ones(3)

    def _go(self, phase: str) -> None:
        self.log.append(f"{self.phase}->{phase} after {self.n} steps")
        self.phase, self.n = phase, 0

    def _quat(self, alpha: float) -> np.ndarray:
        return quat_mul(quat_from_axis_angle([0, 0, 1], alpha), DOWN)

    def _step(self, obs, target, speed, aspeed=0.05,alpha=None) -> Action:
        """Rate-limited setpoint toward `target` and hand yaw `alpha`."""
        if self.cmd is None:
            self.cmd = obs.ee_pos.copy()
        d = np.asarray(target) - self.cmd
        n = float(np.linalg.norm(d))
        self.cmd = self.cmd + (d if n <= speed else d / n * speed)
        if alpha is not None:
            self.alpha += float(np.clip(alpha - self.alpha, -aspeed, aspeed))
        return Action(ee_pos=self.cmd.copy(), ee_quat=self._quat(self.alpha + self.ybias), gripper=self.grip)

    def _line(self, s: float, dz: float) -> np.ndarray:
        """Desired loop centre: `s` metres (horizontal) past the tip, `dz` above the peg axis."""
        p = self.tip - s * self.out
        p[2] = self.tip[2] - s * self.slope + dz
        return p

    def _carry(self, obs, L, speed, gain=0.08) -> Action:
        """Move so the observed handle opening reaches L, with integral correction."""
        m = obs.objects[self.mug]
        R = quat_to_mat(m.quat)
        meas = m.pos + R @ self.loop
        nominal = (self.loop[0] - self.grasp_dx) * self.hdir + np.array([0, 0, self.loop[2] - self.grasp_dz])
        a = self._step(obs, L - nominal + self.bias, speed, alpha=self.alpha_t)
        self.err = L - meas
        # integrate only once the hand has caught up with the setpoint
        if abs(self.alpha - self.alpha_t) < 1e-3 and np.linalg.norm(obs.ee_pos - self.cmd) < 0.025:
            if np.linalg.norm(self.err) < 0.07:
                self.bias = np.clip(self.bias + gain * self.err, -0.06, 0.06)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            self.ybias = float(np.clip(self.ybias + 0.05 * wrap(self.yaw_t - yaw), -0.4, 0.4))
        return a

    def act(self, obs: Observation) -> Action:
        self.n += 1
        m = obs.objects[self.mug]
        p = self.phase
        if p == "observe":
            self.samples.append(np.array(m.pos, dtype=float))
            if self.cmd is None:
                self.cmd = obs.ee_pos.copy()
                x = quat_to_mat(obs.ee_quat)[:, 1]
                self.alpha = wrap(float(np.arctan2(x[1], x[0])) - self.close0)
                if abs(self.alpha) > np.pi / 2 + 0.3:
                    self.alpha = wrap(self.alpha + np.pi)
            if self.n >= 6:
                self.obj = np.mean(self.samples, axis=0)
                R = quat_to_mat(m.quat)
                if R[2, 2] < 0.9 or self.obj[2] > 0.1:
                    self._go("done")
                else:
                    yaw = np.arctan2(R[1, 0], R[0, 0])
                    # grasp point: a little to the side away from the handle
                    self.gpos = self.obj + self.grasp_dx * np.array([np.cos(yaw), np.sin(yaw), 0.0])
                    self._plan(yaw)
                    self._go("above")
            return Action(ee_pos=self.cmd.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        if p in ("above", "descend"):
            z = self.obj[2] + (0.13 if p == "above" else self.grasp_dz)
            tgt = np.array([self.gpos[0], self.gpos[1], z])
            e = tgt - obs.ee_pos
            self.err = e
            if np.linalg.norm(self.cmd - self.bias - tgt) < 1e-3:
                self.bias = np.clip(self.bias + 0.1 * e, -0.03, 0.03)
            a = self._step(obs, tgt + self.bias, 0.02 if p == "above" else 0.008, alpha=self.alpha_g)
            tol = 0.012 if p == "above" else 0.004
            if (np.linalg.norm(e) < tol and abs(self.alpha - self.alpha_g) < 1e-3) or self.n > 100:
                self._go("descend" if p == "above" else "close")
            return a
        if p == "close":
            self.grip = min(self.squeeze, 0.04 * self.n)
            if self.n >= 22:
                self.bias = np.zeros(3)
                self._go("lift")
            return self._step(obs, self.cmd, 0.0)
        if p == "lift":
            z = self._line(-self.pre_gap, 0.0)[2] + self.grasp_dz + 0.02
            a = self._step(obs, [self.gpos[0], self.gpos[1], z], 0.005)
            if obs.ee_pos[2] > z - 0.02 or self.n > 100:
                if m.pos[2] < self.obj[2] + 0.08:
                    self.log.append("lift failed")
                    self._restart()
                    return Action(ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
                self._go("transport")
            return a
        # carrying: a mug far from the hand has been lost
        if p in ("transport", "align", "insert", "lower") and np.linalg.norm(m.pos - obs.ee_pos) > 0.09:
            self.log.append(f"lost in {p}")
            self._restart()
            return Action(ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        if p == "transport":
            a = self._carry(obs, self._line(-self.pre_gap - 0.02, 0.0), 0.008)
            if (np.linalg.norm(self.err) < 0.015 and abs(self.alpha - self.alpha_t) < 1e-3) or self.n > 150:
                self._go("align")
            return a
        if p == "align":
            a = self._carry(obs, self._line(-self.pre_gap, 0.0), 0.004)
            if (np.linalg.norm(self.err) < 0.004 and self.n > 15) or self.n > 80:
                self._go("insert")
            return a
        if p == "insert":
            s = min(self.depth, -self.pre_gap + 0.0012 * self.n)
            a = self._carry(obs, self._line(s, 0.0), 0.006)
            if s >= self.depth and (np.linalg.norm(self.err) < 0.005 or self.n > 90):
                self._go("lower")
            return a
        if p == "lower":
            dz = -min(self.drop, 0.0008 * self.n)
            a = self._carry(obs, self._line(self.depth, dz), 0.004, gain=0.03)
            if self.n > self.drop / 0.0008 + 12:
                self._go("open")
            return a
        if p == "open":
            self.grip = 0.0
            if self.n >= 15:
                self.up = self.cmd + np.array([0, 0, 0.10])
                self._go("retreat")
            return self._step(obs, self.cmd, 0.0)
        if p == "retreat":
            a = self._step(obs, self.up, 0.006)
            if self.n > 40:
                self._go("done")
            return a
        # done: hold still; if the mug is back on the table, upright, try again
        if self.n > 40 and m.pos[2] < 0.06 and quat_to_mat(m.quat)[2, 2] > 0.95:
            self._restart()
            return Action(ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        return self._step(obs, self.cmd, 0.0)

    def _plan(self, yaw: float) -> None:
        """Pick the hand yaw at grasp and at the peg (fingers close across the handle plane)."""
        centre = 0.3
        best = None
        for k in (0.0, np.pi):
            at = wrap(self.yaw_t + np.pi / 2 - self.close0 + k)
            base = at - wrap(self.yaw_t - yaw)  # same hand-to-mug rotation at grasp time
            ag = min((base + 2 * np.pi * i for i in (-1, 0, 1)), key=lambda a: abs(a - centre))
            cost = max(abs(ag - centre), abs(at - centre))
            if best is None or cost < best[0]:
                best = (cost, ag, at)
        _, self.alpha_g, self.alpha_t = best
