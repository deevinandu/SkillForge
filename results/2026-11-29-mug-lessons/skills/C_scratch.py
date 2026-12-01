"""Hang a mug by its handle on a peg: top-down body grasp, thread the upright mug along the peg."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def down_quat(yaw):
    """Gripper pointing down; the fingers close along the world direction yaw + 90 deg."""
    return qmul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), np.array([0.0, 1, 0, 0]))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Scratch:
    name = "scratch"
    version = "0.0.1"

    grasp_dz = 0.034  # TCP above the mug centre at the grasp (high: hand clears the post top)
    twist = np.pi / 4  # gripper yaw relative to the mug
    squeeze = 0.35  # close command: fingers aim just inside the wall, a full close pushes through it
    carry_z = 0.37  # TCP height while travelling to the stand
    t_start = 0.072  # handle position along the peg axis (from peg centre toward tip): before tip
    t_end = 0.006  # final position on the peg
    drop = 0.010  # lower the handle onto the peg before opening
    speed = 0.008  # metres of target motion per step in free space
    slow = 0.0025  # while threading

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        mug = task.scene.object(task.success.object)
        peg = task.scene.object(task.success.support)
        self.mug_name = mug.name
        self.rest_z = float(mug.pose.pos[2])
        r_out = float(mug.size[0])
        hd = mug.mug_handle()
        # centre of the handle opening in the mug frame
        self.hole = np.array([r_out + 0.5 * (hd.reach - 2 * hd.radius), 0.0, 0.5 * (hd.top + hd.bottom)])
        self.peg_c = np.array(peg.pose.pos, float)
        u = qmat(peg.pose.quat)[:, 2]
        self.u = u if u[2] > 0 else -u
        # direction from the peg to the mug body (horizontal, across the peg)
        h = np.array([self.u[0], self.u[1], 0.0])
        h /= np.linalg.norm(h)
        side = np.cross(h, [0.0, 0.0, 1.0])
        if side[1] < 0:
            side = -side
        self.side = side
        self.place_yaw = float(np.arctan2(-side[1], -side[0]))  # handle points at the peg
        self.attempts = 0
        self._go("observe")
        self.cmd = None
        self.yaw_cmd = 0.0

    # -- helpers -----------------------------------------------------------
    def _go(self, phase):
        self.phase = phase
        self.n = 0
        self.samples = []
        self.integ = np.zeros(3)

    def _move(self, obs, target, yaw=None, speed=None, quat=None, grip=0.0, integ=True):
        """Rate-limited target with a small integral correction near the goal."""
        speed = self.speed if speed is None else speed
        if grip > 0.5:
            grip = self.squeeze
        target = np.asarray(target, float)
        d = target - self.cmd
        dist = np.linalg.norm(d)
        self.cmd = target.copy() if dist <= speed else self.cmd + d / dist * speed
        if yaw is not None:
            self.yaw_cmd += float(np.clip(yaw - self.yaw_cmd, -0.05, 0.05))
        if integ and dist < 0.02:
            self.integ = np.clip(self.integ + 0.15 * (self.cmd - obs.ee_pos), -0.025, 0.025)
        q = down_quat(self.yaw_cmd) if quat is None else quat
        self.last_q, self.last_grip = q, grip
        return Action(ee_pos=self.cmd + self.integ, ee_quat=q, gripper=grip)

    def _there(self, obs, target, tol):
        return np.linalg.norm(obs.ee_pos - target) < tol and np.linalg.norm(self.cmd - target) < 1e-6

    def _grasp_rel(self, obs):
        """Mug pose in the gripper frame, averaged over recent observations."""
        o = obs.objects[self.mug_name]
        Re = qmat(obs.ee_quat)
        self.rel_p.append(Re.T @ (o.pos - obs.ee_pos))
        self.rel_R.append(Re.T @ qmat(o.quat))
        del self.rel_p[:-25]
        del self.rel_R[:-8]
        u, _, vt = np.linalg.svd(np.mean(self.rel_R, axis=0))
        return np.mean(self.rel_p, axis=0), u @ vt

    def _ee_for(self, obs, hole_pos):
        """TCP position and orientation that put the mug upright with its handle hole at hole_pos."""
        rel_p, rel_R = self._grasp_rel(obs)
        c, s = np.cos(self.place_yaw), np.sin(self.place_yaw)
        Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        Re = Rm @ rel_R.T
        p = hole_pos - Rm @ self.hole - Re @ rel_p
        return p, mat_quat(Re)

    def _hole_at(self, t):
        return self.peg_c + t * self.u

    # -- policy ------------------------------------------------------------
    def act(self, obs: Observation) -> Action:
        o = obs.objects[self.mug_name]
        if self.cmd is None:
            self.cmd = obs.ee_pos.copy()
            R = qmat(obs.ee_quat)
            self.yaw_cmd = float(np.arctan2(R[1, 0], R[0, 0]))
            self.last_q, self.last_grip = obs.ee_quat.copy(), 0.0
        self.n += 1
        ph = self.phase

        if ph == "observe":
            self.samples.append(o.pos.copy())
            if self.n >= 8:
                p = np.mean(self.samples, axis=0)
                R = qmat(o.quat)
                myaw = float(np.arctan2(R[1, 0], R[0, 0]))
                # two equivalent finger directions; keep the wrist away from its limits
                # fingers 45 deg off the handle normal: the long hand then passes beside the post
                ks = [self.twist, self.twist - np.pi]
                k = min(ks, key=lambda k: abs(wrap(myaw + k)) + 0.2 * abs(wrap(self.place_yaw + k)))
                self.pick_yaw = float(wrap(myaw + k))
                self.carry_yaw = float(wrap(self.place_yaw + k))
                self.grasp = np.array([p[0], p[1], self.rest_z + self.grasp_dz])
                self._go("above")
            return self._move(obs, self.cmd.copy(), grip=0.0, integ=False)

        if ph == "above":
            tgt = self.grasp + [0, 0, 0.10]
            a = self._move(obs, tgt, yaw=self.pick_yaw)
            if (self._there(obs, tgt, 0.01) and abs(self.yaw_cmd - self.pick_yaw) < 1e-3) or self.n > 150:
                self._go("descend")
            return a

        if ph == "descend":
            a = self._move(obs, self.grasp, yaw=self.pick_yaw, speed=0.004)
            if (self._there(obs, self.grasp, 0.005) and self.n > 10) or self.n > 80:
                self._go("close")
            return a

        if ph == "close":
            a = self._move(obs, self.grasp, grip=1.0, integ=False)
            if self.n >= 15:
                self._go("lift")
            return a

        if ph == "lift":
            tgt = np.array([self.grasp[0], self.grasp[1], self.carry_z])
            a = self._move(obs, tgt, grip=1.0, speed=0.005)
            if self._there(obs, tgt, 0.015) or self.n > 120:
                if obs.gripper_width < 0.02 or o.pos[2] < self.rest_z + 0.08:
                    self.attempts += 1
                    self._go("recover")
                else:
                    self.rel_p, self.rel_R = [], []
                    self._go("transport")
            return a

        if ph == "recover":
            tgt = np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], 0.2)])
            a = self._move(obs, tgt, grip=0.0)
            if self.n > 40:
                self._go("observe")
            return a

        if ph in ("transport", "preinsert", "insert", "lower"):
            if obs.gripper_width < 0.02:
                self.attempts += 1
                self._go("recover")
                return self._move(obs, self.cmd.copy(), grip=0.0)

        if ph == "transport":
            p, _ = self._ee_for(obs, self._hole_at(self.t_start))
            tgt = np.array([p[0], p[1], self.carry_z])
            a = self._move(obs, tgt, yaw=self.carry_yaw, grip=1.0)
            if (self._there(obs, tgt, 0.012) and abs(self.yaw_cmd - self.carry_yaw) < 1e-3) or self.n > 250:
                self._go("preinsert")
            return a

        if ph == "preinsert":
            p, q = self._ee_for(obs, self._hole_at(self.t_start))
            a = self._move(obs, p, quat=q, grip=1.0, speed=0.004)
            if (self._there(obs, p, 0.005) and self.n > 30) or self.n > 120:
                self.t = self.t_start
                self._go("insert")
            return a

        if ph == "insert":
            self.t = max(self.t_end, self.t - self.slow)
            p, q = self._ee_for(obs, self._hole_at(self.t))
            a = self._move(obs, p, quat=q, grip=1.0, speed=0.004)
            if (self.t <= self.t_end and self._there(obs, p, 0.006)) or self.n > 100:
                self.ins_p, self.ins_q = self.cmd + 0.0, q
                self._go_keep("lower")
            return a

        if ph == "lower":
            tgt = self.ins_p - [0, 0, self.drop]
            a = self._move(obs, tgt, quat=self.ins_q, grip=1.0, speed=0.001, integ=False)
            if self.n > 20:
                self._go_keep("open")
            return a

        if ph == "open":
            a = self._move(obs, self.cmd.copy(), quat=self.ins_q, grip=0.0, integ=False)
            if self.n > 20:
                self.up = self.cmd + [0, 0, 0.09]
                self._go_keep("retreat")
            return a

        if ph == "retreat":
            a = self._move(obs, self.up, quat=self.ins_q, grip=0.0, speed=0.003, integ=False)
            if self.n > 50:
                self._go_keep("done")
            return a

        return self._move(obs, self.cmd.copy(), quat=self.ins_q, grip=0.0, integ=False)

    def _go_keep(self, phase):
        """Change phase without dropping the integral correction (no jump in the target)."""
        self.phase = phase
        self.n = 0


def mat_quat(R):
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q
