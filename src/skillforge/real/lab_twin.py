"""The sim twin with the lab cell's gripper timing and held-can bookkeeping, for the improver.

What the lab arm does that the plain twin (`MujocoEnv`) does not (T7 trials 10-11, 2026-11-28):
- **Slow gripper.** After a close command the width reading starts to drop 5-8 control steps
  later and settles at +17-20 steps (75 -> 51 mm). `PlaceInOrder` 0.2.0 lifts at +12 steps, so the
  fingers clamp a can a few mm into the lift and it hangs that much lower in the hand than at the
  grasp (trial 11: 3.7 mm).
- **Held cans are booked, not seen.** `TablePerception` reports a held can at hand + (can - hand
  at the grasp), with the grasp taken as the lowest hand position of the last `GRASP_WINDOW` steps.
  A can that sits lower in the fingers than at the grasp is therefore booked too high.
- **No contact force for the skill, and a force stop.** The lab hides the arm's force estimate
  from skills (`report_contact_force=False`), so `Observation.contact_force` is None; RealEnv
  stops the arm for the rest of the episode above 20 N (`SafetyLimits.force`, `safety:force`).
Together: the skill lowered can 1 to where the booking said it would touch down; it touched down
3.7 mm earlier and the hand pushed it into the table until RealEnv's 20 N force stop (trial 11).

`LabTwinEnv` wraps `MujocoEnv`: gripper commands take effect `grip_delay` steps late; a held
object (fingers closed to about its width) is observed as the lab books it; contact force is
hidden from the skill, and a true contact force above `force_limit` ends the episode
(`safety:force`, terminated), as RealEnv does. Success and every event still come from the TRUE sim state (CLAUDE.md). `grip_delay` is
calibrated to reproduce trial 11's clamp offset (tests/test_lab_twin.py); nothing else is fitted.

For `skillforge forge --env skillforge.real.lab_twin:make_env`.
"""

from __future__ import annotations

import copy
from collections import deque

import numpy as np

from skillforge.contracts import Action, Observation, StepInfo, TaskSpec

GRIP_DELAY = 10  # control steps (0.5 s) between a gripper command and the fingers acting on it; calibrated, see tests
GRASP_WINDOW = 40  # as TablePerception: the grasp is the lowest hand position of this many steps
SLACK = 0.005  # metres above an object's width at which the fingers count as closed on it
FORCE_LIMIT = 20.0  # N, RealEnv's SafetyLimits.force
# The fixed camera's calibration drifts: after it was disturbed (2026-12-10, between can trials 2 and 3)
# the table read 4-5 mm high at its far end and standing cans 7-12 mm high, more the farther out (trial 3:
# cans released with ~0 mm to spare, the farthest stalled 2 mm into the table and was held there). Earlier
# trials read them within 2 mm. The twin draws a height error b + g (x - CAL_X0) per episode in this range.
CAL_X0 = 0.45
# The lab arm's fingers are mounted 17 mm wide (2026-12-10, measured by the operator): fully closed the
# pads stay 17 mm apart while the gripper reads 0, and fully open they are ~96 mm apart at a reading of 80.
# Nothing thinner than 17 mm (a domino's 16 mm thickness) can be pinched; a domino held across its 25.6 mm
# width reads ~9 mm. The twin builds the sim hand that way; perception compares reading + gap.
BASHFUL_PAD_GAP = 0.017
CAL_Z = ((-0.003, 0.012), (-0.01, 0.03))


class LabTwinEnv:
    def __init__(self, task: TaskSpec, grip_delay: int = GRIP_DELAY, force_limit: float = FORCE_LIMIT,
                 grip_speed: float | None = None, width_period: int = 1, wrist_guard: bool = False,
                 franka_walls: bool = False, joint_limits=None, cal_z=None, **kwargs):
        """grip_speed: finger speed (m/s, the opening's rate of change) after the delay; None = as fast
        as the sim's actuator (the original twin). width_period: the observed opening is refreshed every
        this many steps (the lab's gripper state arrives every 0.3-0.4 s). See make_env_bashful."""
        from skillforge.sim.mujoco_env import MujocoEnv

        self.env = MujocoEnv(task, **kwargs)
        # joint_limits: a SafetyLimits whose joint speed/acceleration the sim arm obeys, as the real
        # runner enforces them (safety.lab_limits; None = the sim arm's own speed)
        self.joint_safety = None
        if joint_limits is not None:
            from .controller import limit_sim_joints
            from .safety import Safety, Workspace

            big = np.array([1e3, 1e3, 1e3])
            self.joint_safety = Safety(joint_limits, Workspace(-big, big))
            limit_sim_joints(self.env, self.joint_safety, 1.0 / float(task.control_hz))
        self.grip_delay = int(grip_delay)
        self.force_limit = float(force_limit)
        self.grip_speed = None if grip_speed is None else float(grip_speed)
        self.width_period = max(1, int(width_period))
        # wrist_guard: end the episode as the real runner stops the arm (safety.WristGuard): the sim arm
        # follows commands through the wrist singularity that made the real arm shake
        from .safety import WristGuard

        j6 = joint_limits.wrist_j6_max if joint_limits is not None else WristGuard().j6_max  # the arm's measured limit
        j4 = joint_limits.j4_min if joint_limits is not None else None
        self.wrist = WristGuard(j6_max=j6, j4_min=j4) if wrist_guard else None
        # franka_walls: end the episode where franka-interface ends the real skill (safety.FRANKA_WALLS)
        self.franka_walls = bool(franka_walls)
        # cal_z: ((lo, hi) height error at x = CAL_X0, (lo, hi) its slope per metre of x), drawn per
        # episode from the seed: the camera's calibration drifts (see CAL_Z). None = perfect camera.
        self.cal_z = cal_z
        self._cal = (0.0, 0.0)
        self._dt = 1.0 / float(task.control_hz)
        self._max_width = float(task.scene.robot.max_gripper_width)
        self._width = {o.name: 2 * float(o.size[0]) for o in task.scene.objects
                       if not o.fixed and o.shape == "cylinder"}

    def __getattr__(self, name):  # everything else is the twin's
        return getattr(self.env, name)

    # -- gripper timing ---------------------------------------------------------------

    def _delayed(self, action: Action) -> Action:
        self._grip_q.append(float(action.gripper))
        out = copy.copy(action)
        out.gripper = self._grip_q[0]  # the command from `grip_delay` steps ago
        if self.grip_speed is not None:  # the fingers' target opening moves at the real finger speed
            step = self.grip_speed * self._dt / self._max_width
            self._grip_now += float(np.clip(out.gripper - self._grip_now, -step, step))
            out.gripper = self._grip_now
        return out

    # -- what the lab's perception reports -----------------------------------------------

    def _view(self, obs: Observation) -> Observation:
        ee = np.asarray(obs.ee_pos, dtype=float)
        self._ee_hist.append(ee.copy())
        gap = float(getattr(self.env, "closed_pad_gap", 0.0) or 0.0)
        width = float(obs.gripper_width) + gap  # the pads' opening
        if self._held is None:
            near = [(float(np.linalg.norm(obs.objects[n].pos - ee)), n) for n in self._width if n in obs.objects]
            if near:
                d, n = min(near)
                if d < 0.05 and gap + 0.004 < width < self._width[n] + SLACK:  # just closed on it
                    at = min(self._ee_hist, key=lambda e: float(e[2]))
                    self._held, self._offset = n, self._record[n] - at
        elif width >= self._width[self._held] + SLACK:  # let go
            self._held = None
        objs = dict(obs.objects)
        for n, st in objs.items():
            if n == self._held:
                st = copy.copy(st)
                st.pos = ee + self._offset
                objs[n] = st
            else:
                self._record[n] = np.asarray(st.pos, dtype=float).copy()
        if self._cal != (0.0, 0.0):  # every reported position carries the camera's height error
            b, g = self._cal
            for n, st in objs.items():
                st = copy.copy(st)
                st.pos = np.asarray(st.pos, dtype=float).copy()
                st.pos[2] += b + g * (st.pos[0] - CAL_X0)
                objs[n] = st
        out = copy.copy(obs)
        out.objects = objs
        out.contact_force = None
        if self.width_period > 1:  # the observed opening is a stale sample, refreshed every width_period steps
            if self._k % self.width_period == 0 or self._seen_width is None:
                self._seen_width = float(obs.gripper_width)
            out.gripper_width = self._seen_width
        self._k += 1
        return out

    # -- SimEnv --------------------------------------------------------------------------

    def reset(self, seed: int) -> Observation:
        obs = self.env.reset(seed)
        self._grip_q: deque = deque([0.0] * (self.grip_delay + 1), maxlen=self.grip_delay + 1)
        self._ee_hist: deque = deque(maxlen=GRASP_WINDOW)
        self._held: str | None = None
        self._offset = np.zeros(3)
        self._record: dict[str, np.ndarray] = {}
        self._grip_now = 0.0
        self._k, self._seen_width = 0, None
        if self.cal_z is not None:
            rng = np.random.default_rng([int(seed), 0xCA1])
            (b_lo, b_hi), (g_lo, g_hi) = self.cal_z
            self._cal = (float(rng.uniform(b_lo, b_hi)), float(rng.uniform(g_lo, g_hi)))
        if self.wrist is not None:
            self.wrist.reset()
        if self.joint_safety is not None:
            self.joint_safety.reset()
        return self._view(obs)

    def step(self, action: Action) -> tuple[Observation, StepInfo]:
        obs, info = self.env.step(self._delayed(action))
        f = obs.contact_force  # the true one, before _view hides it
        if f is not None and float(np.linalg.norm(f)) > self.force_limit:
            info = copy.copy(info)
            info.events = [*info.events, "safety:force"]
            info.terminated = True
        if self.franka_walls and not info.terminated:
            from .safety import franka_wall_violation

            m, d = self.env.model, self.env.data  # Panda bodies link2..link7 sit at joint frames 2-7; `hand` at the flange
            why = franka_wall_violation([d.xpos[m.body(b).id] for b in ("link2", "link3", "link4", "link5", "link6", "link7", "hand")])
            if why is not None:
                info = copy.copy(info)
                info.events = [*info.events, "safety:franka_wall", f"ik_failure:franka_wall ({why})"]
                info.terminated, info.success = True, False
        if self.wrist is not None and not info.terminated:
            why = self.wrist.check(obs.qpos)
            if why is not None:
                info = copy.copy(info)
                info.events = [*info.events, "safety:wrist_singularity", f"ik_failure:wrist_singularity ({why})"]
                info.terminated, info.success = True, False
        return self._view(obs), info


def make_env(task: TaskSpec, **kwargs) -> LabTwinEnv:
    return LabTwinEnv(task, **kwargs)


# The new lab arm (control PC iam-bashful), fitted from its 2026-11-30 trial log
# (runs/real/20261130-120747-hw-franka_setup_domino_chain_lab): after a close command the fingers
# start moving ~0.3 s later, then close at ~35-40 mm/s (80 -> 23 mm in ~1.6 s:
# frankapy goto_gripper(0, grasp=True, force=20) at the default speed); the reported opening
# changes every 0.3-0.4 s (7 steps). The original twin closes 80 -> 0 mm in ~0.15 s after 0.5 s.
# Fitted on the sim (its finger actuator adds its own lag): 4 steps + 39 mm/s matched the log to 2.8 mm rms.
BASHFUL_GRIP = {"grip_delay": 4, "grip_speed": 0.039, "width_period": 7}  # 2.8 mm rms vs the log


BASHFUL_SPEED = 0.1  # m/s: the tool speed the lab runs at (hardware_run.sh SPEED; dominoes used 0.05)


def bashful_motion() -> dict:
    """The lab runner's motion limits for the twin: tool speed, hand turning speed, joint speed and
    acceleration (safety.lab_limits, measured 2026-12-10). Before this the twin moved the tool at the
    sim's 0.5 m/s and joints without limit, and a skill tuned there (cans 0.2.4) drove the real arm
    at its joint cap until it swung (can trial 1)."""
    from .safety import lab_limits

    lim = lab_limits(BASHFUL_SPEED)
    return {"max_ee_speed": lim.ee_speed, "max_ee_ang_speed": lim.ee_ang_speed, "joint_limits": lim}


def make_env_bashful(task: TaskSpec, **kwargs) -> LabTwinEnv:
    """The lab twin with the new arm's measured gripper (BASHFUL_GRIP), the real runner's wrist
    guard (2026-12-09: the real arm shook at j6 ~3 rad; the sim arm does not), franka-interface's
    walls, the runner's motion limits (bashful_motion, 2026-12-10), the camera's calibration drift (CAL_Z)
    and its fingers' 17 mm closed gap (BASHFUL_PAD_GAP)."""
    return LabTwinEnv(task, **{**BASHFUL_GRIP, "wrist_guard": True, "franka_walls": True, **bashful_motion(),
                               "cal_z": CAL_Z, "closed_pad_gap": BASHFUL_PAD_GAP, **kwargs})
