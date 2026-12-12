"""T7: safety limits, enforced by the env and never by the skill.

Agent-written skills only return `Action`s. `RealEnv` passes every action through `Safety`
before anything reaches the robot:

- workspace: an ee target outside the box is clamped to it (`safety:workspace`); a joint target
  whose tool point would leave the box is refused and the arm holds;
- joint speed: a joint target further than `joint_speed * dt` from the last command is pulled
  back to that distance (`safety:joint_speed`). The ee speed limit lives in the controller's
  reference generator, which is how the sim limits it too;
- force: a contact force above `force` stops the arm for the rest of the episode (`safety:force`);
- watchdog: a gap of more than `watchdog_periods` control periods between actions is reported
  (`safety:watchdog`) and the reference is re-synchronised to the measured state.

Each event is emitted once per streak, not once per step.

Nothing in this file talks to hardware and nothing here has run on a real arm.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from skillforge.contracts import Action, Observation, Skill, TaskSpec


@dataclass(frozen=True)
class SafetyLimits:
    ee_speed: float = 0.1  # m/s. The brief: 0.1 to start, 0.25 only after 10 clean trials. Sim uses 0.5.
    ee_ang_speed: float = 1.0  # rad/s
    joint_speed: float = 1.0  # rad/s per joint
    force: float = 20.0  # N at the end effector; above this the arm stops
    watchdog_periods: float = 2.0  # control periods without an action before the arm holds
    joint_accel: float | None = None  # rad/s^2 per joint; None = no acceleration limit
    wrist_j6_max: float = 2.90  # rad: WristGuard stops the arm at j6 >= this (see WristGuard)
    self_motion_ratio: float = 1.8  # SelfMotionGuard's trip score (see SelfMotionGuard)
    jerk_max: float | None = None  # JerkGuard's trip score on the MEASURED joints; None = off (see JerkGuard)
    j4_min: float | None = None  # rad: WristGuard stops the arm at j4 <= this; None = the model's own range


# The REAL lab arm only (lab.py), at the operator's request after domino trial 18 (2026-12-11): see JerkGuard.
# 6.0 at first; raised to 9.0 by the operator after domino trial 21 tripped at 6.0 (a 0.3 s j1/j3 shudder
# right after it stood a domino). At 9.0 the four bad runs (10.1-21.8) still trip, 0.2-0.7 s later.
REAL_ARM_JERK_MAX = 9.0


def lab_limits(speed: float) -> SafetyLimits:
    """The limits for the lab arm (iam-bashful), and for dry runs that should predict it.

    Can trial 1 (2026-12-10): joint targets at the 1 rad/s cap, from rest at once and reversing within
    0.1 s, with joint 6 turning ~1 rad, and the arm swung 0.1-0.3 rad around smooth targets and came
    down to the table. The in-air motion test the same day (scripts/motion_test.py) tracked cleanly
    at 0.2-0.4 rad/s (lag 0.03-0.06 rad, no ringing) and with only a small, settled overshoot at
    0.5 rad/s with an instant start. So: joints at most 0.4 rad/s (also under the bridge's own
    0.5 rad/s clamp, which the can run hit on every step), 1.5 rad/s^2, the hand turning at most
    0.5 rad/s. The wrist guard at j6 2.70 rad (WristGuard: the runs that went wrong held j6 at 2.70-2.80,
    the good ones stayed at or below 2.65).

    2026-12-11 (domino trials 20-25, the twins changed to match on the operator's say-so): joints at most
    0.25 rad/s: j1 and j3 turning against each other at the 0.4 cap (smooth commands) made the arm shudder in
    trials 21-23 (measured j1 swinging -2.1..+0.9 rad/s); trial 20 did the same motion at 0.19-0.26 rad/s and
    tracked within 0.03 rad, and trial 25 ran 6 min at 0.25 without a shudder. j4 floor -2.95: the arm's own
    controller ended the skill at j4 -2.99 (trial 17) and froze at -3.00 (trial 9); the sim arm goes to -3.07.
    Self-motion 1.95: trial 14's deliberate posture change after a stand scored 1.85 (the 1.8 line stopped a
    good run); the bad swings score 2.04 (2026-12-10 20:19) and 2.8 (trial 6)."""
    return SafetyLimits(ee_speed=speed, ee_ang_speed=0.5, joint_speed=0.25, joint_accel=1.5, wrist_j6_max=2.70,
                        self_motion_ratio=1.95, j4_min=-2.95)


@dataclass(frozen=True)
class Workspace:
    """Axis-aligned box in the world frame that the tool point must stay inside."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    def contains(self, p: np.ndarray) -> bool:
        p = np.asarray(p, dtype=float)
        return bool(np.all(p >= self.lo) and np.all(p <= self.hi))

    def clamp(self, p: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), self.lo, self.hi)

    @classmethod
    def from_task(
        cls,
        task: TaskSpec,
        *,
        margin: float = 0.10,  # metres added around everything the task mentions
        z_min: float = 0.005,  # metres above the table (z = 0): the tool point never goes lower
        z_max: float = 0.60,
        include: Iterable[np.ndarray] = (),  # extra points that must be inside, e.g. the home tool point
    ) -> Workspace:
        """The box around every object's possible start position and every region, plus a margin."""
        j = task.scene.randomization.object_xy_jitter.hi
        pts = []
        for o in task.scene.objects:
            p = np.asarray(o.pose.pos, dtype=float)[:2]
            pts += [p - j, p + j]
        for r in task.scene.regions:
            c, h = np.asarray(r.center, dtype=float)[:2], np.asarray(r.half_extents, dtype=float)[:2]
            pts += [c - h, c + h]
        extra = [np.asarray(p, dtype=float) for p in include]
        pts += [p[:2] for p in extra]
        if not pts:
            raise ValueError("cannot derive a workspace: the task has no objects or regions")
        xy = np.array(pts)
        top = max([z_max] + [float(p[2]) + margin for p in extra])
        lo = (*(xy.min(axis=0) - margin), z_min)
        hi = (*(xy.max(axis=0) + margin), top)
        return cls(tuple(float(v) for v in lo), tuple(float(v) for v in hi))


class Watchdog:
    """Trips when `feed()` has not been called for `timeout` seconds. The ROS layer runs one of
    these on its own timer so the arm holds even when the Python side is stuck; `RealEnv` uses
    one to notice the gap afterwards."""

    def __init__(self, timeout: float, clock: Callable[[], float]):
        self.timeout = timeout
        self.clock = clock
        self._last: float | None = None

    def feed(self) -> None:
        self._last = self.clock()

    def expired(self) -> bool:
        return self._last is not None and self.clock() - self._last > self.timeout

    def age(self) -> float:
        """Seconds since the last `feed()` (0 before the first)."""
        return 0.0 if self._last is None else self.clock() - self._last


# franka-interface's own virtual walls (control PC iam-bashful, franka-interface/include/franka-interface/
# termination_handler/termination_handler.h, read 2026-12-09). The bridge runs with ignore_virtual_walls=False,
# so the robot ENDS the skill when any of joint frames 2-7 or the flange comes closer to a wall than its
# margin. Real trial 2 (2026-12-09): the flange reached z 0.084 (bottom wall -0.015 + 0.10 margin) with the
# hand tilted 69 deg to pinch a lying domino, and the robot stopped ("robot_ended_skill"); the twin had no walls.
FRANKA_WALLS = (  # (name, unit normal, offset): the plane n . p = offset
    ("front", (1.0, 0.0, 0.0), 0.75),
    ("left", (0.0, 1.0, 0.0), 0.47),
    ("right", (0.0, 1.0, 0.0), -0.47),
    ("bottom", (0.0, 0.0, 1.0), -0.015),
    ("top", (0.0, 0.0, 1.0), 1.25),
    ("back", (1.0, 0.0, 0.0), -0.46),
)
FRANKA_WALL_FRAMES = ("joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "flange")
FRANKA_WALL_MARGINS = (0.11, 0.11, 0.08, 0.08, 0.07, 0.07, 0.10)  # m, per frame above


def franka_wall_violation(points) -> str | None:
    """Why franka-interface would end the skill for these frame positions (7x3: joint frames 2-7 and
    the flange, base frame), or None."""
    for name, p, margin in zip(FRANKA_WALL_FRAMES, np.asarray(points, dtype=float), FRANKA_WALL_MARGINS):  # noqa: B905
        for wall, n, c in FRANKA_WALLS:
            d = abs(float(np.dot(n, p)) - c)
            if d < margin:
                return f"{name} {d * 1000:.0f} mm from the {wall} wall (margin {margin * 1000:.0f} mm)"
    return None


class WristGuard:
    """The Panda's wrist near its singular pose: joint 6 close to pi lines the axes of joints 5 and 7
    up, the IK then trades j5 against j7 and its commands flip back and forth. On the lab arm
    (2026-12-09, real trial 1, lying dominoes) j6 reached 2.9-3.05 rad while the hand descended to a
    domino near the base and the arm shook: the j5 and j7 commands flipped in opposite directions
    every step, each at the joint-speed cap. The sim arm follows such commands without trouble, so
    the twins scored it a success. Panda model: the arm Jacobian's condition number rises from 9 at
    j6 = 1.6 to ~18 at 3.0 and ~22 at 3.1-3.3.

    `check(q)` returns why the wrist is unsafe, or None: j6 >= `j6_max`, or `flips` j5/j7 jumps of
    more than `jump` rad in opposite directions, alternating, within `window` steps.

    Default j6_max 2.90 (trial 1 of 2026-12-09 shook at 2.9-3.05). For the lab arm, `lab_limits` sets
    2.70, from every real session of 2026-12-10 (bridge log): the runs that went wrong held j6
    at 2.70-2.80 for 3-21 s (domino trials 6, 7, 9, 11: a slow whole-arm swing, a freeze until
    franka-interface ended the skill, j1/j3 shaking at 2+ rad/s), while every run that went fine stayed
    at or below 2.65 (the successful can pyramid: 2.58). The skills had learned to cap j6 at 2.80, just
    under the old 2.90 (set from trial 1 of 2026-12-09, which shook at 2.9-3.05). At 2.70 the guard
    stops trial 6 at 116.7 s, before its swing (~121 s), and trial 11 as its shaking began."""

    def __init__(self, j6_max: float = 2.90, flips: int = 3, window: int = 10, jump: float = 0.02,
                 j4_min: float | None = None):
        self.j6_max, self.flips, self.window, self.jump = float(j6_max), int(flips), int(window), float(jump)
        self.j4_min = None if j4_min is None else float(j4_min)  # lab_limits: -2.95, where the real arm's controller gives up
        self.reset()

    def reset(self) -> None:
        self._prev: np.ndarray | None = None
        self._k = 0
        self._events: list[tuple[int, float]] = []  # (step, sign of the j5 jump) of each opposite j5/j7 jump

    def check(self, q) -> str | None:
        q = np.asarray(q, dtype=float)
        self._k += 1
        if q.size < 7:
            return None
        why = None
        if q[5] >= self.j6_max:
            why = f"j6 {q[5]:.2f} rad >= {self.j6_max:.2f}"
        elif self.j4_min is not None and q[3] <= self.j4_min:
            why = f"j4 {q[3]:.2f} rad <= {self.j4_min:.2f} (the lab arm's controller ends the skill near -3.0)"
        if self._prev is not None:
            d = q - self._prev
            if abs(d[4]) > self.jump and abs(d[6]) > self.jump and np.sign(d[4]) != np.sign(d[6]):
                sgn = float(np.sign(d[4]))
                if not self._events or self._events[-1][1] != sgn:  # alternating: a flip, not a sweep
                    self._events.append((self._k, sgn))
            self._events = [e for e in self._events if self._k - e[0] < self.window]
            if why is None and len(self._events) >= self.flips:
                why = f"j5/j7 flipping ({len(self._events)} alternating opposite jumps in {self.window} steps)"
        self._prev = q.copy()
        return why


class SelfMotionGuard:
    """The arm swinging through its self-motion: the shoulder and elbow turn a lot while the hand
    barely moves. On the lab arm (2026-12-10, domino trial 6) the skill held the hand straight down
    near the base with j6 at 2.80 rad and j4 near its limit; the IK then swung j5/j7 and finally j1 and
    j3 in opposite directions (about 1 rad each in 3 s) with the tool almost still. The operator saw
    violent shaking and pressed the e-stop. No joint, tool-speed or wrist check fired.

    `check(q, fk)` returns why, or None: within the last `window` steps, joints 1-4 moved more than
    `min_travel` rad in total (net, not path) and that travel exceeds `ratio` x (tool translation /
    0.1 m + tool rotation in rad + 0.05). Fitted on every real session of 2026-12-10: only trial 6
    exceeds 1.8 (2.8, at 128.2 s); the highest otherwise is 1.42 (the in-air motion test)."""

    def __init__(self, window: int = 40, min_travel: float = 0.8, ratio: float = 1.8):
        self.window, self.min_travel, self.ratio = int(window), float(min_travel), float(ratio)
        self.reset()

    def reset(self) -> None:
        self._hist: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def check(self, q, fk: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]) -> str | None:
        q = np.asarray(q, dtype=float)
        if q.size < 7:
            return None
        pos, quat = fk(q)
        self._hist.append((q.copy(), np.asarray(pos, dtype=float).copy(), np.asarray(quat, dtype=float).copy()))
        if len(self._hist) > self.window:
            self._hist.pop(0)
        if len(self._hist) < self.window:
            return None
        q0, p0, r0 = self._hist[0]
        travel = float(np.abs(q[:4] - q0[:4]).sum())
        if travel <= self.min_travel:
            return None
        moved = float(np.linalg.norm(self._hist[-1][1] - p0))
        dot = abs(float(np.dot(self._hist[-1][2], r0)))  # quaternions (w, x, y, z), sign-free
        turned = 2.0 * float(np.arccos(min(1.0, dot)))
        score = travel / (moved / 0.1 + turned + 0.05)
        if score > self.ratio:
            return (f"self-motion: joints 1-4 moved {travel:.2f} rad in {self.window} steps while the tool "
                    f"moved {moved * 1000:.0f} mm and turned {turned:.2f} rad")
        return None


class JerkGuard:
    """The arm jerking back and forth: joints reversing direction hard, again and again. Domino trial 18
    (2026-12-11) jerked stop-go between two postures until the operator pressed the e-stop; trial 11
    (2026-12-10) jerked at 15 s; can trial 1 (2026-12-10) swung down to the table. None of the existing
    checks fired.

    `check(q)` takes the MEASURED joints each step and returns why, or None. Score: over the last `window`
    steps, the sum over joints of |change of velocity| at every step where a joint's velocity changes sign
    with both sides above `vmin` rad/s. Measured on every real session with arrays (12-10 and 12-11):
    every good run <= 3.6; can trial 1 10.1, domino trial 17 (at the controller's own stop) 11.9,
    trial 11 20.8, trial 18 21.8. A trip score of 6 stops all four and none of the good runs."""

    def __init__(self, max_score: float, dt: float, window: int = 40, vmin: float = 0.02):
        self.max_score, self.dt, self.window, self.vmin = float(max_score), float(dt), int(window), float(vmin)
        self.reset()

    def reset(self) -> None:
        self._q: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._hits: list[float] = []

    def check(self, q) -> str | None:
        q = np.asarray(q, dtype=float)[:7]
        if q.size < 7:
            return None
        hit = 0.0
        if self._q is not None:
            v = (q - self._q) / self.dt
            if self._v is not None:
                rev = (np.sign(v) != np.sign(self._v)) & (np.abs(v) > self.vmin) & (np.abs(self._v) > self.vmin)
                hit = float(np.abs(v - self._v)[rev].sum())
            self._v = v
        self._q = q.copy()
        self._hits.append(hit)
        if len(self._hits) > self.window:
            self._hits.pop(0)
        score = sum(self._hits)
        if score > self.max_score:
            return (f"jerk: joints reversed hard {sum(1 for h in self._hits if h > 0)} times in "
                    f"{self.window} steps (score {score:.1f} > {self.max_score:.1f})")
        return None


class Safety:
    def __init__(self, limits: SafetyLimits, workspace: Workspace):
        self.limits = limits
        self.workspace = workspace
        self._active: set[str] = set()
        self._v: np.ndarray | None = None

    def reset(self) -> None:
        self._active = set()
        self._v: np.ndarray | None = None  # joint velocity of the last command (for joint_accel)

    def _report(self, name: str, on: bool) -> list[str]:
        """`name` once when the condition starts; again only after it has cleared."""
        if on and name not in self._active:
            self._active.add(name)
            return [name]
        if not on:
            self._active.discard(name)
        return []

    def check_action(self, action: Action, fk: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]) -> tuple[Action | None, list[str]]:
        """The action to execute (None = hold the last command) and any safety events."""
        if action.mode == "ee":
            inside = self.workspace.contains(action.ee_pos)
            events = self._report("safety:workspace", not inside)
            return (action if inside else replace(action, ee_pos=self.workspace.clamp(action.ee_pos))), events
        pos, _ = fk(np.asarray(action.joint_targets, dtype=float))
        inside = self.workspace.contains(pos)
        return (action if inside else None), self._report("safety:workspace", not inside)

    def limit_joints(self, q_des: np.ndarray, q_prev: np.ndarray, dt: float,
                     fk: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[np.ndarray, list[str]]:
        """Pull a joint target back to the joint-speed cap and, given `fk`, to the tool-speed cap.

        The tool-speed cap (`ee_speed`) is applied by the controller's reference generator only for
        ee-mode actions. A skill that sends JOINT targets bypassed it: on the lab arm (2026-12-09,
        real trial 3, `--speed 0.05`) the hand swept 35 cm at up to 0.37 m/s with only the 1 rad/s
        joint cap in force. Pass `fk` for joint-mode actions so the tool point obeys `ee_speed` too."""
        dq = q_des - q_prev
        step = self.limits.joint_speed * dt
        over = bool(np.any(np.abs(dq) > step))
        events = self._report("safety:joint_speed", over)
        # scale the whole step, so the joints stay coordinated and the tool keeps its direction
        q = q_prev + dq * (step / np.max(np.abs(dq))) if over else q_des
        q, ev = self._limit_accel(q, q_des, q_prev, dt)
        events += ev
        if fk is None:
            self._v = (q - q_prev) / dt
            return q, events
        cap = self.limits.ee_speed * dt
        p0 = np.asarray(fk(q_prev)[0], dtype=float)
        fast = False
        for _ in range(3):  # the tool path is nearly linear in a small joint step: a few rescales settle it
            moved = float(np.linalg.norm(np.asarray(fk(q)[0], dtype=float) - p0))
            if moved <= cap * 1.001:
                break
            fast = True
            q = q_prev + (q - q_prev) * (cap / moved)
        self._v = (q - q_prev) / dt
        return q, events + self._report("safety:ee_speed", fast)

    def _limit_accel(self, q: np.ndarray, q_des: np.ndarray, q_prev: np.ndarray, dt: float) -> tuple[np.ndarray, list[str]]:
        """Each joint's velocity changes by at most `joint_accel * dt` per step, and slows in time to
        stop at the target (v <= sqrt(2 a d)), so a command never jumps from rest to full speed or
        reverses at once. Off when `joint_accel` is None."""
        a = self.limits.joint_accel
        if a is None:
            return q, []
        v_prev = np.zeros_like(q) if self._v is None or self._v.shape != q.shape else self._v
        v_want = (q - q_prev) / dt
        v = v_prev + np.clip(v_want - v_prev, -a * dt, a * dt)
        d = q_des - q_prev
        h = 0.5 * a * dt  # the discrete-time braking speed: stop at the target decelerating at `a`
        brake = -h + np.sqrt(h * h + 2.0 * a * np.abs(d))
        v = np.clip(v, -brake, brake)
        v = np.clip(v, -self.limits.joint_speed, self.limits.joint_speed)
        toward = np.sign(v) == np.sign(d)
        v = np.where(toward & (np.abs(v) * dt > np.abs(d)), d / dt, v)  # never step past the target
        out = q_prev + v * dt
        bound = bool(np.any(np.abs(out - q) > 1e-9))
        return out, self._report("safety:joint_accel", bound)

    def force_exceeded(self, force: np.ndarray | None) -> bool:
        return force is not None and float(np.linalg.norm(force)) > self.limits.force


class GuardedSkill:
    """Wraps a skill so that an exception in `act` stops the arm before it propagates.

    The harness catches a crashing skill and records the episode as `exception`, but it does not
    tell the env. On hardware the arm must be stopped first.
    """

    def __init__(self, skill: Skill, env):
        self.skill = skill
        self.env = env
        self.name = skill.name
        self.version = skill.version

    def reset(self, task: TaskSpec) -> None:
        self.skill.reset(task)

    def act(self, obs: Observation) -> Action:
        try:
            return self.skill.act(obs)
        except Exception as e:
            self.env.stop(f"exception:{type(e).__name__}")
            raise
