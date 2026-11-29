"""The sim twin with the lab's wrong estimate of a HELD can: off by a fixed offset.

What it reproduces (T7, 2026-11-28): the skill aims a held can from the perception's estimate of
it. On the lab arm that estimate was wrong while the can was held, so the skill misplaced it:
- trials 8-9: can 1 never released; the align target jumped and alignment never settled;
- trial 10 (runs/real/20261128-172050-*): five cans placed, each released 20-23 mm above its
  support (hand height at release minus at grasp, which does not depend on perception).

The cause was NOT the camera and NOT the skill: `real/background.py` `TablePerception` booked
the held can's offset when the gripper's width reading first said "closed on a can", which came
6-10 steps after the grip, with the lift already 21-22 mm up. Every held can was booked
(-4..-8, 0..+3, -21..-22) mm off, i.e. about (-6, +2, -21) mm. That is fixed in TablePerception
(the offset is now taken at the grasp). This twin keeps the bug reproducible in sim: the
seed skill, 100/100 with the true view, fails here.

`HeldViewEnv` wraps `MujocoEnv` and adds `bias` (metres, world frame) to the observed position of
every movable object lifted more than `lift_tol` above its starting height. The success check
and every event still come from the TRUE sim state (CLAUDE.md); only `Observation.objects` changes.
Do not train or gate a skill on it to "fix" the lab: that would learn a workaround for a fixed
perception bug.
"""

from __future__ import annotations

import copy

import numpy as np

from skillforge.contracts import Observation, StepInfo, TaskSpec

DEFAULT_BIAS = (-0.006, 0.002, -0.021)  # measured, see above
LIFT_TOL = 0.01  # metres above its starting height at which an object counts as held


class HeldViewEnv:
    def __init__(self, task: TaskSpec, bias=DEFAULT_BIAS, lift_tol: float = LIFT_TOL, **kwargs):
        from skillforge.sim.mujoco_env import MujocoEnv

        self.env = MujocoEnv(task, **kwargs)
        self.bias = np.asarray(bias, dtype=float)
        self.lift_tol = lift_tol
        self._rest: dict[str, float] = {}

    def __getattr__(self, name):  # everything else is the twin's
        return getattr(self.env, name)

    def _view(self, obs: Observation) -> Observation:
        objs = dict(obs.objects)
        for name, st in objs.items():
            if name in self._rest and float(st.pos[2]) > self._rest[name] + self.lift_tol:
                st = copy.copy(st)
                st.pos = np.asarray(st.pos, dtype=float) + self.bias
                objs[name] = st
        out = copy.copy(obs)
        out.objects = objs
        return out

    def reset(self, seed: int) -> Observation:
        obs = self.env.reset(seed)
        movable = {o.name for o in self.env.task.scene.objects if not o.fixed}
        self._rest = {n: float(s.pos[2]) for n, s in obs.objects.items() if n in movable}
        return self._view(obs)

    def step(self, action) -> tuple[Observation, StepInfo]:
        obs, info = self.env.step(action)
        return self._view(obs), info


def make_env(task: TaskSpec, **kwargs) -> HeldViewEnv:
    return HeldViewEnv(task, **kwargs)
