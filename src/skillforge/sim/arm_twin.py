"""One sim twin per physical arm: the same robot model, with that arm's own quirks.

The lab has two Frankas. Skills, lessons and the transfer experiment (agents/transfer.py) need
to tell them apart in sim, because what makes a skill fail on one arm and not on the other is
not the model (both are Pandas) but the arm: how late its gripper acts, where its hand really
ends up for a commanded pose, whether skills can read its contact force. `ArmQuirks` names those
differences; `ArmTwinEnv` wraps any env from `skillforge.sim.make_env` and applies them. Success
and every event still come from the TRUE sim state (CLAUDE.md).

Quirks (all optional; zero = the plain twin):
- `grip_delay`: control steps between a gripper command and the fingers acting on it. The lab
  Franka's width reading starts to move 5-8 steps after a close command and settles at +17-20
  (T7 trials 10-11; `real/lab_twin.py` fits 10).
- `tcp_bias`: metres between where the arm believes its TCP is and where it is (calibration or a
  joint that sits short of its command; T7 saw joint 6 lag 0.05-0.075 rad, ~1 cm at the hand).
  The hand goes to command + bias, and reports itself at true - bias, so a skill closing the loop
  on `ee_pos` does not see it; objects are seen where they are.
- `hide_force`: `Observation.contact_force` is None (the lab hides the force estimate from skills).
- `force_limit`: a true contact force above it ends the episode (`safety:force`), as RealEnv does.

Arms are JSON files in `robots/` (`ArmQuirks`); `make_env_for(name)` builds a factory, and the
module attributes `franka_ideal`, `franka_lab_1`, `franka_lab_2` are factories for the sandbox's
`--env module:attr`. **The lab_2 quirks are not measured**: it is a second Franka with plausible,
different numbers, there to test whether a library built on lab_1 transfers.
"""

from __future__ import annotations

import copy
import json
from collections import deque
from functools import cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from skillforge.contracts import Action, Observation, StepInfo, TaskSpec

ROBOTS_DIR = Path(__file__).resolve().parents[3] / "robots"


class ArmQuirks(BaseModel):
    name: str
    model: str = "franka_panda"  # the sim model (RobotSpec.source decides it; this is a label)
    grip_delay: int = Field(0, ge=0, le=60)
    tcp_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hide_force: bool = False
    force_limit: float | None = None
    measured: bool = False  # True only for numbers fitted to the real arm
    notes: str = ""


@cache
def load_quirks(name: str) -> ArmQuirks:
    """`robots/<name>.json`, or a path to such a file."""
    p = Path(name)
    if not p.suffix:
        p = ROBOTS_DIR / f"{name}.json"
    return ArmQuirks.model_validate(json.loads(p.read_text()))


class ArmTwinEnv:
    def __init__(self, task: TaskSpec, quirks: ArmQuirks, inner=None, **kwargs):
        if inner is None:
            from skillforge.sim import make_env

            inner = make_env(task, **kwargs)
        self.env = inner
        self.task = task
        self.quirks = quirks
        self.bias = np.asarray(quirks.tcp_bias, dtype=float)

    def __getattr__(self, name):  # everything else is the inner env's
        return getattr(self.env, name)

    def _act(self, action: Action) -> Action:
        out = copy.copy(action)
        if self.quirks.grip_delay:
            self._grip_q.append(float(action.gripper))
            out.gripper = self._grip_q[0]
        if action.ee_pos is not None and self.bias.any():
            out.ee_pos = np.asarray(action.ee_pos, dtype=float) + self.bias
        return out

    def _view(self, obs: Observation) -> Observation:
        if not (self.bias.any() or self.quirks.hide_force):
            return obs
        out = copy.copy(obs)
        if self.bias.any():
            out.ee_pos = np.asarray(obs.ee_pos, dtype=float) - self.bias
        if self.quirks.hide_force:
            out.contact_force = None
        return out

    def reset(self, seed: int) -> Observation:
        obs = self.env.reset(seed)
        n = self.quirks.grip_delay + 1
        self._grip_q: deque = deque([0.0] * n, maxlen=n)
        return self._view(obs)

    def step(self, action: Action) -> tuple[Observation, StepInfo]:
        obs, info = self.env.step(self._act(action))
        f = obs.contact_force  # the true one, before _view hides it
        lim = self.quirks.force_limit
        if lim is not None and f is not None and float(np.linalg.norm(f)) > lim:
            info = copy.copy(info)
            info.events = [*info.events, "safety:force"]
            info.terminated = True
        return self._view(obs), info


def make_env_for(name: str):
    """A factory `task -> ArmTwinEnv` for the arm in `robots/<name>.json`."""

    def factory(task: TaskSpec, **kwargs) -> ArmTwinEnv:
        return ArmTwinEnv(task, load_quirks(name), **kwargs)

    factory.__name__ = name
    return factory


franka_ideal = make_env_for("franka_ideal")
franka_lab_1 = make_env_for("franka_lab_1")
franka_lab_2 = make_env_for("franka_lab_2")
