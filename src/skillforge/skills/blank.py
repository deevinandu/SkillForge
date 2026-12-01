"""A blank seed for from-scratch runs: there is no program yet.

`skillforge forge --from-scratch` starts the repair loop from this, as ASPIRE's actor starts a task
by writing its first program (`v00`) from the task and the allowed API, not from a human-written
skill. It holds the arm still, so round 0 scores 0 and records the baseline.

THIS IS A PLACEHOLDER. Replace the body of `Scratch` with a complete program for the task in
task.json: read the TaskSpec in `reset`, act on observations in `act`. Keep the class name.
"""

from __future__ import annotations

from skillforge.contracts import Action, Observation, TaskSpec


class Scratch:
    name = "scratch"
    version = "0.0.0"

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        self.log: list[str] = ["blank seed: no program yet"]

    def act(self, obs: Observation) -> Action:
        return Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
