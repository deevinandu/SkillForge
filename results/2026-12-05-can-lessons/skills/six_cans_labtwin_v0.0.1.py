"""Six-can pyramid: library PickPlace per can (row, middle, top), low carry, capped carry speed."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.pick_place import PickPlace


class _RowPick(PickPlace):
    closing_axis = (0.0, 1.0, 0.0)
    hover = 0.05
    verify_margin = 0.0
    place_retries = 3


class Scratch:
    name = "scratch"
    version = "0.0.1"

    max_step = 0.008
    mid_clip = 0.005
    # (can, bases it rests on)
    plan = [
        ("cyl_1", ()),
        ("cyl_2", ()),
        ("cyl_3", ()),
        ("cyl_4", ("cyl_1", "cyl_2")),
        ("cyl_5", ("cyl_2", "cyl_3")),
        ("cyl_6", ("cyl_4", "cyl_5")),
    ]

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        self.log: list[str] = []
        conds = {c.object: c for c in task.success.conditions}
        self.stages = []
        for name, bases in self.plan:
            if name not in conds:
                continue
            sub = _RowPick()
            sub.reset(task.model_copy(update={"success": conds[name]}))
            self.stages.append((name, bases, sub, sub.place_obj.copy()))
        self.i = 0
        self.last = None

    def act(self, obs: Observation) -> Action:
        while self.i < len(self.stages):
            name, bases, sub, base_xy = self.stages[self.i]
            if not sub.runner.status.running:
                self.log.append(f"stage {name}: {sub.runner.status}")
                self.i += 1
                continue
            break
        else:
            return Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=0.0)
        if bases and all(b in obs.objects for b in bases):
            mid = np.mean([obs.objects[b].pos[:2] for b in bases], axis=0)
            sub.place_obj[:2] = base_xy[:2] + np.clip(mid - base_xy[:2], -self.mid_clip, self.mid_clip)
        a = sub.act(obs)
        if bases and a.mode == "ee" and a.ee_pos is not None and a.gripper > 0.5:
            d = np.asarray(a.ee_pos, dtype=float) - obs.ee_pos
            n = float(np.linalg.norm(d))
            if n > self.max_step:
                a.ee_pos = obs.ee_pos + d * (self.max_step / n)
        return a
