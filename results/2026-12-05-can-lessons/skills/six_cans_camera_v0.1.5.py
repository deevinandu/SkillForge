"""Six-can pyramid: library PickPlace per can (row, middle, top), low carry, capped carry speed."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, Observation, TaskSpec
from skillforge.skills.pick_place import PickPlace


class _RowPick(PickPlace):
    closing_axis = (0.0, 1.0, 0.0)
    hover = 0.05
    settle_steps = 40
    tol = 0.003
    verify_margin = 0.2
    place_retries = 0


class Scratch:
    name = "scratch"
    version = "0.1.4"
    lift_step = 0.006
    lift_zone = 0.03

    max_step = 0.012
    mid_clip = 0.005
    open_step = 1.0
    z_lift = 0.004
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
        self.grasp_z = None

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
            sub.place_obj[2] = base_xy[2] + self.z_lift
        a = sub.act(obs)
        if a.mode == "ee" and a.ee_pos is not None:
            cap = self.max_step if a.gripper > 0.5 else self.open_step
            if a.gripper > 0.5:
                if self.grasp_z is None:
                    self.grasp_z = float(obs.ee_pos[2])
                if name == "cyl_6" and obs.ee_pos[2] < self.grasp_z + self.lift_zone:
                    cap = self.lift_step
            else:
                self.grasp_z = None
            d = np.asarray(a.ee_pos, dtype=float) - obs.ee_pos
            n = float(np.linalg.norm(d))
            if n > cap:
                a.ee_pos = obs.ee_pos + d * (cap / n)
        return a
