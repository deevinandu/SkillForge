"""Pyramid of three cans: run the library PickPlace once per can, fingers closing across the row."""

from __future__ import annotations

import numpy as np

from skillforge.contracts import Action, ObjectInRegion, Observation, TaskSpec
from skillforge.skills.pick_place import PickPlace


class _RowPick(PickPlace):
    closing_axis = (0.0, 1.0, 0.0)  # row runs along x; keep fingers off the neighbours
    drop_height = 0.008
    max_step = 0.012  # m per control step while carrying: gentle accelerations
    hover = 0.05
    verify_margin = 0.0
    place_retries = 3  # release the top can slightly above its seat instead of pressing it in

    def reset(self, task: TaskSpec) -> None:
        super().reset(task)
        self.ctx.monitor = type(self.ctx.monitor)(window=8, dev_tol=0.07, dev_hard=0.12)
        self.top = bool(self.place_obj[2] > 0.08)
        self.base_xy = self.place_obj[:2].copy()
        self.row_samples: list[np.ndarray] = []
        if self.top:
            self.place_obj = self.place_obj + [0.0, 0.0, self.drop_height]

    def _plan(self, obs, c):
        r = super()._plan(obs, c)
        if r is None and "grasp" in c.bb:
            c.bb["grasp"] = np.asarray(c.bb["grasp"], dtype=float) + [0.0, 0.0, 0.0]
        return r

    def act(self, obs: Observation) -> Action:
        if self.top and "cyl_1" in obs.objects and "cyl_2" in obs.objects:
            mid = 0.5 * (np.asarray(obs.objects["cyl_1"].pos[:2]) + np.asarray(obs.objects["cyl_2"].pos[:2]))
            self.row_samples = (self.row_samples + [mid])[-30:]
            m = np.mean(self.row_samples, axis=0)
            # sit the top can midway between the two placed cans (within the goal tolerance)
            self.place_obj[:2] = self.base_xy + np.clip(m - self.base_xy, -0.005, 0.005)
        a = super().act(obs)
        if a.mode == "ee" and a.ee_pos is not None and a.gripper > 0.5 and self.top:
            d = np.asarray(a.ee_pos, dtype=float) - obs.ee_pos
            n = float(np.linalg.norm(d))
            if n > self.max_step:
                a.ee_pos = obs.ee_pos + d * (self.max_step / n)
        return a


class Scratch:
    name = "scratch"
    version = "0.0.2"

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        conds = getattr(task.success, "conditions", None) or [task.success]
        self.subs = []
        for c in conds:
            sub = _RowPick()
            sub.reset(task.model_copy(update={"success": ObjectInRegion(object=c.object, region=c.region)}))
            self.subs.append(sub)
        self.i = 0

    def act(self, obs: Observation) -> Action:
        while self.i < len(self.subs) - 1 and not self.subs[self.i].runner.status.running:
            self.i += 1
        return self.subs[self.i].act(obs)
