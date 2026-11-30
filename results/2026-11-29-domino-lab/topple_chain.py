"""ToppleChain 0.4.1 for the lab domino task: "on its spot" is the TASK's spot, not a fixed tolerance.

ToppleChain 0.4.0 (src/skillforge/skills/dominoes.py) counts a domino as on its spot within 6 mm
across and 8 mm along the lane. The lab task (tasks/franka_setup_domino_chain_lab.json) judges the
set-up on spots of +-4 mm (`object_toppled.from_region`), so a domino 4-8 mm off was never repaired
and the row was pushed before it was set up: a toppled row that does not count.

On the camera twin (the lab camera's view, held dominoes booked with the hand) this happened in
2 of 10 seeds: a 24 g domino held by its width swings ~8 mm in the fingers during the carry, the
booking cannot see that, the camera finds it after the release, but 7 mm was "on the spot".

0.4.1 sets `lat_tol` / `along_tol` from the task's spot regions (half extent minus `margin`), never
looser than 0.4.0's. Nothing else changes. Loadable as a `SkillSource` (imports only skillforge.*).
"""

from __future__ import annotations

from skillforge.contracts import TaskSpec
from skillforge.skills.dominoes import ToppleChain as _ToppleChain


class ToppleChain(_ToppleChain):
    version = "0.4.1"
    margin = 0.0005  # metres inside the task's spot

    def reset(self, task: TaskSpec) -> None:
        super().reset(task)
        lat, along = type(self).lat_tol, type(self).along_tol
        for name in self.order:
            try:
                h = task.scene.region(f"spot_{name}").half_extents
            except KeyError:
                continue
            # the lane runs along self.d; spots are axis-aligned boxes
            ax, ay = abs(float(self.d[0])), abs(float(self.d[1]))
            h_along = ax * float(h[0]) + ay * float(h[1])
            h_lat = ay * float(h[0]) + ax * float(h[1])
            along = min(along, h_along - self.margin)
            lat = min(lat, h_lat - self.margin)
        self.lat_tol, self.along_tol = lat, along
