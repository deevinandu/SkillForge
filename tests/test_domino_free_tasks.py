"""The from-scratch domino tasks: no ledge hint, and every domino must be stood up before it counts as
toppled (without `restood` an agent passed by laying fallen dominoes flat in the lane)."""

import json
from pathlib import Path

import pytest

from skillforge.contracts import AllOf, ObjectToppled, TaskSpec

TASKS = Path(__file__).resolve().parents[1] / "tasks"
FREE = ["franka_rebuild_fallen_dominoes_free", "panda_locked_rebuild_fallen_dominoes_free",
        "franka_standup_one_domino_free", "panda_locked_standup_one_domino_free",
        "franka_rebuild_2_fallen_dominoes_free", "franka_rebuild_3_fallen_dominoes_free",
        "panda_locked_rebuild_2_fallen_dominoes_free", "panda_locked_rebuild_3_fallen_dominoes_free"]


def _leaves(c):
    return [x for k in c.conditions for x in _leaves(k)] if isinstance(c, AllOf) else [c]


@pytest.mark.parametrize("name", FREE)
def test_free_domino_task_requires_restanding_and_hides_the_ledge(name):
    task = TaskSpec.model_validate(json.loads((TASKS / f"{name}.json").read_text()))
    assert task.id == name
    leaves = _leaves(task.success)
    assert leaves and all(isinstance(x, ObjectToppled) and x.restood for x in leaves)
    assert {x.object for x in leaves} == {o.name for o in task.scene.objects}
    assert not any(f.ledge for f in task.scene.fixtures)  # standing dominoes up on the shelf edge is not hinted
    assert any(f.name.startswith("shelf") for f in task.scene.fixtures)  # but the shelves are there
