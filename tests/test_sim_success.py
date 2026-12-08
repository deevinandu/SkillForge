"""T1: the success predicate for compound specs (object_on_object, all_of), on TRUE positions."""

import json

import numpy as np
import pytest

from skillforge.contracts import TaskSpec
from skillforge.sim import is_success
from skillforge.sim.success import footprint_radius


def _task(stub_task, success: dict) -> TaskSpec:
    d = json.loads(stub_task.model_dump_json())
    cube = d["scene"]["objects"][0]
    d["scene"]["objects"].append({**cube, "name": "top"})
    d["success"] = success
    return TaskSpec.model_validate(d)


def _stack(t: TaskSpec, dx: float = 0.0, dz: float = 0.0) -> dict[str, np.ndarray]:
    h = float(t.scene.object("cube").size[2])
    base = np.array([0.5, 0.0, h])
    return {"cube": base, "top": base + [dx, 0.0, 2 * h + dz]}


ON = {"kind": "object_on_object", "object": "top", "support": "cube"}


def test_object_on_object(stub_task):
    t = _task(stub_task, ON)
    r = footprint_radius(t.scene.object("cube"))
    start = _stack(t)
    assert is_success(t, _stack(t), start)
    assert is_success(t, _stack(t, dx=0.9 * r, dz=0.008), start)
    assert not is_success(t, _stack(t, dx=1.1 * r), start)  # off the edge
    assert not is_success(t, _stack(t, dz=0.03), start)  # hovering (e.g. still in the gripper)
    assert not is_success(t, _stack(t, dz=-2 * float(t.scene.object("cube").size[2])), start)  # beside it
    m = _task(stub_task, {**ON, "xy_margin": 0.5 * r})
    assert not is_success(m, _stack(m, dx=0.6 * r), start)


def test_all_of_needs_every_leaf(stub_task):
    bin_ = stub_task.scene.region("bin")
    t = _task(
        stub_task,
        {"kind": "all_of", "conditions": [ON, {"kind": "object_in_region", "object": "cube", "region": "bin"}]},
    )
    on = _stack(t)
    assert not is_success(t, on, on)  # stacked, but not in the bin
    c = np.asarray(bin_.center, dtype=float)
    h = float(t.scene.object("cube").size[2])
    in_bin = {"cube": np.array([c[0], c[1], c[2]]), "top": np.array([c[0], c[1], c[2] + 2 * h])}
    assert is_success(t, in_bin, on)
    in_bin["top"] = in_bin["top"] + [0.2, 0, 0]
    assert not is_success(t, in_bin, on)


def test_leaf_specs_unchanged(stub_task):
    p = {"cube": np.asarray(stub_task.scene.region("bin").center, dtype=float)}
    assert is_success(stub_task, p, p)
    with pytest.raises(KeyError):
        is_success(_task(stub_task, ON), p, p)  # the env must report every object the spec names


def _row(stub_task) -> TaskSpec:
    """Two dominoes ('a', 'b') with spots, success = both toppled +x from their spots."""
    d = json.loads(stub_task.model_dump_json())
    box = {**d["scene"]["objects"][0], "shape": "box", "size": [0.008, 0.0128, 0.025]}
    d["scene"]["objects"] = [{**box, "name": n} for n in ("a", "b")]
    d["scene"]["regions"] = d["scene"].get("regions", []) + [
        {"name": f"spot_{n}", "center": [x, 0.0, 0.025], "half_extents": [0.004, 0.004, 0.004]}
        for n, x in (("a", 0.44), ("b", 0.474))]
    d["success"] = {"kind": "all_of", "conditions": [
        {"kind": "object_toppled", "object": n, "direction": [1.0, 0.0], "from_region": f"spot_{n}"} for n in ("a", "b")]}
    return TaskSpec.model_validate(d)


UP = np.array([1.0, 0.0, 0.0, 0.0])
DOWN_X = np.array([np.cos(0.7), 0.0, np.sin(0.7), 0.0])  # 1.4 rad about +y: top went to +x
SPOT = {"a": np.array([0.44, 0.0, 0.025]), "b": np.array([0.474, 0.0, 0.025])}
AWAY = {"a": np.array([0.40, 0.10, 0.025]), "b": np.array([0.47, 0.10, 0.025])}


def test_toppled_from_region(stub_task):
    from skillforge.sim.success import SetupTracker

    t = _row(stub_task)
    fallen = {"a": DOWN_X, "b": DOWN_X}

    # knocked over before the row was ever set up: does not count
    tr = SetupTracker(t)
    tr.update(AWAY, {"a": UP, "b": UP})
    tr.update(SPOT, {"a": UP, "b": DOWN_X})  # b fell while a was being placed
    tr.update(SPOT, fallen)
    assert not is_success(t, SPOT, SPOT, quats=fallen, after_setup=tr.after_setup)

    # set up (both upright on their spots, untouched), then toppled: counts
    tr = SetupTracker(t)
    assert tr.update(SPOT, {"a": UP, "b": UP}) == ["set_up"]
    tr.update(SPOT, {"a": DOWN_X, "b": UP})
    tr.update(SPOT, fallen)
    assert is_success(t, SPOT, SPOT, quats=fallen, after_setup=tr.after_setup)

    # the gripper still touching one: not set up yet; b knocked over on release does not count
    tr = SetupTracker(t)
    assert tr.update(SPOT, {"a": UP, "b": UP}, touched={"b"}) == []
    tr.update(SPOT, {"a": UP, "b": DOWN_X})
    tr.update(SPOT, fallen)
    assert not is_success(t, SPOT, SPOT, quats=fallen, after_setup=tr.after_setup)

    # knocked over early, stood back up on its spot, then the row toppled: counts
    tr = SetupTracker(t)
    tr.update(SPOT, {"a": UP, "b": DOWN_X})
    tr.update(SPOT, {"a": UP, "b": UP})
    tr.update(SPOT, fallen)
    assert is_success(t, SPOT, SPOT, quats=fallen, after_setup=tr.after_setup)

    with pytest.raises(ValueError, match="after_setup"):
        is_success(t, SPOT, SPOT, quats=fallen)
