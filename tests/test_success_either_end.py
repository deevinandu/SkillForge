"""A domino counts as restood on either end: its two ends look and stand the same."""

import json
from pathlib import Path

import numpy as np

from skillforge.contracts import TaskSpec
from skillforge.sim.success import RestandTracker, end_tilt, is_success

TASK = TaskSpec.model_validate(json.loads(
    (Path(__file__).parent.parent / "tasks" / "franka_rebuild_fallen_dominoes_lab.json").read_text()))
NAMES = [f"domino_{i}" for i in range(1, 5)]


def rot_y(a):  # (w, x, y, z) for a rotation about world y
    return np.array([np.cos(a / 2), 0.0, np.sin(a / 2), 0.0])


FLAT, UP, DOWN = rot_y(np.pi / 2), rot_y(0.0), rot_y(np.pi)
TO_PLUS_X_FROM_UP = rot_y(1.3)               # body z leaning toward +x
TO_PLUS_X_FROM_DOWN = rot_y(np.pi + 1.3)     # stood on its other end, top end leaning toward +x


def test_end_tilt_is_symmetric():
    assert end_tilt(UP) < 1e-9 and end_tilt(DOWN) < 1e-9
    assert abs(end_tilt(FLAT) - np.pi / 2) < 1e-9


def test_restood_on_either_end_then_toppled_toward_plus_x():
    lane = TASK.scene.region("lane")
    for stood, fallen in ((UP, TO_PLUS_X_FROM_UP), (DOWN, TO_PLUS_X_FROM_DOWN)):
        tr = RestandTracker(TASK)
        tr.update({n: FLAT for n in NAMES})
        ev = tr.update({n: stood for n in NAMES})
        assert sorted(ev) == sorted(f"restood:{n}" for n in NAMES)
        pos = {n: np.asarray(lane.center, float) for n in NAMES}
        quats = {n: fallen for n in NAMES}
        assert is_success(TASK, pos, pos, quats=quats, restood=tr.restood, restood_up=tr.up)
        # still standing on the end it was stood on: not toppled
        assert not is_success(TASK, pos, pos, quats={n: stood for n in NAMES},
                              restood=tr.restood, restood_up=tr.up)


def test_stood_on_its_other_end_toppled_toward_minus_x_fails():
    lane = TASK.scene.region("lane")
    tr = RestandTracker(TASK)
    tr.update({n: FLAT for n in NAMES})
    tr.update({n: DOWN for n in NAMES})
    pos = {n: np.asarray(lane.center, float) for n in NAMES}
    # the same pose that passes from UP is a fall toward -x for a domino stood on its other end
    assert not is_success(TASK, pos, pos, quats={n: TO_PLUS_X_FROM_UP for n in NAMES},
                          restood=tr.restood, restood_up=tr.up)
