"""The perception library's scorer and loop plumbing (no rendering, no agent calls)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from skillforge.real import domino_perception_forge as pf
from skillforge.real import domino_score as ds
from skillforge.real.dominoes import _qmul, box_quat

SIDE = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])


def test_pose_class_tells_standing_leaning_flat_and_side():
    assert ds.pose_class(box_quat(0.3, 0.0)) == "standing"
    assert ds.pose_class(box_quat(0.3, 0.6)) == "leaning"
    assert ds.pose_class(box_quat(0.3, np.pi / 2)) == "flat"
    assert ds.pose_class(_qmul(box_quat(0.3, np.pi / 2), SIDE)) == "side"


def test_axis_error_is_modulo_180_degrees():
    a = box_quat(0.2, np.pi / 2)
    assert ds.axis_error(a, box_quat(0.2 + np.pi, np.pi / 2)) == pytest.approx(0.0, abs=1e-6)
    assert ds.axis_error(a, box_quat(0.2 + math.radians(20), np.pi / 2)) == pytest.approx(math.radians(20), abs=1e-6)
    # a standing domino: its face normal
    assert ds.axis_error(box_quat(0.0, 0.0), box_quat(math.radians(5), 0.0)) == pytest.approx(math.radians(5), abs=1e-6)


def _fr(goods, phantoms=0):
    fr = ds.FrameResult(0, 0, "start", phantoms=phantoms)
    fr.dominoes = [ds.DominoResult(0, 0, "start", f"d{i}", "flat", True, good=g) for i, g in enumerate(goods)]
    return fr


def test_paired_counts_dominoes_only_one_side_gets_right():
    g = ds.paired([_fr([True, False, False, True])], [_fr([True, True, True, False], phantoms=2)])
    assert (g["cand_only"], g["parent_only"], g["n"]) == (2, 1, 4)
    assert g["phantoms_cand"] == 2 and 0 < g["p_value"] < 1


def test_summarize_and_worst_name_the_misses():
    fr = _fr([True, False])
    fr.dominoes[1].found = False
    s = ds.summarize([fr])
    assert s["good"] == 0.5 and s["found"] == 0.5
    assert any("MISSED" in w for w in ds.worst([fr]))


def test_the_estimator_file_round_trips_and_keeps_its_interface(tmp_path):
    code = pf.to_workspace(pf.ESTIMATOR_SRC.read_text())
    assert "from ." not in code
    assert pf.to_package(code) == pf.ESTIMATOR_SRC.read_text()
    f = tmp_path / "estimator.py"
    f.write_text(code)
    assert pf.check_interface(f) == ""
    f.write_text(code.replace("min_points: int = 100", "min_points: int = 20"))
    assert "min_points" in pf.check_interface(f)


def test_gate_needs_a_paired_gain_and_no_worse_real_frame():
    real = {"found": 4, "phantoms": 1}
    gate = {"cand_only": 20, "parent_only": 3, "p_value": 0.0001, "phantoms_parent": 10, "phantoms_cand": 9}
    assert pf._accept(gate, real, real, {"crashes": 0}, 0.05)[0]
    assert not pf._accept({**gate, "p_value": 0.2}, real, real, {"crashes": 0}, 0.05)[0]
    assert not pf._accept(gate, real, {"found": 3, "phantoms": 1}, {"crashes": 0}, 0.05)[0]
    assert not pf._accept({**gate, "phantoms_cand": 30}, real, real, {"crashes": 0}, 0.05)[0]


def test_lessons_render_with_their_camera_scope(tmp_path):
    lib = pf.Library(tmp_path)
    les = pf.PerceptionLesson(id=lib.new_lesson_id("Drop shelf-edge blobs"), title="Drop shelf-edge blobs",
                              trigger="a phantom at the shelf edge", strategy="reject patches touching the shelf",
                              source={"parent": "0.0.0", "version": "0.0.1", "gate": {"cand_only": 5, "parent_only": 0}})
    lib.save_lesson(les)
    text = pf.render_lessons(lib.lessons())
    assert "P001-drop-shelf-edge-blobs" in text and pf.SCOPE in text


def test_real_check_finds_the_four_probed_dominoes():
    if not ds.REAL_FRAME.exists():
        pytest.skip("real frame not in the checkout")
    r = ds.real_check(None)
    assert r["found"] == 4 and r["flat"] == 4
