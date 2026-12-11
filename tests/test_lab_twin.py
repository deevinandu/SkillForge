"""T7: the sim twin with the lab cell's gripper timing and held-can bookkeeping (real/lab_twin.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from skillforge.contracts import Action, TaskSpec  # noqa: E402
from skillforge.real.lab_twin import GRIP_DELAY, LabTwinEnv  # noqa: E402
from skillforge.skills import PlaceInOrder  # noqa: E402

TASK = Path(__file__).resolve().parents[1] / "tasks" / "franka_stack_can_pyramid_lab.json"


def lab_task() -> TaskSpec:
    return TaskSpec.model_validate(json.loads(TASK.read_text()))


def test_gripper_commands_act_late_and_contact_force_is_hidden():
    env = LabTwinEnv(lab_task())
    obs = env.reset(0)
    assert obs.contact_force is None
    hold = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=1.0)
    widths = [env.step(hold)[0].gripper_width for _ in range(GRIP_DELAY + 15)]
    assert abs(widths[GRIP_DELAY - 2] - widths[0]) < 1e-4  # not yet acting on the close command
    assert widths[-1] < widths[0] - 0.02  # then closing


def run(seed: int):
    task = lab_task()
    env, sk = LabTwinEnv(task), PlaceInOrder()
    obs = env.reset(seed)
    sk.reset(task)
    for _ in range(task.max_steps):
        obs, info = env.step(sk.act(obs))
        if info.success or info.terminated:
            break
    return env, sk, info


def test_the_seed_skill_pushes_can_1_into_the_table_as_on_the_arm():
    """Lab trial 11 (2026-11-28 17:44): the fingers clamped can 1 a few mm into the lift, the booked
    can was that much too high, and lowering it the hand pushed it into the table until the 20 N
    stop, in `insert`. The twin reproduces it (8 of seeds 0-11: 2-4, 6-10)."""
    env, sk, info = run(2)
    assert "safety:force" in info.events and info.terminated and not info.success
    cur = sk.skills[sk.i]
    assert cur.ctx.obj == "cyl_1" and cur.ctx.log[-1].endswith(":done:note_carry")  # i.e. in insert


def test_the_held_can_is_booked_from_the_grasp_and_hangs_lower_in_the_fingers():
    """The twin's calibration: with GRIP_DELAY the can sits a few mm lower in the fingers than at
    the grasp (trial 11: 3.7 mm), and the booking (hand + offset at the grasp) does not see it."""
    task = lab_task()
    env, sk = LabTwinEnv(task), PlaceInOrder()
    obs = env.reset(0)
    sk.reset(task)
    body = env.env.model.body("cyl_1").id
    rows = []
    for _ in range(400):
        obs, info = env.step(sk.act(obs))
        rows.append((obs.ee_pos.copy(), env.env.data.xpos[body].copy(), obs.objects["cyl_1"].pos.copy()))
        if info.terminated:
            break
    ee, true, booked = (np.array(c) for c in zip(*rows, strict=True))
    lifted = np.where(true[:, 2] > 0.06)[0]
    k0 = lifted[0]
    g = max(0, k0 - 60) + int(np.argmin(ee[max(0, k0 - 60):k0, 2]))  # the grasp
    carry = [k for k in lifted if ee[k, 2] > 0.15][:50]
    lower = (true[g, 2] - ee[g, 2]) - np.mean(true[carry, 2] - ee[carry, 2])
    assert 0.002 < lower < 0.008
    b = booked[carry, 2] - ee[carry, 2]
    np.testing.assert_allclose(b, b[0], atol=1e-9)  # booked: fixed to the hand from the grasp on
    assert np.mean(b - (true[carry, 2] - ee[carry, 2])) > 0.002  # ... and higher than the can really is


LAB_CELL = Path(__file__).resolve().parents[1] / "tasks" / "franka_rebuild_fallen_dominoes_lab.json"


def test_the_new_arm_gripper_closes_at_its_measured_speed():
    """BASHFUL_GRIP: fitted to the new arm's 2026-11-30 log (80 -> 23 mm in ~1.6 s after ~0.3 s)."""
    from skillforge.real.lab_twin import make_env_bashful

    env = make_env_bashful(TaskSpec.model_validate(json.loads(LAB_CELL.read_text())))
    obs = env.reset(0)
    hold = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=1.0)
    w = [env.step(hold)[0].gripper_width for _ in range(40)]
    env.close()
    assert w[5] > 0.074  # 0.3 s: barely started
    assert 0.050 < w[17] < 0.070  # 0.9 s: about 57 mm on the arm
    assert 0.015 < w[33] < 0.040  # 1.7 s: about 23 mm on the arm (a sample up to 7 steps old)
    changes = sum(abs(a - b) > 1e-6 for a, b in zip(w, w[1:]))  # noqa: B905
    assert changes <= len(w) // 7 + 1  # the reported width is a sample refreshed every 7 steps


def test_the_lab_cell_task_has_the_measured_shelves():
    t = TaskSpec.model_validate(json.loads(LAB_CELL.read_text()))
    tops = {f.name: f.center[2] + f.half_extents[2] for f in t.scene.fixtures}
    assert tops["shelf_1"] == pytest.approx(0.145) and tops["shelf_3"] == pytest.approx(0.542)
    assert tops["shelf_left"] == pytest.approx(0.125)
    assert all(o.size[0] == pytest.approx(0.0081) for o in t.scene.objects if not o.fixed)


def test_the_camera_height_error_comes_from_the_seed_and_tilts_with_x():
    from skillforge.real.lab_twin import CAL_X0

    task = lab_task()
    cal = ((0.005, 0.005), (0.02, 0.02))  # a fixed error: 5 mm at CAL_X0, 2 cm per metre of x
    true_env, env = LabTwinEnv(task), LabTwinEnv(task, cal_z=cal)
    t, o = true_env.reset(3), env.reset(3)
    for n in t.objects:
        x = t.objects[n].pos[0]
        assert o.objects[n].pos[2] - t.objects[n].pos[2] == pytest.approx(0.005 + 0.02 * (x - CAL_X0), abs=1e-9)
        assert np.allclose(o.objects[n].pos[:2], t.objects[n].pos[:2])
    wide = ((-0.003, 0.012), (-0.01, 0.03))
    draws = []
    for seed in (1, 1, 2):
        e = LabTwinEnv(task, cal_z=wide)
        e.reset(seed)
        draws.append(e._cal)
    assert draws[0] == draws[1] and draws[0] != draws[2]  # same seed, same error
    assert -0.003 <= draws[0][0] <= 0.012 and -0.01 <= draws[0][1] <= 0.03


def test_the_new_arm_twin_has_the_measured_17_mm_finger_gap():
    from skillforge.real.lab_twin import BASHFUL_PAD_GAP, make_env_bashful

    assert BASHFUL_PAD_GAP == pytest.approx(0.017)
    env = make_env_bashful(lab_task())
    assert env.env.closed_pad_gap == pytest.approx(BASHFUL_PAD_GAP)
    obs = env.reset(0)
    hold = Action(mode="ee", ee_pos=obs.ee_pos.copy(), ee_quat=obs.ee_quat.copy(), gripper=1.0)
    for _ in range(120):
        obs, _ = env.step(hold)
    m, d = env.env.model, env.env.data
    pads = [g for g in range(m.ngeom) if m.geom_bodyid[g] in (m.body("left_finger").id, m.body("right_finger").id)
            and m.geom_type[g] == 6 and m.geom_contype[g]]  # the two pad boxes
    gap = abs(float(np.dot(d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]], d.xmat[m.body("hand").id].reshape(3, 3)[:, 1])))
    gap -= 2 * float(m.geom_size[pads[0]][1])  # centre distance minus the two half thicknesses
    assert obs.gripper_width < 0.003 and gap == pytest.approx(BASHFUL_PAD_GAP, abs=0.002)  # reads ~0, pads ~17 mm apart


def test_perception_books_holds_on_the_pads_opening():
    from types import SimpleNamespace as NS

    from skillforge.real.background import TablePerception

    t = TablePerception(NS(radius=0.0254), None, "fixed", pad_gap=0.017)
    assert t._opening(NS(gripper_width=0.034)) == pytest.approx(0.051)  # a 50.8 mm can reads ~34 mm
    assert t._holding(NS(gripper_width=0.034)) and not t._holding(NS(gripper_width=0.0))  # 0 = closed on nothing


def test_a_released_can_is_measured_once_in_clear_view():
    from types import SimpleNamespace as NS

    from skillforge.real.background import TablePerception

    up = np.array([1.0, 0.0, 0.0, 0.0])
    t = TablePerception(NS(radius=0.0254, half_height=0.0419), None, "fixed")
    booked, seen = np.array([0.50, 0.08, 0.0480]), np.array([0.50, 0.08, 0.0421])  # let go 6 mm up; it settled
    other, other_seen = np.array([0.44, 0.08, 0.0419]), np.array([0.441, 0.081, 0.0425])
    t.pos, t.quat, t.booked = {"cyl_2": booked.copy(), "cyl_1": other.copy()}, {"cyl_2": up, "cyl_1": up}, {"cyl_2"}
    t._cam_pos = np.array([0.55, 0.40, 0.52])  # the lab camera
    dets = [np.r_[seen, up], np.r_[other_seen, up]]
    down = [0.0, 1.0, 0.0, 0.0]  # the hand pointing down
    t._apply(dets, ee=np.r_[0.50, 0.08, 0.15, down])  # the hand right above it, in the line of sight
    assert np.allclose(t.pos["cyl_2"], booked) and "cyl_2" in t.booked
    t._apply(dets, ee=np.r_[0.30, -0.30, 0.40, down])  # the arm away to the side: measure it
    assert np.allclose(t.pos["cyl_2"], seen) and not t.booked and "perception:settled:cyl_2" in t.events
    assert np.allclose(t.pos["cyl_1"], other)  # never released: bookkeeping stands within `moved`


def test_segment_hits_box():
    from skillforge.real.background import _segment_hits_box

    half = [0.1, 0.1, 0.1]
    assert _segment_hits_box([-1, 0, 0], [1, 0, 0], half)  # straight through
    assert not _segment_hits_box([-1, 0.5, 0], [1, 0.5, 0], half)  # passes beside it
    assert not _segment_hits_box([-1, 0, 0], [-0.5, 0, 0], half)  # stops short of it


def test_the_new_arm_twin_stops_at_the_lab_wrist_limit():
    from skillforge.real.lab_twin import make_env_bashful
    from skillforge.real.safety import lab_limits

    env = make_env_bashful(lab_task())
    assert env.wrist.j6_max == pytest.approx(lab_limits(0.1).wrist_j6_max) == pytest.approx(2.70)
