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
