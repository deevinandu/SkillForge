"""T7: the sim twin with the lab's wrong estimate of a held can (real/held_view.py)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from skillforge.contracts import TaskSpec  # noqa: E402
from skillforge.eval.harness import run_episode  # noqa: E402
from skillforge.real.held_view import DEFAULT_BIAS, HeldViewEnv  # noqa: E402
from skillforge.skills import PlaceInOrder  # noqa: E402

TASK = Path(__file__).resolve().parents[1] / "tasks" / "franka_stack_can_pyramid_lab.json"


def lab_task() -> TaskSpec:
    return TaskSpec.model_validate(json.loads(TASK.read_text()))


def test_only_a_lifted_object_is_seen_off_by_the_bias():
    from skillforge.sim.mujoco_env import MujocoEnv

    env = HeldViewEnv(lab_task())
    obs = env.reset(0)
    plain = MujocoEnv(lab_task()).reset(0)  # same seed, same episode
    for name, st in obs.objects.items():  # all on the table: seen as they are
        np.testing.assert_allclose(st.pos, plain.objects[name].pos)
    lifted = copy.copy(obs)
    lifted.objects = dict(obs.objects)
    st = copy.copy(obs.objects["cyl_1"])
    st.pos = st.pos + np.array([0.0, 0.0, 0.05])
    lifted.objects["cyl_1"] = st
    seen = env._view(lifted)
    np.testing.assert_allclose(seen.objects["cyl_1"].pos, st.pos + np.asarray(DEFAULT_BIAS))
    np.testing.assert_allclose(seen.objects["cyl_2"].pos, obs.objects["cyl_2"].pos)
    assert lifted.objects["cyl_1"] is st  # the input observation is not modified


def test_the_seed_skill_fails_with_the_lab_estimate_of_the_held_can():
    """The reproduction of T7 trial 10 in sim: PlaceInOrder 0.2.0 places every can with a perfect
    view (100/100), and does not with the held can booked as on the arm (2 cm low)."""
    task = lab_task()
    ep = run_episode(HeldViewEnv(task), PlaceInOrder(), task, seed=0)
    assert not ep.success
