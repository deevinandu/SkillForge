"""T7: the camera twin (real/camera_twin.py): the lab twin seen through the lab's camera and perception."""

from pathlib import Path

import numpy as np
import pytest

from skillforge.contracts import Action, TaskSpec

TASK = Path(__file__).resolve().parents[1] / "tasks" / "franka_stack_can_pyramid_lab.json"


def test_look_at_pose_is_a_level_opencv_camera():
    from skillforge.real.camera_twin import LAB_CAMERA_POS, LOOK_AT, look_at_pose

    T = look_at_pose(LAB_CAMERA_POS, LOOK_AT)
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
    z = np.asarray(LOOK_AT) - np.asarray(LAB_CAMERA_POS)
    assert np.allclose(R[:, 2], z / np.linalg.norm(z))  # looks at the work area
    assert abs(R[2, 0]) < 1e-9  # level: the image x axis is horizontal (no roll)
    assert np.allclose(T[:3, 3], LAB_CAMERA_POS)


@pytest.fixture(scope="module")
def env():
    from skillforge.sim import default_mujoco_gl

    default_mujoco_gl()
    pytest.importorskip("mujoco")
    from skillforge.real.camera_twin import CameraTwinEnv

    e = CameraTwinEnv(TaskSpec.model_validate_json(TASK.read_text()))
    if e.frames.capture("fixed") is None:
        pytest.skip("no GL backend for offscreen rendering")
    yield e
    e.close()


def test_the_skill_sees_the_cans_through_the_lab_camera(env):
    from skillforge.real.camera_twin import CAMERA, D415_FY, LAB_CAMERA_POS

    obs = env.reset(0)
    f = env.frames.capture(CAMERA)
    assert f.K[1, 1] == pytest.approx(D415_FY, rel=1e-3) and f.depth.shape == (480, 640)
    if env.pose_source != "calibration":
        assert np.allclose(f.T_world_cam[:3, 3], LAB_CAMERA_POS)
    m, d = env._mujoco().model, env._mujoco().data
    for n, s in obs.objects.items():  # from the estimator, not the sim: close to the truth, not equal
        true = d.xpos[m.body(n).id]
        assert np.linalg.norm(s.pos[:2] - true[:2]) < 0.01 and not np.array_equal(s.pos, true)
    assert env.table.pos and env.table.n_measures <= 1  # measured at the start (synchronously), view clear


def test_same_seed_same_episode_and_success_from_true_state(env):
    def run(seed, n=60):
        obs = env.reset(seed)
        out = []
        for _ in range(n):
            obs, info = env.step(Action(ee_pos=obs.ee_pos + [0.0, 0.0, 0.004], ee_quat=obs.ee_quat))
            out.append(np.concatenate([s.pos for s in obs.objects.values()]))
        return np.array(out), info

    a, ia = run(3)
    b, ib = run(3)
    assert np.array_equal(a, b)  # perception on sim time: deterministic
    assert ia.success is False and env.table.n_measures >= 1  # the hand rose above clear_z: a re-measurement ran


def test_knocked_cans_are_seen_lying_with_their_axis_and_walls_are_not_cans():
    """The lab perception estimates orientation now: a knocked can is seen lying (axis within 20 deg,
    centre within 1.5 cm), no standing can is called lying, and the bordered table's walls and
    ramps are not taken for cans."""
    from skillforge.sim import default_mujoco_gl

    default_mujoco_gl()
    pytest.importorskip("mujoco")
    from skillforge.real.background import _lying
    from skillforge.real.camera_twin import CameraTwinEnv

    t = TaskSpec.model_validate_json((TASK.parent / "franka_stack_cylinder_pyramid_knocked.json").read_text())
    sc = t.scene
    t = t.model_copy(update={"scene": sc.model_copy(update={"randomization": sc.randomization.model_copy(update={"knockdown": None})})})
    env = CameraTwinEnv(t)
    try:
        if env.frames.capture("fixed") is None:
            pytest.skip("no GL backend for offscreen rendering")
        mj = env._mujoco()
        m, d = mj.model, mj.data
        for seed in (2, 4):
            obs = env.reset(seed)
            assert not any(_lying(s.quat) for s in obs.objects.values())
            dets = env.table.inner.detect([env.frames.capture("fixed")])
            assert len(dets) == 6 and all(abs(x.z - 0.0419) < 0.01 for x in dets)  # six cans, no walls
            mj._knock_rng = np.random.default_rng([seed, 2])
            knocked = [e.split(":")[1] for e in mj._knock_over(2, 0.08)]
            for _ in range(100):  # hand aside and high: the view is clear, two measurements confirm a move
                obs, info = env.step(Action(ee_pos=np.array([0.30, 0.30, 0.45]), ee_quat=obs.ee_quat))
            for n in obs.objects:
                assert _lying(obs.objects[n].quat) == (n in knocked), n
            for n in knocked:
                s, b = obs.objects[n], m.body(n).id
                assert np.linalg.norm(s.pos[:2] - d.xpos[b][:2]) < 0.015
                w, x, y, z = s.quat
                ea = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
                w, x, y, z = d.xquat[b]
                ta = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
                cos = abs(ea @ ta) / (np.linalg.norm(ea) * np.linalg.norm(ta))
                assert cos > np.cos(np.radians(20))
    finally:
        env.close()


def test_the_new_arm_camera_twin_renders_at_the_trial_resolution_with_its_principal_point():
    from skillforge.sim import default_mujoco_gl

    default_mujoco_gl()
    pytest.importorskip("mujoco")
    from skillforge.real.camera_twin import BASHFUL_PRINCIPAL, CAMERA, make_env_bashful

    task = Path(__file__).resolve().parents[1] / "tasks" / "franka_rebuild_fallen_dominoes_lab.json"
    e = make_env_bashful(TaskSpec.model_validate_json(task.read_text()))
    try:
        e.reset(0)
        f = e.frames.capture(CAMERA)
        if f is None:
            pytest.skip("no GL backend for offscreen rendering")
        assert f.depth.shape == (720, 1280) and e.pose_source == "calibration"
        assert np.allclose(f.K[:2, 2], BASHFUL_PRINCIPAL)
        assert f.T_world_cam[2, 3] == pytest.approx(0.5163, abs=1e-3)  # the table-height-corrected calibration
    finally:
        e.close()
