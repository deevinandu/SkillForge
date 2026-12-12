"""T7: lab perception for dominoes (real/dominoes.py), RealEnv's set-up/topple success, ToppleChain 0.4.1 (lab)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from skillforge.contracts import Observation, TaskSpec
from skillforge.real.dominoes import (
    BoxDetection,
    DominoEstimator,
    DominoTablePerception,
    _qmul,
    box_quat,
    face_normal,
    identical_boxes,
    tilt_of,
)

REPO = Path(__file__).resolve().parents[1]
TASK = REPO / "tasks" / "franka_setup_domino_chain_lab.json"
LAB_SKILL = REPO / "results" / "2026-11-29-domino-lab" / "topple_chain.py"
SIDE = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # about the box's own z: width axis up


def _task() -> TaskSpec:
    return TaskSpec.model_validate_json(TASK.read_text())


def _rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _box_points(centre, quat, half, step=0.0015) -> np.ndarray:
    """Points on every face of a box (what a camera above would see, and more), table at z 0."""
    R, c, h = _rot(np.asarray(quat, float)), np.asarray(centre, float), np.asarray(half, float)
    pts = []
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        ua = np.arange(-h[a], h[a] + 1e-9, step)
        ub = np.arange(-h[b], h[b] + 1e-9, step)
        A, B = np.meshgrid(ua, ub)
        for s in (-1.0, 1.0):
            loc = np.zeros((A.size, 3))
            loc[:, a], loc[:, b], loc[:, ax] = A.ravel(), B.ravel(), s * h[ax]
            pts.append(loc @ R.T + c)
    P = np.concatenate(pts)
    return P[P[:, 2] > 0.0005]


def _table(x0=0.30, x1=0.70, y0=-0.15, y1=0.20, step=0.004) -> np.ndarray:
    X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]


def _estimator(cloud: np.ndarray) -> DominoEstimator:
    est = DominoEstimator()
    est.reset(_task())
    est._cloud = lambda frames: cloud  # synthetic points instead of a camera frame
    return est


def _standing(x, y, yaw=0.0, half=(0.0081, 0.0128, 0.025435)):
    return np.array([x, y, half[2]]), box_quat(yaw, 0.0)


# -- geometry -----------------------------------------------------------------------------------


def test_box_quat_leans_its_top_the_way_it_falls():
    q = box_quat(0.3, 1.0)
    assert np.isclose(tilt_of(q), 1.0)
    z = _rot(q)[:, 2]
    assert np.isclose(np.arctan2(z[1], z[0]), 0.3)  # +z end towards yaw
    assert np.allclose(face_normal(box_quat(0.3, 0.0)), [np.cos(0.3), np.sin(0.3)])


def test_tilt_from_height_inverts_the_lean_height():
    est = DominoEstimator()
    est.reset(_task())
    for t in (0.5, 0.8, 1.1, 1.4, np.pi / 2):
        assert est.tilt_from_height(est.height_at(t)) == pytest.approx(t, abs=1e-3)


def test_identical_boxes_tells_dominoes_from_cans():
    assert identical_boxes(_task())
    cans = TaskSpec.model_validate_json((REPO / "tasks" / "franka_stack_can_pyramid_lab.json").read_text())
    assert not identical_boxes(cans)


# -- detection ----------------------------------------------------------------------------------


def test_standing_dominoes_are_found_upright_where_they_stand():
    half = _task().scene.objects[0].size
    poses = {"domino_1": _standing(0.44, 0.0, 0.05), "domino_2": _standing(0.474, 0.0, -0.04)}
    cloud = np.concatenate([_table()] + [_box_points(p, q, half) for p, q in poses.values()])
    est = _estimator(cloud)
    est.refs = {n: (p, q) for n, (p, q) in poses.items()}
    dets = {d.name: d for d in est.detect([None])}
    assert set(dets) == set(poses)
    for n, (p, q) in poses.items():
        d = dets[n]
        assert d.tilt == 0.0 and np.linalg.norm(d.xy - p[:2]) < 0.002
        yaw_err = np.arccos(min(1.0, abs(float(face_normal(d.quat) @ face_normal(q)))))
        assert yaw_err < 0.05


def test_a_lying_domino_is_flat_or_on_its_side_with_its_long_axis():
    half = _task().scene.objects[0].size
    T, W = 2 * half[0], 2 * half[1]
    for kind, yaw in (("flat", 0.7), ("side", -1.0)):
        q = box_quat(yaw, np.pi / 2) if kind == "flat" else _qmul(box_quat(yaw, np.pi / 2), SIDE)
        c = np.array([0.50, 0.12, T / 2 if kind == "flat" else W / 2])
        est = _estimator(np.concatenate([_table(), _box_points(c, q, half)]))
        est.refs = {}
        (d,) = est.detect([None])
        assert d.tilt == pytest.approx(np.pi / 2) and d.z == pytest.approx(c[2])
        R = _rot(d.quat)
        axis = np.arctan2(R[1, 2], R[0, 2])
        assert abs(np.sin(axis - yaw)) < 0.05  # long axis along the table, either end
        assert (abs(R[2, 1]) > 0.7) == (kind == "side")  # which face is up
        assert np.linalg.norm(d.xy - c[:2]) < 0.004


def test_a_fallen_chain_is_split_among_its_dominoes_and_leans_the_right_way():
    """Four dominoes leaning on each other in +x make one patch; each gets its own detection."""
    task = _task()
    half = task.scene.objects[0].size
    H, T = 2 * half[2], 2 * half[0]
    bases = [np.array([0.44 + 0.034 * i, 0.0]) for i in range(4)]
    tilts = [1.0, 1.0, 0.95, np.pi / 2]
    pts = [_table()]
    for b, t in zip(bases, tilts, strict=True):
        c = b + np.array([(H / 2) * np.sin(t) + (T / 2) * (1 - np.cos(t)), 0.0])
        pts.append(_box_points([c[0], c[1], (H / 2) * np.cos(t) + (T / 2) * np.sin(t)], box_quat(0.0, t), half))
    est = _estimator(np.concatenate(pts))
    est.refs = {f"domino_{i + 1}": (np.r_[b, H / 2], box_quat(0.0, 0.0)) for i, b in enumerate(bases)}
    dets = {d.name: d for d in est.detect([None])}
    assert set(dets) == {f"domino_{i}" for i in range(1, 5)}
    for d in dets.values():
        assert d.tilt > 0.6  # down
        z = _rot(d.quat)[:, 2]
        assert z[0] > 0.5  # fell along +x (the task's direction)


def test_the_arm_above_the_lane_does_not_hide_the_dominoes_under_it():
    half = _task().scene.objects[0].size
    p, q = _standing(0.44, 0.0)
    hand = np.c_[np.random.default_rng(0).uniform(0.40, 0.48, (400, 2)) * [1, 0] + [0, 0], np.full(400, 0.14)]
    hand[:, 1] = np.random.default_rng(1).uniform(-0.02, 0.02, 400)
    est = _estimator(np.concatenate([_table(), _box_points(p, q, half), hand]))
    est.refs = {"domino_1": (p, q)}
    (d,) = est.detect([None])
    assert d.name == "domino_1" and d.tilt == 0.0


def test_a_wall_base_is_not_a_domino():
    wall = np.c_[np.full(2000, 0.60), np.random.default_rng(0).uniform(-0.1, 0.1, 2000),
                 np.random.default_rng(1).uniform(0.0, 0.30, 2000)]
    est = _estimator(np.concatenate([_table(), wall]))
    est.refs = {}
    assert est.detect([None]) == []


# -- TablePerception for dominoes ---------------------------------------------------------------


class _Frames:
    def capture(self, camera):
        return object()


def _obs(ee=(0.39, 0.0, 0.25), width=0.08, quat=(0.0, 1.0, 0.0, 0.0)) -> Observation:
    return Observation(t=0.0, qpos=np.zeros(7), qvel=np.zeros(7), ee_pos=np.asarray(ee, float),
                       ee_quat=np.asarray(quat, float), gripper_width=width)


def _perception(dets_seq):
    """DominoTablePerception whose estimator returns the next list of detections each time."""
    task = _task()
    inner = DominoEstimator()
    seq = list(dets_seq)
    inner.detect = lambda frames: seq.pop(0) if seq else []
    tp = DominoTablePerception(inner, _Frames(), "fixed", sync=True, clock=iter(range(0, 10_000, 2)).__next__)
    tp.reset(task)
    tp.inner.detect = inner.detect
    return tp


def _det(name, x, y, tilt=0.0, yaw=0.0):
    z = 0.025435 if tilt == 0.0 else 0.01
    return BoxDetection(np.array([x, y]), z, box_quat(yaw, tilt), tilt, 300, 1.0, name)


def _start_estimates(tp):
    task = _task()
    first = [_det(o.name, o.pose.pos[0], o.pose.pos[1]) for o in task.scene.objects]
    tp.inner.estimate = lambda frames, obs=None: {d.name: DominoEstimator._est(d) for d in first}
    return tp.estimate(None, _obs())


def test_pushing_with_nearly_closed_fingers_is_not_holding_a_domino():
    tp = _perception([])
    assert not tp._holding(_obs(width=0.008))  # the push: fingers at 8 mm, on nothing
    held = [tp._holding(_obs(width=0.0207)) for _ in range(tp.settle)]  # closed on a 25.6 mm domino
    assert held[-1] and not held[0]  # (pads compress), once the fingers have stopped there
    assert not tp._holding(_obs(width=0.08))


def test_closing_on_nothing_passes_the_width_band_without_holding():
    tp = _perception([])
    widths = np.linspace(0.08, 0.0, 30)  # the slow gripper closes on air, through 20-30 mm
    assert not any(tp._holding(_obs(width=float(w))) for w in widths)


def test_a_nudged_domino_moves_its_record_after_two_measurements():
    tp = _perception([])
    _start_estimates(tp)
    x0 = tp.pos["domino_2"].copy()
    nudged = [_det("domino_2", x0[0] + 0.007, x0[1])]
    seq = [nudged, nudged]
    tp.inner.detect = lambda frames: seq.pop(0) if seq else []
    tp.estimate(None, _obs())
    assert np.allclose(tp.pos["domino_2"], x0)  # once: not yet
    tp.estimate(None, _obs())
    assert tp.pos["domino_2"][0] == pytest.approx(x0[0] + 0.007)
    assert "perception:moved:domino_2" in tp.events


def test_a_fallen_domino_record_settles_instead_of_flapping():
    tp = _perception([])
    _start_estimates(tp)
    x0 = tp.pos["domino_1"][:2].copy()
    fall = [[_det("domino_1", x0[0] + 0.022, x0[1], 1.2)], [_det("domino_1", x0[0] + 0.022, x0[1], 1.2)]]
    noisy = [[_det("domino_1", x0[0] + 0.022 + dx, x0[1], t)] for dx, t in ((0.008, 1.5), (-0.006, 1.2), (0.009, 1.5))]
    seq = fall + noisy
    tp.inner.detect = lambda frames: seq.pop(0) if seq else []
    tp.estimate(None, _obs())
    tp.estimate(None, _obs())
    assert tilt_of(tp.quat["domino_1"]) > 1.0
    tp.events.clear()
    settled = tp.pos["domino_1"].copy()
    for _ in range(3):
        tp.estimate(None, _obs())
    assert not tp.events  # no more 'moved'/'tipped' for camera noise on a fallen domino
    assert np.allclose(tp.pos["domino_1"], settled)


def test_a_held_domino_turns_with_the_hand():
    tp = _perception([])
    _start_estimates(tp)
    p = tp.pos["domino_1"].copy()
    down = np.array([0.0, 1.0, 0.0, 0.0])  # hand pointing down
    grasp = _obs(ee=p, width=0.0207, quat=down)
    tp.estimate(None, _obs(ee=p, width=0.08, quat=down))  # open over it
    for _ in range(tp.settle):  # the fingers stop on the domino
        tp.estimate(None, grasp)
    assert tp.held == "domino_1"
    turn = _qmul(np.array([np.cos(0.3), 0.0, 0.0, np.sin(0.3)]), down)  # hand turned 0.6 rad about world z
    out = tp.estimate(None, _obs(ee=p + [0, 0, 0.05], width=0.0207, quat=turn))
    n = face_normal(out["domino_1"].quat)
    assert np.isclose(np.arctan2(n[1], n[0]), 0.6, atol=1e-6)


# -- RealEnv: "set up, then toppled" on the dry-run twin, and ToppleChain 0.4.1 ------------------


def _lab_skill():
    spec = importlib.util.spec_from_file_location("topple_chain_lab", LAB_SKILL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ToppleChain


def test_topple_chain_lab_uses_the_task_spots():
    sk = _lab_skill()()
    sk.reset(_task())
    assert sk.version == "0.4.1"
    assert sk.along_tol == pytest.approx(0.0035) and sk.lat_tol == pytest.approx(0.0035)


def test_realenv_judges_set_up_then_toppled_on_the_dry_run_twin():
    pytest.importorskip("mujoco")
    from skillforge.real.fakes import make_twin_env

    task = _task()
    env = make_twin_env(task)
    try:
        sk = _lab_skill()()
        sk.reset(task)
        obs = env.reset(0)
        events, success = [], False
        for _ in range(task.max_steps):
            obs, info = env.step(sk.act(obs))
            events += info.events
            if info.success or info.terminated:
                success = info.success
                break
        assert "set_up" in events  # the row stood on its spots before it fell
        assert success and env.robot.true_success  # the estimator's call agrees with the truth
    finally:
        env.close()


def test_realenv_does_not_count_a_row_knocked_over_before_it_was_set_up():
    pytest.importorskip("mujoco")
    from skillforge.contracts import Action
    from skillforge.real.fakes import make_twin_env

    task = _task()
    env = make_twin_env(task)
    try:
        obs = env.reset(0)
        # nothing is on its spot (they stand at their starts): knock them all over in place, +x
        m, d = env.robot.env.model, env.robot.env.data
        import mujoco

        for o in task.scene.objects:
            j = m.body(o.name).jntadr[0]
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 3] = [o.pose.pos[0] + 0.03, o.pose.pos[1], 0.0081]
            d.qpos[a + 3:a + 7] = box_quat(0.0, np.pi / 2)
        mujoco.mj_forward(m, d)
        obs, info = env.step(Action(mode="ee", ee_pos=obs.ee_pos, ee_quat=obs.ee_quat, gripper=0.0))
        assert all(tilt_of(s.quat) > 1.0 for s in obs.objects.values())
        assert not info.success  # toppled, but never set up on the spots
    finally:
        env.close()


# -- the lab camera's view (rendered) -----------------------------------------------------------


@pytest.fixture(scope="module")
def cam():
    from skillforge.sim import default_mujoco_gl

    default_mujoco_gl()
    pytest.importorskip("mujoco")
    from skillforge.real.camera_twin import CameraTwinEnv

    e = CameraTwinEnv(_task())
    if e.frames.capture("fixed") is None:
        pytest.skip("no GL backend for offscreen rendering")
    yield e
    e.close()


def test_the_lab_camera_finds_the_standing_dominoes(cam):
    obs = cam.reset(0)
    m = cam._mujoco()
    for n, s in obs.objects.items():
        b = m.model.body(n).id
        assert np.linalg.norm(s.pos[:2] - m.data.xpos[b][:2]) < 0.003
        assert tilt_of(s.quat) < 0.05
        yaw_err = np.arccos(min(1.0, abs(float(face_normal(s.quat) @ face_normal(m.data.xquat[b])))))
        assert yaw_err < 0.08


def test_topple_chain_lab_builds_and_topples_the_row_through_the_lab_camera(cam):
    task = _task()
    sk = _lab_skill()()
    sk.reset(task)
    obs = cam.reset(0)
    for _ in range(task.max_steps):
        obs, info = cam.step(sk.act(obs))
        if info.success or info.terminated:
            break
    assert info.success  # TRUE sim state: set up on the spots, then toppled in +x


# -- scattered (lying) starts on the hardware runner -------------------------------------------


def _free_task():
    return TaskSpec.model_validate(json.loads(Path("tasks/franka_rebuild_fallen_dominoes_free.json").read_text()))


def test_draw_placement_starts_scattered_dominoes_where_the_sim_does():
    from skillforge.real.core import draw_placement
    from skillforge.sim.scatter import draw_scatter

    task = _free_task()
    for seed in range(5):
        _, targets = draw_placement(task, seed)
        poses, _ = draw_scatter(task, seed)
        for n, (pos, quat) in poses.items():
            assert np.allclose(targets[n].pos, pos) and np.allclose(targets[n].quat, quat)


def test_placement_prompt_describes_lying_dominoes_and_checks_their_direction():
    from skillforge.real.core import Placement
    from skillforge.real.runner import describe_placement, lying_mismatch
    from skillforge.sim.scatter import rest_quat

    o = _free_task().scene.object("domino_1")
    flat = Placement((0.4, 0.1, 0.008), tuple(rest_quat(o, "flat", 0.0)), 0.0)
    side = Placement((0.4, 0.1, 0.013), tuple(rest_quat(o, "side", 0.0)), 0.0)
    assert "LYING FLAT" in describe_placement(flat) and "NARROW SIDE" in describe_placement(side)
    assert "turned" in describe_placement(Placement((0.4, 0.1, 0.025), (1.0, 0.0, 0.0, 0.0), 0.1))
    assert lying_mismatch(flat, flat.quat) is None
    assert lying_mismatch(flat, (1.0, 0.0, 0.0, 0.0)).startswith("the camera sees it standing")
    turned = Placement(flat.pos, tuple(rest_quat(o, "flat", 0.6)), 0.6)
    assert "turn it" in lying_mismatch(turned, flat.quat)
    assert lying_mismatch(turned, rest_quat(o, "flat", 0.6 + np.pi)) is None  # ends look alike
    # the face down must match too: real trial 3 started all flat where the seed wanted the narrow side
    assert lying_mismatch(side, side.quat) is None
    assert "stand it on its long narrow side" in lying_mismatch(side, flat.quat)
    assert "lay it FLAT" in lying_mismatch(flat, side.quat)


def test_start_at_names_dominoes_from_the_trial_start_poses():
    task = _free_task()
    est = DominoEstimator()
    est.start_at({"domino_1": (np.array([0.41, -0.10, 0.008]), np.array([0.7071, 0.0, 0.7071, 0.0]))})
    est.reset(task)
    p, _q, base = est.refs["domino_1"]
    assert np.allclose(p[:2], [0.41, -0.10]) and base is False  # lying: not where it stands
    assert est.refs["domino_2"][2] is True  # untouched names keep the task's standing pose


def test_a_domino_held_by_its_length_or_its_width_is_a_hold():
    """Lab arm (pads 17 mm apart at a 0 reading): a narrow-side domino is pinched end to end. Real trial
    12 (2026-12-11) carried one that way while the record stayed at its start."""
    from types import SimpleNamespace as NS

    from skillforge.real.dominoes import DominoTablePerception

    def held_after(reading, steps=12):
        t = DominoTablePerception(NS(radius=0.0128, half_height=0.0254), None, "fixed", pad_gap=0.017)
        t._reset_state()
        return [t._holding(NS(gripper_width=reading)) for _ in range(steps)][-1], t

    assert held_after(0.0508 - 0.017)[0]  # end to end: the pads at ~50.8 mm, the reading ~33.8 mm
    assert held_after(0.0256 - 0.017)[0]  # across the width: the pads at 25.6 mm, the reading ~8.6 mm
    assert not held_after(0.0)[0]  # fully closed: the pads at 17 mm, nothing between them
    ok, t = held_after(0.0508 - 0.017)
    t.held = "domino_4"
    assert t._holding(NS(gripper_width=0.0338))  # still held while the pads stay at the length
    assert not t._holding(NS(gripper_width=0.0)) and t._opening(NS(gripper_width=0.0)) <= t.empty  # slipped out


def test_a_released_domino_is_measured_in_clear_view():
    """Real trial 19 (2026-12-11): domino_4 relayed flat at a staging spot kept its booked centre 22 mm up
    (flat it is 8 mm); the skill closed on air above it twice."""
    from types import SimpleNamespace as NS

    from skillforge.real.dominoes import DominoTablePerception

    flat = np.array([0.7071, 0.0, 0.7071, 0.0])  # lying on its broad face
    t = DominoTablePerception(NS(radius=0.0128, half_height=0.0254), None, "fixed", pad_gap=0.017)
    t._reset_state()
    booked, seen = np.array([0.387, 0.001, 0.022]), np.array([0.386, 0.002, 0.0081])
    t.pos, t.quat, t.booked = {"domino_4": booked.copy()}, {"domino_4": flat.copy()}, {"domino_4"}
    t._apply([NS(name="domino_4", xy=seen[:2], z=seen[2], quat=flat, tilt=1.57)], ee=None)
    assert np.allclose(t.pos["domino_4"], seen) and not t.booked and "perception:settled:domino_4" in t.events
    t._apply([NS(name="domino_4", xy=seen[:2] + 0.002, z=0.0083, quat=flat, tilt=1.57)], ee=None)
    assert np.allclose(t.pos["domino_4"], seen)  # once measured, ordinary change detection again

