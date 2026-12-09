"""T7: score a domino estimator against the TRUE sim poses (and the real probe), for the perception library.

The skill library scores a skill by task success; this scores the camera's domino estimator
(`real/dominoes.py` `DominoEstimator`, or an edited copy) by perception error. Frames are rendered
once (`build_split`) and cached, so scoring a candidate takes seconds, not a render per run.

A **sample** is one frame of the camera twin's calibrated D415 (`PosedSimCamera` at 1280x720, its
principal point, depth noise as the twin models it) on the lab-cell task, with the arm stepped in
`lab_twin:make_env_bashful`, and the true pose of every domino:
- `start`: right after reset (the scattered lying start layouts; the hardware run starts here);
- `mid`: every `mid_every` steps while a skill (default `four_dominoes_v0.0.3`) works through the
  lab twin: dominoes being carried, stood up, the hand over them (few: 0.0.3 hits a shelf early on
  most seeds of this twin);
- `scene`: `n_scenes` new layouts per seed on a fresh reset (`_scene`): standing rows at the task's
  spacing or closer, dominoes tipped onto a neighbour, lying flat / on the side anywhere in front of
  the robot; placed, then settled by physics. The caller's records (`prev`) are the PLACED poses.

Each sample is scored on its own (so a candidate cannot overfit to a sequence): the estimator is
`start_at(start poses)` + `reset(task)`, as the hardware runner does; on a `mid`/`scene` frame it is
also given `refs` = the poses at the previous captured frame (the placed poses for a scene) and
`_last` = those positions. Every pose the caller gives (start poses and refs) is perturbed by
`REF_NOISE` (deterministic per frame): real records are a few mm off (an operator placing a domino,
bookkeeping after a release), and with exact records an estimator scores well by echoing them.
Then `estimate([frame])`.

Per domino the camera can see (>= `MIN_VISIBLE_PX` pixels in the segmentation, not lifted, not
within `HAND_CLEAR` of the hand):
- found: the estimator returned it (by name);
- pos: x/y error (m); axis: angle between the true and estimated LONG axis on the table for a
  lying/leaning domino, the face normal for a standing one, modulo 180 deg (a lying domino's +z end
  is ambiguous); class: standing (tilt < 0.25 rad) / leaning / flat (on its big face) / side (on
  its narrow side);
- good: found, pos < 5 mm, axis < 10 deg (a standing domino: < 0.07 rad, `DominoTablePerception`'s
  `yaw_tol`: a standing domino read further off than that is re-booked as turned), class right.
Phantoms: detections more than 3 cm from every visible domino (and not at the hand).

`score` (higher is better) = good rate - 0.02 x phantoms per frame. The gate compares two
estimators domino by domino (paired: which dominoes each gets right).

`real_check`: the real frame of 4 lying-flat dominoes (`real_frame_probe.npz`) against the guide-
mode probe (`probe_2026-12-07.json`; fingertips on each top centre, x within ~9 mm by hand), with the
corrected calibration. Coarse: found within 2 cm, x/y error, class flat, phantoms.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from skillforge.contracts import TaskSpec

REPO = Path(__file__).resolve().parents[3]
TASK = REPO / "tasks/franka_rebuild_fallen_dominoes_lab.json"
# The arm steps in the lab twin (this arm's gripper; the skill gets true poses, which is ~10x faster than
# stepping through the camera twin's perception and lets the skill get further); every frame is rendered
# by the camera twin's calibrated D415 (`PosedSimCamera`, 1280x720, principal point, depth noise).
FACTORY = "skillforge.real.lab_twin:make_env_bashful"
SKILL = REPO / "results/2026-12-01-domino-lessons/hardware/skills/four_dominoes_v0.0.3.py"
LAB = REPO / "results/2026-12-07-domino-lab"
REAL_FRAME, PROBE = LAB / "real_frame_probe.npz", LAB / "probe_2026-12-07.json"
T_CORRECTED = LAB / "lab_camera/T_world_cam.json"

MIN_VISIBLE_PX = 400  # segmentation pixels at 1280x720 (a lying domino fully in view: ~1500-2500)
HAND_CLEAR = 0.06  # m: a domino this close to the hand is in it or under it; the estimator leaves those
LIFTED = 0.045  # m: a domino centre this high is off the table (carried)
GOOD_POS, GOOD_AXIS = 0.005, math.radians(10)
GOOD_AXIS_STANDING = 0.07  # rad: DominoTablePerception.yaw_tol
REF_NOISE = (0.003, math.radians(3))  # m, rad (1 sigma) on every pose the caller gives the estimator
PHANTOM_REACH = 0.03
DEPTH_UNIT = 1e-4  # m: depth is cached as uint16 tenths of a millimetre


# ------------------------------------------------------------------ geometry


def rotmat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_class(q) -> str:
    """standing / leaning / flat (big face down: local x vertical) / side (narrow side down: local y vertical)."""
    R = rotmat(q)
    tilt = math.acos(float(np.clip(R[2, 2], -1, 1)))
    if tilt < 0.25:
        return "standing"
    if tilt < 1.25:
        return "leaning"
    return "flat" if abs(R[2, 0]) >= abs(R[2, 1]) else "side"


def table_axis(q) -> np.ndarray | None:
    """The direction that names the domino's yaw on the table: its long axis (local z) when it is over,
    its face normal (local x) when it stands. None if that axis is (nearly) vertical."""
    R = rotmat(q)
    v = R[:2, 0] if pose_class(q) == "standing" else R[:2, 2]
    n = float(np.linalg.norm(v))
    return None if n < 0.2 else v / n


def axis_error(q_true, q_est) -> float:
    a, b = table_axis(q_true), table_axis(q_est)
    if a is None or b is None:
        return 0.0
    return math.acos(float(np.clip(abs(float(a @ b)), 0.0, 1.0)))


# ------------------------------------------------------------------ samples


@dataclass
class Sample:
    seed: int
    step: int
    kind: str  # start | mid
    depth: np.ndarray  # uint16, DEPTH_UNIT
    K: np.ndarray
    T: np.ndarray
    truth: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> (pos, quat)
    visible: dict[str, int]  # name -> segmentation pixels
    ee: np.ndarray
    start: dict[str, tuple[np.ndarray, np.ndarray]]
    prev: dict[str, tuple[np.ndarray, np.ndarray]] | None = None  # truth at the previous captured frame

    def frame(self):
        from skillforge.perception import CameraFrame

        d = self.depth.astype(np.float32) * DEPTH_UNIT
        return CameraFrame(rgb=np.zeros((1, 1, 3), np.uint8), depth=d, K=self.K, T_world_cam=self.T)

    def scored(self) -> list[str]:
        """The dominoes this frame is scored on."""
        out = []
        for n, (p, _q) in self.truth.items():
            if self.visible.get(n, 0) < MIN_VISIBLE_PX or p[2] > LIFTED:
                continue
            if float(np.linalg.norm(p - self.ee)) < HAND_CLEAR:
                continue
            out.append(n)
        return out


def _pack(samples: list[Sample]) -> dict:
    out: dict = {"meta": []}
    for i, s in enumerate(samples):
        out[f"d{i}"] = s.depth
        out["meta"].append({
            "seed": s.seed, "step": s.step, "kind": s.kind, "K": s.K.tolist(), "T": s.T.tolist(),
            "truth": {n: [p.tolist(), q.tolist()] for n, (p, q) in s.truth.items()},
            "visible": s.visible, "ee": s.ee.tolist(),
            "start": {n: [p.tolist(), q.tolist()] for n, (p, q) in s.start.items()},
            "prev": None if s.prev is None else {n: [p.tolist(), q.tolist()] for n, (p, q) in s.prev.items()},
        })
    out["meta"] = np.array(json.dumps(out["meta"]))
    return out


def save_samples(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **_pack(samples))
    tmp.replace(path)


def load_samples(path: Path) -> list[Sample]:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    poses = lambda d: {n: (np.array(p, float), np.array(q, float)) for n, (p, q) in d.items()}  # noqa: E731
    return [Sample(m["seed"], m["step"], m["kind"], z[f"d{i}"], np.array(m["K"]), np.array(m["T"]), poses(m["truth"]),
                   {k: int(v) for k, v in m["visible"].items()}, np.array(m["ee"]), poses(m["start"]),
                   None if m["prev"] is None else poses(m["prev"]))
            for i, m in enumerate(meta)]


def load_split(data: Path, split: str) -> list[Sample]:
    out: list[Sample] = []
    for f in sorted((Path(data) / split).glob("seed_*.npz")):
        out += load_samples(f)
    return out


# ------------------------------------------------------------------ rendering


def load_task(path: Path = TASK) -> TaskSpec:
    return TaskSpec.model_validate_json(Path(path).read_text())


def _factory(ref: str):
    mod, attr = ref.split(":")
    return getattr(importlib.import_module(mod), attr)


def _skill(path: Path, cls: str = "Scratch"):
    from skillforge.contracts import SkillSource
    from skillforge.skills.loader import load_skill

    return load_skill(SkillSource(name="seed", version="0", code=Path(path).read_text(), entrypoint=cls))


def render_seed(seed: int, *, task_path: Path = TASK, factory: str = FACTORY, skill: Path | None = SKILL,
                mid_every: int = 500, mid_steps: int = 8000, n_scenes: int = 3) -> list[Sample]:
    """The start frame and (with a skill) a frame every `mid_every` steps up to `mid_steps`."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    task = load_task(task_path)
    env = _factory(factory)(task)
    cam = None
    try:
        from skillforge.sim.mujoco_env import MujocoEnv

        mj = env
        while not isinstance(mj, MujocoEnv):
            mj = mj.env  # the wrappers forward attribute lookups down to the MujocoEnv
        obs = env.reset(seed)
        if not hasattr(env, "frames"):  # the lab twin (true poses to the skill): our own calibrated camera
            from .camera_twin import (
                BASHFUL_EXTRINSICS,
                BASHFUL_FY,
                BASHFUL_PRINCIPAL,
                BASHFUL_SIZE,
                PosedSimCamera,
                lab_camera_pose,
            )

            T, _src = lab_camera_pose(REPO / BASHFUL_EXTRINSICS)
            cam = PosedSimCamera(mj, T, fy=BASHFUL_FY, size=BASHFUL_SIZE, principal=BASHFUL_PRINCIPAL)
            cam.reseed(seed)
        frames = cam if cam is not None else env.frames
        names = sorted(o.name for o in task.scene.objects if not o.fixed and o.shape == "box")

        def truth():
            return {n: (mj.data.xpos[mj._obj_body[n]].copy(), mj.data.xquat[mj._obj_body[n]].copy()) for n in names}

        start = truth()
        out: list[Sample] = []
        prev = None

        def capture(step: int, kind: str, ee) -> None:
            nonlocal prev
            f = frames.capture("fixed")
            now = truth()
            vis = {n: int(f.masks[n].sum()) if n in f.masks else 0 for n in names}
            depth = np.clip(np.round(f.depth / DEPTH_UNIT), 0, 65535).astype(np.uint16)
            out.append(Sample(seed, step, kind, depth, f.K.copy(), f.T_world_cam.copy(), now, vis,
                              np.asarray(ee, float).copy(), start, prev))
            prev = now

        capture(0, "start", obs.ee_pos)
        if skill is not None:
            sk = _skill(skill)
            sk.reset(task)
            for step in range(1, mid_steps + 1):
                obs, info = env.step(sk.act(obs))
                if step % mid_every == 0 and _worth_a_frame(prev, truth(), obs.ee_pos):
                    capture(step, "mid", obs.ee_pos)
                if info.terminated:
                    break
        for k in range(n_scenes):  # new layouts on a fresh reset (the hand at home, over or beside them)
            obs = env.reset(seed)
            placed = _scene(mj, np.random.default_rng(10_000 * seed + k), names)
            prev = placed
            capture(k + 1, "scene", obs.ee_pos)
        return out
    finally:
        if cam is not None:
            cam.close()
        env.close()


def _scene(mj, rng: np.random.Generator, names: list[str]) -> dict:
    """Put the dominoes in a new layout the skill would make or meet on the way (the start layouts are
    all lying in two areas): standing in or near the lane, some in touching rows or tipped onto a
    neighbour, some lying anywhere on the table in front of the robot. Returns the PLACED poses (the
    records a caller would hold); physics then settles them (what the camera sees)."""
    import mujoco

    from .dominoes import _qmul, box_quat

    m, d = mj.model, mj.data
    placed: dict = {}
    xy0 = np.array([rng.uniform(0.40, 0.56), rng.uniform(-0.10, 0.10)])
    row_yaw = rng.uniform(-0.4, 0.4)
    gap = rng.choice([0.034, 0.022, 0.018])  # the task's spacing, closer, almost touching
    mode = rng.choice(["row", "row", "mixed", "scatter"])
    half = mj.task.scene.object(names[0]).size
    for i, n in enumerate(names):
        a, v = mj._obj_free[n], mj._obj_dof[n]
        kind = rng.choice(["standing", "standing", "flat", "side", "tipped"]) if mode != "row" else \
            rng.choice(["standing", "standing", "standing", "tipped"])
        if mode == "scatter":
            xy = np.array([rng.uniform(0.33, 0.62), rng.uniform(-0.20, 0.20)])
            yaw = rng.uniform(-np.pi, np.pi)
        else:
            dirv = np.array([np.cos(row_yaw), np.sin(row_yaw)])
            xy = xy0 + dirv * gap * i + rng.normal(0, 0.002, 2)
            yaw = row_yaw + rng.normal(0, 0.08)
        if kind == "standing":
            q, z = box_quat(yaw, 0.0), half[2]
        elif kind == "tipped":  # leaning onto the next one along the row: physics decides where it rests
            q, z = box_quat(yaw, rng.uniform(0.25, 0.6)), half[2] + 0.002
        elif kind == "flat":
            q, z = box_quat(yaw, np.pi / 2), half[0]
        else:  # on its narrow side: as the estimator models it, a quarter turn about its own long axis
            q = _qmul(box_quat(yaw, np.pi / 2), np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]))
            z = half[1]
        d.qpos[a:a + 3] = [xy[0], xy[1], z + 0.001]
        d.qpos[a + 3:a + 7] = q / np.linalg.norm(q)
        d.qvel[v:v + 6] = 0.0
        placed[n] = (np.array([xy[0], xy[1], z]), np.asarray(q, float) / np.linalg.norm(q))
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, nstep=600)  # ~1 s: the arm holds where it is, the dominoes settle
    return placed


def _worth_a_frame(prev, now, ee, moved: float = 0.003, near: float = 0.12) -> bool:
    """A mid-task frame only when something changed since the last one (a domino moved) or the hand
    is near a domino (occlusion, fingers beside it): a still scene repeats the frame before."""
    if prev is None:
        return True
    if any(float(np.linalg.norm(now[n][0] - prev[n][0])) > moved for n in now):
        return True
    return any(float(np.linalg.norm(np.asarray(ee, float)[:2] - p[:2])) < near for p, _q in now.values())


def build_split(data: Path, split: str, seeds: Sequence[int], *, workers: int = 4, **kw) -> None:
    """Render `seeds` into `<data>/<split>/seed_<n>.npz` (skips seeds already there)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    d = Path(data) / split
    todo = [s for s in seeds if not (d / f"seed_{s}.npz").exists()]
    if not todo:
        return
    with ProcessPoolExecutor(max(1, workers), mp_context=mp.get_context("spawn")) as ex:
        futs = {s: ex.submit(_render_and_save, d, s, kw) for s in todo}
        for s, fu in futs.items():
            try:
                print(f"{split} seed {s}: {fu.result()} frames", flush=True)
            except Exception as e:  # one bad seed does not stop the split
                print(f"{split} seed {s}: FAILED {type(e).__name__}: {e}", flush=True)


def _render_and_save(d: Path, seed: int, kw: dict) -> int:
    samples = render_seed(seed, **kw)
    save_samples(d / f"seed_{seed}.npz", samples)
    return len(samples)


# ------------------------------------------------------------------ estimators


def load_estimator_class(path: str | Path | None = None) -> type:
    """`DominoEstimator` from a file (an edited copy), or the repo's own if `path` is None."""
    if path is None:
        from skillforge.real.dominoes import DominoEstimator

        return DominoEstimator
    path = Path(path).resolve()
    name = f"_sf_est_{abs(hash(str(path)))}_{int(path.stat().st_mtime_ns)}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod.DominoEstimator


# ------------------------------------------------------------------ scoring


@dataclass
class DominoResult:
    seed: int
    step: int
    kind: str
    name: str
    cls: str
    found: bool
    pos_err: float = math.nan
    axis_err: float = math.nan
    est_cls: str = ""
    good: bool = False


@dataclass
class FrameResult:
    seed: int
    step: int
    kind: str
    dominoes: list[DominoResult] = field(default_factory=list)
    phantoms: int = 0
    error: str = ""


def _jitter(poses: dict, rng: np.random.Generator) -> dict:
    from .dominoes import _qmul

    out = {}
    for n, (p, q) in sorted(poses.items()):
        dp = np.r_[rng.normal(0, REF_NOISE[0], 2), 0.0]
        a = rng.normal(0, REF_NOISE[1])
        out[n] = (p + dp, _qmul(np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)]), q))
    return out


def prepare(cls: type, task: TaskSpec, s: Sample):
    """An estimator set up for sample `s` as a caller would: start poses and records, both a few mm off."""
    rng = np.random.default_rng([s.seed, s.step, len(s.kind)])
    est = cls()
    est.start_at(_jitter(s.start, rng))
    est.reset(task)
    if s.prev is not None:
        prev = _jitter(s.prev, rng)
        est.refs = {n: (p.copy(), q.copy(), pose_class(q) == "standing") for n, (p, q) in prev.items()}
        est._last = {n: p.copy() for n, (p, _q) in prev.items()}
    return est


def score_sample(cls: type, task: TaskSpec, s: Sample) -> FrameResult:
    fr = FrameResult(s.seed, s.step, s.kind)
    est = prepare(cls, task, s)
    try:
        out = est.estimate([s.frame()])
    except Exception as e:  # a crash scores as everything missed
        fr.error = f"{type(e).__name__}: {e}"
        out = {}
    scored = s.scored()
    for n in scored:
        p, q = s.truth[n]
        r = DominoResult(s.seed, s.step, s.kind, n, pose_class(q), False)
        e = out.get(n)
        if e is not None and getattr(e, "found", False):
            r.found = True
            r.pos_err = float(np.linalg.norm(np.asarray(e.pos[:2], float) - p[:2]))
            r.axis_err = axis_error(q, e.quat)
            r.est_cls = pose_class(e.quat)
            tol = GOOD_AXIS_STANDING if r.cls == "standing" else GOOD_AXIS
            r.good = r.pos_err < GOOD_POS and r.axis_err < tol and r.est_cls == r.cls
        fr.dominoes.append(r)
    # phantoms: detections far from every domino the camera can see (any, scored or not) and from the hand
    seen = [s.truth[n][0][:2] for n in s.truth if s.visible.get(n, 0) > 0]
    for d in getattr(est, "last_detections", []) or []:
        xy = np.asarray(d.xy, float)
        if float(np.linalg.norm(xy - s.ee[:2])) < HAND_CLEAR:
            continue
        if not seen or min(float(np.linalg.norm(xy - t)) for t in seen) > PHANTOM_REACH:
            fr.phantoms += 1
    return fr


_POOL_CLS: type | None = None
_POOL_TASK: TaskSpec | None = None


def _pool_init(path, task_path):
    global _POOL_CLS, _POOL_TASK
    _POOL_CLS = load_estimator_class(path)
    _POOL_TASK = load_task(task_path)


def _pool_score(args) -> list[FrameResult]:
    f, = args
    return [score_sample(_POOL_CLS, _POOL_TASK, s) for s in load_samples(Path(f))]


def score_split(estimator: str | Path | None, data: Path, split: str, *, workers: int = 8,
                task_path: Path = TASK, seeds: Sequence[int] | None = None) -> list[FrameResult]:
    """Score an estimator file (None = the repo's) on every cached frame of a split."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    files = sorted((Path(data) / split).glob("seed_*.npz"))
    if seeds is not None:
        keep = {f"seed_{s}.npz" for s in seeds}
        files = [f for f in files if f.name in keep]
    if not files:
        raise FileNotFoundError(f"no cached frames in {Path(data) / split} (run build-data first)")
    with ProcessPoolExecutor(max(1, workers), mp_context=mp.get_context("spawn"), initializer=_pool_init,
                             initargs=(None if estimator is None else str(estimator), str(task_path))) as ex:
        res = list(ex.map(_pool_score, [(str(f),) for f in files]))
    return [fr for r in res for fr in r]


def summarize(frames: list[FrameResult]) -> dict:
    ds = [d for f in frames for d in f.dominoes]
    n = len(ds)
    found = [d for d in ds if d.found]
    pe = np.array([d.pos_err for d in found]) if found else np.array([np.nan])
    ae = np.degrees(np.array([d.axis_err for d in found])) if found else np.array([np.nan])
    by_kind = {}
    for k in ("start", "mid", "scene"):
        dk = [d for d in ds if d.kind == k]
        if dk:
            by_kind[k] = {"n": len(dk), "good": sum(d.good for d in dk) / len(dk)}
    by_cls = {}
    for c in ("standing", "leaning", "flat", "side"):
        dc = [d for d in ds if d.cls == c]
        if dc:
            by_cls[c] = {"n": len(dc), "good": round(sum(d.good for d in dc) / len(dc), 3),
                         "found": round(sum(d.found for d in dc) / len(dc), 3),
                         "cls_ok": round(sum(d.est_cls == c for d in dc) / len(dc), 3)}
    phantoms = sum(f.phantoms for f in frames)
    good = sum(d.good for d in ds) / n if n else 0.0
    per_frame = phantoms / max(1, len(frames))
    return {
        "frames": len(frames), "dominoes": n, "score": round(good - 0.02 * per_frame, 4),
        "good": round(good, 4), "found": round(len(found) / n, 4) if n else 0.0,
        "pos_mm_mean": round(float(np.nanmean(pe)) * 1000, 2), "pos_mm_p90": round(float(np.nanpercentile(pe, 90)) * 1000, 2),
        "axis_deg_mean": round(float(np.nanmean(ae)), 2), "axis_deg_p90": round(float(np.nanpercentile(ae, 90)), 2),
        "cls_ok": round(sum(d.est_cls == d.cls for d in ds) / n, 4) if n else 0.0,
        "phantoms": phantoms, "phantoms_per_frame": round(per_frame, 3),
        "crashes": sum(bool(f.error) for f in frames), "by_kind": by_kind, "by_class": by_cls,
    }


def worst(frames: list[FrameResult], k: int = 15) -> list[str]:
    """The worst dominoes, as lines an agent can act on."""
    rows = []
    for f in frames:
        if f.error:
            rows.append((1e9, f"seed {f.seed} step {f.step} ({f.kind}): estimator CRASHED: {f.error[:200]}"))
        for d in f.dominoes:
            if d.good:
                continue
            if not d.found:
                rows.append((1e6, f"seed {d.seed} step {d.step} ({d.kind}) {d.name}: MISSED (true {d.cls})"))
                continue
            bad = d.pos_err / GOOD_POS + d.axis_err / GOOD_AXIS + (3 if d.est_cls != d.cls else 0)
            rows.append((bad, f"seed {d.seed} step {d.step} ({d.kind}) {d.name}: pos {d.pos_err * 1000:.1f} mm, "
                              f"axis {math.degrees(d.axis_err):.1f} deg, class {d.est_cls} (true {d.cls})"))
        if f.phantoms:
            rows.append((2.0 * f.phantoms, f"seed {f.seed} step {f.step} ({f.kind}): {f.phantoms} phantom detection(s)"))
    rows.sort(key=lambda r: -r[0])
    return [r[1] for r in rows[:k]]


def paired(parent: list[FrameResult], cand: list[FrameResult]) -> dict:
    """Domino-by-domino: dominoes only the candidate gets right vs only the parent; one-sided sign test."""
    key = lambda d: (d.seed, d.step, d.name)  # noqa: E731
    a = {key(d): d.good for f in parent for d in f.dominoes}
    b = {key(d): d.good for f in cand for d in f.dominoes}
    common = a.keys() & b.keys()
    gain = sum(1 for k in common if b[k] and not a[k])
    loss = sum(1 for k in common if a[k] and not b[k])
    n = gain + loss
    p = sum(math.comb(n, i) for i in range(gain, n + 1)) / 2 ** n if n else 1.0
    pa = sum(f.phantoms for f in parent)
    pb = sum(f.phantoms for f in cand)
    return {"n": len(common), "cand_only": gain, "parent_only": loss, "p_value": round(p, 5),
            "phantoms_parent": pa, "phantoms_cand": pb}


# ------------------------------------------------------------------ the real frame


def real_check(estimator: str | Path | None = None, *, task_path: Path = TASK) -> dict:
    """The real D415 frame of four lying-flat dominoes vs the guide-mode probe (coarse, see the module doc)."""
    from skillforge.perception import CameraFrame

    z = np.load(REAL_FRAME)
    T = np.array(json.loads(T_CORRECTED.read_text())["T_world_cam"], float)
    frame = CameraFrame(rgb=z["rgb"], depth=z["depth"].astype(np.float32), K=z["K"], T_world_cam=T)
    probes = json.loads(PROBE.read_text())
    task = load_task(task_path)
    est = load_estimator_class(estimator)()
    est.reset(task)
    try:
        dets = est.detect([frame])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "found": 0, "n": len(probes)}
    used: set[int] = set()
    rows = []
    for pr in probes:
        xy = np.array(pr["pos"][:2], float)
        best = None
        for k, d in enumerate(dets):
            if k in used:
                continue
            dist = float(np.linalg.norm(np.asarray(d.xy, float) - xy))
            if dist < 0.02 and (best is None or dist < best[0]):
                best = (dist, k)
        if best is None:
            rows.append({"label": pr["label"], "found": False})
            continue
        used.add(best[1])
        d = dets[best[1]]
        rows.append({"label": pr["label"], "found": True, "xy_mm": round(best[0] * 1000, 1),
                     "class": pose_class(d.quat), "n_points": int(d.n_points)})
    found = [r for r in rows if r["found"]]
    return {"n": len(probes), "found": len(found), "flat": sum(r.get("class") == "flat" for r in found),
            "xy_mm_mean": round(float(np.mean([r["xy_mm"] for r in found])), 1) if found else None,
            "phantoms": len(dets) - len(used), "rows": rows}


def report_text(summary: dict, frames: list[FrameResult], k: int = 15) -> str:
    lines = [json.dumps({x: summary[x] for x in summary if x not in ("by_kind", "by_class")})]
    lines.append("by kind: " + json.dumps(summary["by_kind"]))
    lines.append("by true class: " + json.dumps(summary["by_class"]))
    lines.append("worst:")
    lines += [f"- {w}" for w in worst(frames, k)]
    return "\n".join(lines)


def parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


Factory = Callable[..., object]
__all__ = ["Sample", "build_split", "load_estimator_class", "load_split", "paired", "pose_class", "axis_error",
           "real_check", "render_seed", "score_sample", "score_split", "summarize", "worst"]
