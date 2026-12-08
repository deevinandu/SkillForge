"""T7: lab perception for identical dominoes (boxes): standing, leaning or lying, from one depth camera.

`DominoEstimator.detect` (one depth frame -> one `BoxDetection` per domino it can separate):
1. Back-project the frame, keep the work area, fit the table plane (as `IdenticalCylinderEstimator`).
2. Points between `min_height` and the domino's height + 2 cm above the table; anything taller (the
   arm, a shelf) and the points near it are left out.
3. Connected patches on a 4 mm grid. Standing dominoes 34 mm apart (17.8 mm of air) are separate
   patches; a fallen chain is one patch. A patch is split among the dominoes whose last known
   position (`refs`, from the caller's records) lies in it, each point to the nearest such position.
   A patch with no known domino in it is one domino.
4. Per domino, the tilt (angle of its long axis from vertical):
   - mostly upright (its highest points reach 0.9 of its height): from how far its top has shifted
     from its base along the face normal, `asin(shift / H)` (the base is its last known position);
     a height reading is useless here (a 0.3 rad lean is TALLER than upright: 53 vs 51 mm);
   - further over: from its height, `h(t) = H cos t + T sin t` (T: thickness), inverted on
     t in [0.31, pi/2] where it is monotone (53.4 mm down to T).
   The direction of the lean: along the last known face normal, towards where its top went.
   Yaw of an upright domino: the top face's long side (PCA), else its last known yaw.
5. The quaternion (w, x, y, z): yaw about z, then the tilt about the domino's own y (its width
   axis), so its +z end goes the way it fell, as `object_toppled` judges it.

`DominoTablePerception` is `TablePerception` (bookkeeping for precision, the camera for change)
with what dominoes need: the records are passed to the estimator as `refs` (the split above); the
estimator names its detections, so a fallen domino lying where the next one stood is not taken for
it; a tilt change of more than `tip_tol` is a real change (`TablePerception` only knew upright vs
lying); "holding" means the fingers closed to about a domino's WIDTH (the push closes them to 8 mm
on nothing: that is not a grasp); and a held domino turns with the hand (StandUp turns it upright).

Tested on MuJoCo-rendered frames at the lab camera pose (tests/test_real_dominoes.py). Not yet run
on the real camera with real dominoes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from skillforge.contracts import Observation, TaskSpec
from skillforge.perception import CameraFrame, Estimate, backproject
from skillforge.perception.estimators import quat_yaw, voxel_downsample, yaw_quat

from .background import TablePerception
from .cans import IdenticalCylinderEstimator


def _qmul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qconj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def box_quat(yaw: float, tilt: float) -> np.ndarray:
    """Yaw about world z, then `tilt` about the box's own y axis: +z leans towards (cos yaw, sin yaw)."""
    qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    qy = np.array([np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0])
    return _qmul(qz, qy)


def tilt_of(q) -> float:
    w, x, y, _z = (float(v) for v in q)
    return float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1.0, 1.0)))


def face_normal(q) -> np.ndarray:
    """The box's local x axis (its face normal, the way it falls) in the table plane."""
    w, x, y, z = (float(v) for v in q)
    v = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


@dataclass
class BoxDetection:
    xy: np.ndarray
    z: float  # centre height above the table
    quat: np.ndarray  # (w, x, y, z)
    tilt: float
    n_points: int
    confidence: float
    name: str | None = None  # the known domino this patch (or part of a patch) was assigned to
    layer: int = 0  # everything stands on the table (TablePerception's support check)

    @property
    def lying(self) -> bool:
        return self.tilt > np.pi / 4


@dataclass
class DominoEstimator:
    """`PoseEstimator` for the task's movable boxes, which must all have the same size."""

    workspace: tuple[float, float, float, float] = (0.15, 0.85, -0.45, 0.45)  # x0, x1, y0, y1 (m)
    min_height: float = 0.005  # m above the table plane to count as object
    voxel: float = 0.002
    cell: float = 0.004  # m, grid for connected patches
    min_points: int = 100  # lab D415 at 1280x720: a lying domino gives 770-1000 points, glare and tape
    # edges 17-58 (2026-12-07); at 15 those blobs came out as extra dominoes
    ref_reach: float = 0.012  # m: a known domino this close to a patch's points is in it (a standing one's
    #   points are within ~15 mm of its centre; at 3 cm a domino knocked next to two others was split
    #   between them and never found: twin, 2026-11-29)
    max_match: float = 0.08  # m: farther than this from its expected place, a name is not given
    upright_frac: float = 0.9  # highest points above this fraction of H: tilt from the top's shift
    level_tilt: float = 0.15  # radians: a top face sloping less than this is a standing domino's
    needs_frames: bool = True
    names: list[str] = field(default_factory=list)
    half: np.ndarray = field(default_factory=lambda: np.zeros(3))  # half extents: thickness, width, height
    radius: float = 0.0  # half the WIDTH (what the fingers close on), for TablePerception
    half_height: float = 0.0
    max_width: float = 0.08
    # name -> (pos, quat[, base]): base True (default) = pos is where it STANDS or last stood upright,
    # its base for a lean; False = only a current position (it fell somewhere else)
    refs: dict[str, tuple] = field(default_factory=dict)
    _prior: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # this trial's start poses when they are not the task's own (a scattered task: lying anywhere in its
    # regions); set by `start_at`, kept across `reset` until replaced
    start: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    _last: dict[str, np.ndarray] = field(default_factory=dict)
    last_table: tuple[float, float, float] | None = None
    last_detections: list[BoxDetection] = field(default_factory=list)

    def reset(self, task: TaskSpec) -> None:
        boxes = [o for o in task.scene.objects if not o.fixed and o.shape == "box"]
        if not boxes:
            raise ValueError("the task has no movable boxes")
        sizes = {tuple(round(float(v), 5) for v in o.size) for o in boxes}
        if len(sizes) != 1:
            raise ValueError(f"identical boxes expected, got sizes {sizes}")
        self.names = sorted(o.name for o in boxes)
        self.half = np.asarray(boxes[0].size, dtype=float)
        self.radius, self.half_height = float(self.half[1]), float(self.half[2])
        self.max_width = float(task.scene.robot.max_gripper_width)
        self._prior = {o.name: (np.array(o.pose.pos, float), np.array(o.pose.quat, float)) for o in boxes}
        self._prior.update({n: (p.copy(), q.copy()) for n, (p, q) in self.start.items() if n in self._prior})
        # a lying start pose is not where the domino stands (refs' third field: base = False)
        self.refs = {n: (p, q, tilt_of(q) < np.pi / 4) for n, (p, q) in self._prior.items()}
        self._last = {}

    def start_at(self, poses: dict) -> None:
        """Name what the camera sees from these start poses ({name: (pos, quat)}) instead of the task's
        nominal ones. A scattered task (`SceneSpec.scatter`) starts the dominoes lying anywhere in its
        regions, up to 15 cm from the nominal poses, beyond `max_match`: every name came out wrong or
        missing. Call before `reset`; it holds for later resets until the next call."""
        self.start = {n: (np.asarray(p, float).copy(), np.asarray(q, float).copy()) for n, (p, q) in poses.items()}

    # -- geometry --------------------------------------------------------------

    @property
    def H(self) -> float:
        return 2 * float(self.half[2])

    @property
    def T(self) -> float:
        return 2 * float(self.half[0])

    def height_at(self, t: float) -> float:
        return self.H * np.cos(t) + self.T * np.sin(t)

    def tilt_from_height(self, h: float) -> float:
        """Invert `height_at` on [atan(T/H), pi/2], where it falls monotonically from its maximum to T."""
        lo, hi = float(np.arctan2(self.T, self.H)), np.pi / 2
        if h >= self.height_at(lo):
            return lo
        if h <= self.T:
            return hi
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.height_at(mid) > h else (lo, mid)
        return (lo + hi) / 2

    # -- the pipeline --------------------------------------------------------

    def _cloud(self, frames: list[CameraFrame]) -> np.ndarray:
        parts = [backproject(f) for f in frames if f is not None]
        if not parts:
            return np.zeros((0, 3))
        P = np.concatenate(parts)
        x0, x1, y0, y1 = self.workspace
        keep = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > -0.1) & (P[:, 2] < 0.6)
        return voxel_downsample(P[keep], self.voxel)

    def _patches(self, xy: np.ndarray) -> list[np.ndarray]:
        ij = np.floor(xy / self.cell).astype(int)
        cells: dict[tuple, list[int]] = {}
        for k, c in enumerate(map(tuple, ij)):
            cells.setdefault(c, []).append(k)
        seen: set[tuple] = set()
        out = []
        for start in cells:
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                i, j = stack.pop()
                comp += cells[(i, j)]
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        nb = (i + a, j + b)
                        if nb in cells and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
            out.append(np.array(comp))
        return out

    def _one(self, xy: np.ndarray, h: np.ndarray, ref: tuple | None, name: str | None,
             split: bool = False) -> BoxDetection | None:
        if len(xy) < self.min_points:
            return None
        H = self.H
        based = ref is not None and (bool(ref[2]) if len(ref) > 2 else True)
        hmax = float(np.percentile(h, 97))
        top = h > hmax - 0.006
        txy = xy[top].mean(axis=0)
        yaw_d = None
        if hmax >= self.upright_frac * H:
            # upright or leaning a little: the top face's long side is the width axis
            pts = xy[top] - txy
            if len(pts) >= 8:
                w, v = np.linalg.eigh(np.cov(pts.T))
                if w[1] > 1.5 * max(w[0], 1e-12):
                    width_axis = v[:, 1]
                    yaw_d = float(np.arctan2(width_axis[1], width_axis[0])) - np.pi / 2
            # the top face's own slope: level means upright, wherever it now stands (a domino that
            # SLID reads as leaning from its top's shift alone: twin, a nudged domino read 0.23 rad
            # and the skill drove the fingers into the table to repair it)
            band = h > hmax - 0.004
            level = True
            if band.sum() >= 20:
                A = np.c_[np.ones(int(band.sum())), xy[band]]
                coef, *_ = np.linalg.lstsq(A, h[band], rcond=None)
                level = float(np.arctan(np.hypot(coef[1], coef[2]))) < self.level_tilt
            if ref is not None and level:
                n_ref = face_normal(ref[1])
                if yaw_d is None:
                    yaw_d = float(np.arctan2(n_ref[1], n_ref[0]))
                d = np.array([np.cos(yaw_d), np.sin(yaw_d)])
                if float(d @ n_ref) < 0:
                    yaw_d += np.pi
                tilt, centre = 0.0, txy
            elif based:
                n_ref = face_normal(ref[1])
                if yaw_d is None:
                    yaw_d = float(np.arctan2(n_ref[1], n_ref[0]))
                d = np.array([np.cos(yaw_d), np.sin(yaw_d)])
                if float(d @ n_ref) < 0:  # the same axis as the record's, pointing its way
                    d, yaw_d = -d, yaw_d + np.pi
                shift = float((txy - ref[0][:2]) @ d)
                tilt = float(np.arcsin(np.clip(abs(shift) / H, 0.0, 1.0)))
                if tilt < 0.06:  # camera noise on the top's centre: upright, facing as recorded
                    tilt = 0.0
                    centre = txy
                else:
                    if shift < 0:  # leaning against its recorded face normal
                        d, yaw_d = -d, yaw_d + np.pi
                    centre = ref[0][:2] + d * (H / 2) * np.sin(tilt)
            elif not level:  # leaning, base unknown: the top face's own slope (it falls downhill)
                g = np.array([coef[1], coef[2]])
                tilt = float(np.arctan(np.linalg.norm(g)))
                d = -g / np.linalg.norm(g)
                yaw_d, centre = float(np.arctan2(d[1], d[0])), txy
            else:
                tilt, centre = 0.0, txy
                if yaw_d is None:
                    yaw_d = 0.0
        else:
            # Over or lying. The long axis on the table is the patch's (PCA), unless it is close to
            # the record's face normal (a domino that fell along its lane): then that, which is
            # steadier on a half-hidden chain. Its +z end: the way it moved from its record, else
            # the record's face normal, else either.
            mu = xy.mean(axis=0)
            a = np.array([1.0, 0.0])
            if len(xy) > 2:
                _w, v = np.linalg.eigh(np.cov((xy - mu).T))
                a = v[:, 1]
            if ref is not None:
                n_ref = face_normal(ref[1])
                # a slice of a split chain has its own shape, not the domino's (a 34 mm slice of a
                # 25.6 mm wide domino is longest ACROSS the lane): one that fell in place in a
                # chain fell along its face normal
                if (split and based) or abs(float(a @ n_ref)) > np.cos(np.radians(30)):
                    a = n_ref.copy()
                moved = float((mu - ref[0][:2]) @ a)
                if abs(moved) > 0.003:
                    a = a if moved > 0 else -a
                elif float(a @ n_ref) < 0:
                    a = -a
            along = (xy - mu) @ a
            lo, hi = np.percentile(along, [3, 97])
            mid = mu + a * (lo + hi) / 2
            yaw_d = float(np.arctan2(a[1], a[0]))
            W = 2 * float(self.half[1])
            if abs(hmax - self.T) < 0.005:  # flat on its big face
                tilt, zc = np.pi / 2, self.T / 2
                q = box_quat(yaw_d, tilt)
                centre = mid
            elif abs(hmax - W) < 0.005:  # on its narrow side: its width axis is vertical
                tilt, zc = np.pi / 2, W / 2
                q = _qmul(box_quat(yaw_d, tilt), np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]))
                centre = mid
            else:  # leaning (on the next domino, or on the table edge of its own base)
                tilt = self.tilt_from_height(hmax)
                zc = (H / 2) * np.cos(tilt) + (self.T / 2) * np.sin(tilt)
                q = box_quat(yaw_d, tilt)
                if based:
                    centre = ref[0][:2] + a * ((H / 2) * np.sin(tilt) + (self.T / 2) * (1 - np.cos(tilt)))
                else:
                    centre = mid
            conf = float(np.clip(len(xy) / 150.0, 0.0, 1.0))
            return BoxDetection(np.asarray(centre, float), float(zc), q, float(tilt), int(len(xy)), conf, name)
        zc = (H / 2) * np.cos(tilt) + (self.T / 2) * np.sin(tilt)  # above the table, which is at z 0
        conf = float(np.clip(len(xy) / 150.0, 0.0, 1.0))
        return BoxDetection(np.asarray(centre, float), float(zc), box_quat(yaw_d, tilt), float(tilt),
                            int(len(xy)), conf, name)

    def _split(self, xy: np.ndarray, hz: np.ndarray, inside: list[str], refs: dict) -> dict:
        """Points of one patch holding several known dominoes -> name -> point indices.

        Standing dominoes whose bases touch still have separate TOPS: each top (points above 0.8 H,
        connected on a finer grid) anchors the domino nearest to it (within 15 mm of its record),
        and a top no record claims anchors an unnamed one (knocked there). Every point then goes
        to the nearest anchor; a domino with no top of its own (it is down) is anchored at its
        record (its base). (Twin, 2026-11-29: two nudged dominoes 21 mm apart, split around a
        stale record, read 13 deg off in yaw, and the grasp knocked one over.)"""
        top = np.flatnonzero(hz > 0.8 * self.H)
        comps = []
        if len(top):
            old = self.cell
            self.cell = 0.003
            try:
                comps = [top[c] for c in self._patches(xy[top]) if len(c) >= 8]
            finally:
                self.cell = old
        # a top that several upright records are near is several dominoes touching (2 mm apart
        # after a nudge): split it by k-means, started at those records
        tops = []
        for c in comps:
            cen = xy[c].mean(axis=0)
            mine = [n for n in inside if tilt_of(refs[n][1]) < 0.25
                    and float(np.min(np.linalg.norm(xy[c] - refs[n][0][:2], axis=1))) < 0.012]
            if len(mine) < 2:
                tops.append(cen)
                continue
            pts = xy[c]
            ks = np.array([refs[n][0][:2] for n in mine], dtype=float)
            for _ in range(15):
                lab = np.argmin(np.linalg.norm(pts[:, None, :] - ks[None], axis=2), axis=1)
                ks = np.array([pts[lab == j].mean(axis=0) if np.any(lab == j) else ks[j] for j in range(len(ks))])
            tops += list(ks)
        anchors: dict = {}
        free = list(range(len(tops)))
        pairs = sorted((float(np.linalg.norm(tops[k] - refs[n][0][:2])), n, k) for n in inside for k in free)
        for dist, n, k in pairs:
            if n in anchors or k not in free or dist > 0.025:  # a nudge moves a domino up to 2 cm
                continue
            anchors[n] = tops[k]
            free.remove(k)
        for n in inside:  # no top of its own: it is down (fell in place), anchored at its base
            anchors.setdefault(n, refs[n][0][:2])
        for j, k in enumerate(free):  # a standing domino no record is near
            anchors[f"_unknown_{j}"] = tops[k]
        names = list(anchors)
        cen = np.array([anchors[n] for n in names])
        who = np.argmin(np.linalg.norm(xy[:, None, :] - cen[None], axis=2), axis=1)
        return {n: np.flatnonzero(who == k) for k, n in enumerate(names)}

    def detect(self, frames: list[CameraFrame]) -> list[BoxDetection]:
        P = self._cloud(frames)
        if len(P) == 0:
            self.last_table, self.last_detections = None, []
            return []
        c = IdenticalCylinderEstimator.table_plane(P)
        self.last_table = c
        h = P[:, 2] - (c[0] + c[1] * P[:, 0] + c[2] * P[:, 1])
        # Points up to `cut` above the table. Taller things (the arm hovering over the lane, a shelf)
        # lose only their own points; a patch that reaches the cut is the lower part of something
        # taller (a wall, fingers reaching down) and is dropped whole, below. (Dropping every point
        # UNDER a tall point, as the can estimator does, blanked the lane while the hand hovered
        # 14 cm above it after the push: the fall was never seen. Twin, 2026-11-29.)
        cut = self.H + 0.02
        keep = (h > self.min_height) & (h < cut)
        P, h = P[keep], h[keep]
        out: list[BoxDetection] = []
        if len(P) == 0:
            self.last_detections = out
            return out
        refs = {n: (np.asarray(r[0], float), np.asarray(r[1], float), bool(r[2]) if len(r) > 2 else True)
                for n, r in self.refs.items()}
        for idx in self._patches(P[:, :2]):
            if len(idx) < self.min_points:
                continue
            xy, hz = P[idx, :2], h[idx]
            if float(hz.max()) > cut - 0.005:  # cut off from something taller: not a domino
                continue
            inside = [n for n, (p, _q, _b) in refs.items()
                      if float(np.min(np.linalg.norm(xy - p[:2], axis=1))) < self.ref_reach]
            if not inside:
                d = self._one(xy, hz, None, None)
                if d is not None:
                    out.append(d)
                continue
            if len(inside) == 1:
                groups = {inside[0]: np.arange(len(xy))}
            else:
                groups = self._split(xy, hz, inside, refs)
            for n, g in groups.items():
                d = self._one(xy[g], hz[g], refs.get(n), n if n in refs else None, split=len(groups) > 1)
                if d is not None:
                    out.append(d)
        self.last_detections = out
        return out

    # -- PoseEstimator ---------------------------------------------------------

    def estimate(self, frames: list[CameraFrame], obs: Observation | None = None) -> dict[str, Estimate]:
        dets = self.detect(frames)
        out: dict[str, Estimate] = {}
        used: set[int] = set()
        for k, d in enumerate(dets):  # named by the patch split
            if d.name in self.names and d.name not in out:
                out[d.name] = self._est(d)
                used.add(k)
        expect = {n: self._last.get(n, self._prior[n][0]) for n in self.names if n not in out}
        pairs = sorted((float(np.linalg.norm(np.r_[dets[k].xy, dets[k].z] - expect[n])), n, k)
                       for n in expect for k in range(len(dets)) if k not in used)
        for dist, n, k in pairs:
            if n in out or k in used or dist > self.max_match:
                continue
            out[n] = self._est(dets[k])
            used.add(k)
        for n in self.names:
            if n not in out:
                out[n] = Estimate(np.zeros(3), yaw_quat(0.0), found=False)
            else:
                self._last[n] = out[n].pos.copy()
        return out

    @staticmethod
    def _est(d: BoxDetection) -> Estimate:
        return Estimate(np.array([d.xy[0], d.xy[1], d.z]), d.quat.copy(), True, confidence=d.confidence,
                        n_points=d.n_points, xy=d.xy.copy(), xy_confidence=d.confidence)


class DominoTablePerception(TablePerception):
    """`TablePerception` for dominoes (see the module docstring)."""

    def __init__(self, estimator: DominoEstimator, frames, camera: str, *, tip_tol: float = 0.25,
                 grip_margin: float = 0.006, moved: float = 0.005, yaw_tol: float = 0.07,
                 clear_z: float | None = None, **kw):
        # moved 5 mm, yaw 0.07 rad: the camera places a standing domino within ~1.5 mm and ~2 deg
        # (twin, lab camera pose), against spots of +-6/8 mm and 0.12 rad; at TablePerception's 2.5 cm
        # a nudged domino (the lab task nudges 8-20 mm, 0.1-0.4 rad) was never repaired.
        # clear_z: the hand 6 cm above the dominoes' tops leaves them in view (its points are cut
        # off as taller than a domino); at 20 cm the fall after the push was never measured.
        if clear_z is None:
            clear_z = 2 * float(estimator.half_height) + 0.06
        super().__init__(estimator, frames, camera, moved=moved, clear_z=clear_z, **kw)
        self.tip_tol, self.grip_margin, self.yaw_tol = tip_tol, grip_margin, yaw_tol
        self.moved_down, self.down = 0.02, 0.9  # m, rad: see _apply
        self.hand_clear = 0.055  # m: see _hidden_by_hand
        self._camera_pos: np.ndarray | None = None
        self.base: dict[str, np.ndarray] = {}  # name -> where it last stood upright (its base for a lean)
        self._grasp_q: tuple[np.ndarray, np.ndarray] | None = None  # (hand, domino) orientation at the grasp

    def _reset_state(self) -> None:
        super()._reset_state()
        self._grasp_q = None
        self.base = {}

    def _holding(self, obs) -> bool:
        w = 2 * float(self.inner.radius)
        return w - self.grip_margin < float(obs.gripper_width) < w + self.slack

    def _detect(self, obs):
        frame = self.frames.capture(self.camera)
        if frame is None:
            return None
        # each record's BASE when known: a fallen domino's record is its fallen centre, and a lean
        # measured from that walked the domino ~2 cm further every measurement (twin, 2026-11-29)
        self.inner.refs = {n: ((self.base[n] if n in self.base else p).copy(), self.quat.get(n, yaw_quat(0.0)).copy(),
                               n in self.base)
                           for n, p in self.pos.items() if n != self.held}
        T = getattr(frame, "T_world_cam", None)
        self._camera_pos = None if T is None else np.asarray(T, dtype=float)[:3, 3].copy()
        return self.inner.detect([frame])

    def _hidden_by_hand(self, p, ee) -> bool:
        """Does the camera's line of sight to `p` pass within `hand_clear` of the hand (the tool
        point and 8 cm above it) when the frame was captured? Then what it saw there is half
        hidden: records near it are left alone. (Twin: with the hand 13 cm over two dominoes,
        their half-hidden tops read 7-8 mm off.)"""
        c = getattr(self, "_camera_pos", None)
        if c is None or ee is None:
            return False
        p, e = np.asarray(p, dtype=float), np.asarray(ee, dtype=float)
        v = p - c
        L = float(v @ v)
        if L < 1e-12:
            return False
        for q in (e, e + np.array([0.0, 0.0, 0.08])):
            t = float(np.clip((q - c) @ v / L, 0.0, 1.0))
            if float(np.linalg.norm(c + t * v - q)) < self.hand_clear:
                return True
        return False

    def _apply(self, dets: list, ee=None) -> None:
        """Change detection per NAMED detection: a domino's record changes only when the camera
        finds it more than `moved` away or more than `tip_tol` tilted differently, the same way in
        two measurements in a row (a hidden or half-seen domino makes one-off readings), or at once
        for one that slipped out of the hand."""
        named = {d.name: d for d in dets if getattr(d, "name", None) in self.pos and d.name != self.held
                 and not self._hidden_by_hand(np.array([d.xy[0], d.xy[1], 2 * self.inner.half_height]), ee)}
        candidates: dict[str, np.ndarray] = {}
        for n, d in named.items():
            p, q = np.array([d.xy[0], d.xy[1], d.z]), np.asarray(d.quat, float)
            rec_q = self.quat.get(n, yaw_quat(0.0))
            rec_t = tilt_of(rec_q)
            # x/y only: a released domino's booked height is a few mm off (it drops from the fingers)
            # A fallen domino's centre and angle are rough (half hidden, leaning on the next): it is a
            # change only past `moved_down`, and "down" vs "more down" (both past `down`) is none.
            # (Twin: records flipped between 1.2 and 1.5 rad and moved 5-10 mm every measurement
            # after the fall, so the skill never saw the row settle and ran out of time.)
            tilted = d.tilt > self.tip_tol or rec_t > self.tip_tol
            far = float(np.linalg.norm(p[:2] - self.pos[n][:2])) > (self.moved_down if tilted else self.moved)
            tipped = abs(d.tilt - rec_t) > self.tip_tol and not (d.tilt > self.down and rec_t > self.down)
            turned = False
            if d.tilt < self.tip_tol and rec_t < self.tip_tol:  # both upright: compare yaw (mod pi)
                a, b = face_normal(q), face_normal(rec_q)
                turned = float(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))) > self.yaw_tol
            if not (far or tipped or turned):
                if d.tilt > self.tip_tol:  # leaning or lying: the camera's angle is the best there is
                    self.quat[n] = q
                continue
            prev = self._candidate.get(n)
            if n in self.dropped or (prev is not None and np.linalg.norm(prev[:2] - p[:2]) < 0.004
                                     and abs(tilt_of(prev[3:]) - d.tilt) < self.tip_tol):
                self.pos[n], self.quat[n] = p, q
                self.dropped.discard(n)
                self.events.append(f"perception:{'tipped' if tipped else 'moved'}:{n}")
            else:
                candidates[n] = np.r_[p, q]
        # An unnamed patch: a domino that slipped out of the hand, or one knocked somewhere new.
        # It goes to the nearest domino the camera did not find (a slipped one at once; any other
        # only if it is not under the arm and the same patch is seen twice in a row: a domino the
        # arm hides is unknown, not moved). (Twin: a domino knocked 6 cm next to two others was
        # never found, and the skill went back for it at its empty start spot.)
        loose = [d for d in dets if getattr(d, "name", None) is None]
        missing = [n for n in self.pos if n not in named and n != self.held
                   and (n in self.dropped or not (self._shadowed(self.pos[n], ee) or self._hidden_by_hand(self.pos[n], ee)))]
        loose = [d for d in loose if not self._hidden_by_hand(np.array([d.xy[0], d.xy[1], 2 * self.inner.half_height]), ee)]
        pairs = sorted((float(np.linalg.norm(d.xy - self.pos[n][:2])), n, k)
                       for n in missing for k, d in enumerate(loose))
        taken: set[int] = set()
        done: set[str] = set()
        for _dist, n, k in pairs:
            if n in done or k in taken:
                continue
            d = loose[k]
            p, q = np.array([d.xy[0], d.xy[1], d.z]), np.asarray(d.quat, float)
            prev = self._candidate.get(n)
            done.add(n)
            taken.add(k)
            if n in self.dropped or (prev is not None and np.linalg.norm(prev[:2] - p[:2]) < 0.004):
                self.pos[n], self.quat[n] = p, q
                self.dropped.discard(n)
                self.base.pop(n, None)  # where it stood before is not its base now
                self.events.append(f"perception:moved:{n}")
            else:
                candidates[n] = np.r_[p, q]
        self._candidate = candidates

    def estimate(self, frames, obs: Observation | None = None) -> dict[str, Estimate]:
        was = self.held
        out = super().estimate(frames, obs)
        for n, q in self.quat.items():  # an upright record is its own base
            if n in self.pos and tilt_of(q) < self.tip_tol:
                self.base[n] = self.pos[n].copy()
        if obs is None:
            return out
        if self.held is not None:
            q_ee = np.asarray(obs.ee_quat, dtype=float)
            if was != self.held or self._grasp_q is None:
                self._grasp_q = (q_ee.copy(), self.quat.get(self.held, yaw_quat(0.0)).copy())
            q0_ee, q0 = self._grasp_q
            q = _qmul(_qmul(q_ee, _qconj(q0_ee)), q0)
            q /= np.linalg.norm(q)
            self.quat[self.held] = q
            if self.held in out:
                out[self.held] = Estimate(out[self.held].pos, q.copy(), True, confidence=1.0, n_points=0)
        else:
            self._grasp_q = None
        return out


def identical_boxes(task: TaskSpec) -> bool:
    boxes = [o for o in task.scene.objects if not o.fixed and o.shape == "box"]
    movable = [o for o in task.scene.objects if not o.fixed]
    return bool(boxes) and len(boxes) == len(movable) and len({tuple(round(float(v), 5) for v in o.size)
                                                               for o in boxes}) == 1


__all__ = ["BoxDetection", "DominoEstimator", "DominoTablePerception", "box_quat", "face_normal",
           "identical_boxes", "quat_yaw", "tilt_of"]
