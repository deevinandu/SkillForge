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
    face_fill: float = 0.55  # share of a face's area that must be seen level to fit it
    name_reach: float = 0.04 # m: a record this close to a fitted face's centre names it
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
            # Part of a lying domino: PCA of a stub points across it. Its width is known, so the long
            # axis is the box side that is NOT the width, and the centre is slid along it to the record.
            for level, width in ((self.T, W), (W, self.T)):
                seen = xy[np.abs(h - level) < 0.004]
                if abs(hmax - level) < 0.005 and not split and len(seen) >= 40:
                    t, mid = self._fit_part(seen, H, width, ref)
                    a_fit = np.array([np.cos(t), np.sin(t)])
                    sign = float((mid - ref[0][:2]) @ a_fit) if ref is not None else 0.0
                    if abs(sign) <= 0.003 and ref is not None:
                        sign = float(a_fit @ face_normal(ref[1]))
                    a = -a_fit if sign < 0 else a_fit
                    yaw_d = float(np.arctan2(a[1], a[0]))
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

    def _covers(self, p: np.ndarray, q: np.ndarray, xy: np.ndarray) -> bool:
        """Is the patch inside a LYING record's footprint? (The end of a domino half out of view can be
        farther than `ref_reach` from its centre.)"""
        w, x, y, z = (float(v) for v in q)
        axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
        if np.linalg.norm(axis) < 0.97:
            return False
        a = axis / np.linalg.norm(axis)
        d = xy - p[:2]
        inside = (np.abs(d @ a) < self.H / 2 + 0.004) & (np.abs(d @ np.array([-a[1], a[0]])) < self.half[1] + 0.003)
        return bool(inside.mean() > 0.9)

    def _fit_part(self, pts: np.ndarray, length: float, width: float, ref: tuple | None):
        """(long-axis angle, centre) of a lying face from the part of it in view."""
        # little of it seen, and all of that where the record says it lies (same face up): nothing
        # contradicts the record, and a stub cannot measure better than it
        columns = len(np.unique(np.floor(pts / self.voxel).astype(int), axis=0))
        # (not for a record that is a BASE: a fallen domino does not lie centred on it)
        based = ref is not None and (bool(ref[2]) if len(ref) > 2 else True)
        if ref is not None and not based and columns < 0.7 * length * width / self.voxel**2:
            w, x, y, z = (float(v) for v in ref[1])
            up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])  # world z, body frame
            axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])  # the long axis on the table
            level = self.T if width > self.T + 0.001 else 2 * float(self.half[1])
            if np.linalg.norm(axis) > 0.97 and abs(float(np.abs(up) @ (2 * self.half)) - level) < 0.003:
                a = axis / np.linalg.norm(axis)
                d = pts - ref[0][:2]
                inside = (np.abs(d @ a) < length / 2 + 0.003) & (np.abs(d @ np.array([-a[1], a[0]])) < width / 2 + 0.003)
                if inside.mean() > 0.97:
                    return float(np.arctan2(a[1], a[0])), ref[0][:2].copy()
        angles = np.radians(np.arange(0.0, 180.0, 2.0))
        U = np.c_[np.cos(angles), np.sin(angles)]
        V = np.c_[-np.sin(angles), np.cos(angles)]
        eu = np.ptp(np.percentile(pts @ U.T, [1.0, 99.0], axis=0), axis=0) + self.voxel / 2
        ev = np.ptp(np.percentile(pts @ V.T, [1.0, 99.0], axis=0), axis=0) + self.voxel / 2
        cost = np.abs(ev - width) + np.maximum(eu - length, 0.0) + 8.0 * np.maximum(eu * ev - np.min(eu * ev), 0.0)
        if ref is not None:  # both box sides could be the width: the record's long axis breaks the tie
            cost += 0.002 * (1 - np.abs(U @ face_normal(ref[1])))
        th = float(angles[int(np.argmin(cost))])
        centre = self._place(pts, th, pts.mean(axis=0), length, width, None if ref is None else ref[0][:2])
        return th, centre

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

    # -- level faces of known size ---------------------------------------------

    def _top_map(self, P: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Highest point of each `voxel` column: vertical faces collapse into the edge of their top."""
        ij = np.floor(P[:, :2] / self.voxel).astype(np.int64)
        key = ij[:, 0] * 1000003 + ij[:, 1]
        order = np.lexsort((-h, key))
        first = order[np.r_[True, np.diff(key[order]) != 0]]
        return P[first, :2], h[first]

    def _row_angle(self, pts: np.ndarray, la: float, lb: float) -> float | None:
        """Faces touching in a row share one side: the blob's own box gives their orientation (inside
        a big blob a rectangle turned a quarter fits as well, which the placement alone cannot tell)."""
        angles = np.radians(np.arange(0.0, 90.0, 1.0))
        R = np.stack([np.c_[np.cos(angles), np.sin(angles)], np.c_[-np.sin(angles), np.cos(angles)]], axis=1)
        uv = np.einsum("kij,nj->kni", R, pts)
        ext = np.percentile(uv, 99.0, axis=1) - np.percentile(uv, 1.0, axis=1)
        k = int(np.argmin(ext[:, 0] * ext[:, 1]))
        eu, ev = ext[k] + self.voxel
        err = [min(abs(eu - la), abs(ev - lb)), min(abs(ev - la), abs(eu - lb))]
        if min(err) > 0.004:
            return None
        return float(angles[k] + (0.0 if err[0] <= err[1] else np.pi / 2))

    def _tiles(self, pts: np.ndarray, th: float, la: float, lb: float) -> list[np.ndarray]:
        """Centres of k faces packed side by side along lb, if the blob is exactly such a row. (Placed
        one at a time, the first lands anywhere along the row, often astride two.)"""
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        lo, hi = np.percentile(pts @ R.T, [0.5, 99.5], axis=0)
        eu, ev = hi - lo + self.voxel / 2
        k = int(round((ev - lb) / (lb + 0.001))) + 1
        if k < 2 or abs(eu - la) > 0.006:
            return []
        pitch = (ev - lb) / (k - 1)
        if not lb - 0.0015 < pitch < lb + 0.0035:
            return []
        mid = (lo + hi) / 2
        return [R.T @ np.array([mid[0], mid[1] + (i - (k - 1) / 2) * pitch]) for i in range(k)]

    def _best_rect(self, pos: np.ndarray, neg: np.ndarray, la: float, lb: float,
                   near: float | None = None) -> tuple[float, np.ndarray]:
        """Place an la x lb rectangle: most level cells inside, fewest lower cells (table) inside."""
        g = self.voxel
        na, nb = int(round(la / g)), int(round(lb / g))
        origin = pos.mean(axis=0)
        p, q = pos - origin, neg - origin
        reach = float(np.abs(p).max()) * 1.5 + la
        q = q[np.max(np.abs(q), axis=1) < reach]
        n = int(2 * reach / g) + na + 2
        best = (-np.inf, 0.0, origin)
        angles = np.radians(np.arange(0.0, 180.0, 3.0)) if near is None else near + np.radians([-3.0, 0.0, 3.0])
        for th in angles:
            R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
            img = np.zeros((n, n))
            for pts, val in ((q, -1.0), (p, 1.0)):
                ij = np.clip(((pts @ R.T + reach) / g).astype(int), 0, n - 1)
                img[ij[:, 0], ij[:, 1]] = val
            S = np.zeros((n + 1, n + 1))
            S[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
            win = S[na:, nb:] - S[:-na, nb:] - S[na:, :-nb] + S[:-na, :-nb]
            top = float(win.max())
            if top > best[0]:
                at = np.argwhere(win >= top - 0.5).mean(axis=0)
                c = (at + np.array([na, nb]) / 2) * g - reach
                best = (top, float(th), origin + R.T @ c)
        return best[1], best[2]

    def _refine_rect(self, pts: np.ndarray, th: float, centre: np.ndarray, la: float, lb: float):
        """The orientation near `th` whose bounding box fits the cells best; centred on it where it is whole."""
        best = None
        for t in th + np.radians(np.arange(-6.0, 6.1, 0.5)):
            R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            uv = pts @ R.T
            lo, hi = np.percentile(uv, [0.5, 99.5], axis=0)
            area = float(np.prod(hi - lo))
            if best is None or area < best[0]:
                best = (area, float(t), R, lo, hi)
        _a, t, R, lo, hi = best
        c = R @ centre
        for k, length in enumerate((la, lb)):
            if hi[k] - lo[k] > length - 0.004:
                c[k] = (lo[k] + hi[k]) / 2
        return t, R.T @ c

    @staticmethod
    def _place(pts: np.ndarray, th: float, centre: np.ndarray, la: float, lb: float, ref_xy) -> np.ndarray:
        """Centre of an la x lb face from the cells seen of it. A side seen whole: its middle. A side cut
        short (occluded, out of view): anywhere that still covers the cells, nearest the record."""
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        uv = pts @ R.T
        lo, hi = np.percentile(uv, [1.0, 99.0], axis=0)
        c = R @ centre
        r = None if ref_xy is None or np.linalg.norm(ref_xy - centre) > 0.05 else R @ ref_xy
        for k, length in enumerate((la, lb)):
            if hi[k] - lo[k] > length - 0.004:
                c[k] = (lo[k] + hi[k]) / 2
            elif r is not None:
                c[k] = np.clip(r[k], hi[k] - length / 2, lo[k] + length / 2)
        return R.T @ c

    def _faces(self, xy: np.ndarray, h: np.ndarray, refs: dict) -> list[tuple]:
        """Horizontal domino faces: (kind, centre, angle of the la axis, la, lb, height, n cells)."""
        H, T, W = self.H, self.T, 2 * float(self.half[1])
        g2 = self.voxel**2
        levels = (("standing", H + T, W, T), ("standing", H, W, T), ("side", W, H, T), ("flat", T, H, W))
        found: list[tuple] = []
        free = np.ones(len(xy), bool)
        old, self.cell = self.cell, 0.0025
        try:
            for kind, level, la, lb in levels:
                tol = 0.005 if kind == "standing" else 0.004
                at = np.flatnonzero(free & (np.abs(h - level) < tol))
                need = self.face_fill * la * lb / g2
                if len(at) < need:
                    continue
                neg = xy[h < level - 0.006]
                for comp in self._patches(xy[at]):
                    rest = at[comp]
                    near = None
                    if len(rest) > 1.35 * la * lb / g2:
                        near = self._row_angle(xy[rest], la, lb)
                        # touching tops: an upright record among them knows the orientation best
                        if kind == "standing":
                            known = [(float(np.min(np.linalg.norm(xy[rest] - p[:2], axis=1))), n)
                                     for n, (p, q, _b) in refs.items() if tilt_of(q) < 0.25]
                            if known and min(known)[0] < 0.006:
                                nr = face_normal(refs[min(known)[1]][1])
                                near = float(np.arctan2(nr[1], nr[0])) + np.pi / 2
                    row = [] if near is None else self._tiles(xy[rest], near, la, lb)
                    while len(rest) >= need:
                        th, centre = (near, row.pop()) if row else self._best_rect(xy[rest], neg, la, lb, near)
                        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
                        inside = np.all(np.abs((xy[rest] - centre) @ R.T) < np.array([la, lb]) / 2 + 0.002, axis=1)
                        if inside.sum() < need:
                            break
                        ids = rest[inside]
                        th, centre = self._refine_rect(xy[ids], th, centre, la, lb)
                        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
                        if refs:
                            p_ref = min((r[0][:2] for r in refs.values()), key=lambda p: np.linalg.norm(p - centre))
                            centre = self._place(xy[ids], th, centre, la, lb, p_ref)
                        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
                        A = np.c_[np.ones(len(ids)), xy[ids] - centre]
                        coef, *_ = np.linalg.lstsq(A, h[ids], rcond=None)
                        if float(np.arctan(np.hypot(coef[1], coef[2]))) < self.level_tilt:
                            found.append((kind, centre, th, la, lb, level, len(ids)))
                            free[np.all(np.abs((xy - centre) @ R.T) < np.array([la, lb]) / 2 + 0.002, axis=1)] = False
                        rest = rest[~np.all(np.abs((xy[rest] - centre) @ R.T) < np.array([la, lb]) / 2 + 0.003,
                                            axis=1)]
        finally:
            self.cell = old
        return found

    def _from_face(self, face: tuple, n_points: int, ref: tuple | None, name: str | None) -> BoxDetection:
        kind, centre, th, _la, _lb, level, _n = face
        n_ref = None if ref is None else face_normal(ref[1])
        # the direction yaw names: the face normal of a standing domino, else its long axis
        yaw = th - np.pi / 2 if kind == "standing" else th
        d = np.array([np.cos(yaw), np.sin(yaw)])
        if n_ref is not None:
            moved = 0.0 if kind == "standing" else float((centre - ref[0][:2]) @ d)
            if (moved < 0) if abs(moved) > 0.003 else (float(d @ n_ref) < 0):
                yaw += np.pi
        if kind == "standing":
            tilt, zc, q = 0.0, level - self.H / 2, box_quat(yaw, 0.0)
        else:
            tilt, zc, q = np.pi / 2, level / 2, box_quat(yaw, np.pi / 2)
            if kind == "side":
                q = _qmul(q, np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]))
        conf = float(np.clip(n_points / 150.0, 0.0, 1.0))
        return BoxDetection(np.asarray(centre, float), float(zc), q, float(tilt), int(n_points), conf, name)

    def _standing_yaw(self, face: tuple, xy: np.ndarray, h: np.ndarray) -> tuple:
        """A standing domino's orientation from its top face's own long side (PCA of the points at its
        top level near the fitted centre), when that is clear, holds one top, and is within 35 deg of
        the rectangle fit.
        The rectangle search is coarse (3 deg steps, then a bounding-box refine that a neighbour's
        points or a cut-off side can pull): it read standing dominoes 7-24 deg off in yaw, past the
        perception's 0.07 rad `yaw_tol` (a correct domino re-booked as turned)."""
        kind, centre, th, la, lb, level, n = face
        near = (np.linalg.norm(xy - centre, axis=1) < 0.5 * float(np.hypot(la, lb)) + 0.002) & (np.abs(h - level) < 0.004)
        pts = xy[near]
        if len(pts) < 20:
            return face
        mu = pts.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((pts - mu).T))
        if w[1] < 1.5 * max(w[0], 1e-12):
            return face
        a = v[:, 1]
        # one top's extent (a neighbour's top inside the circle would skew the axis)
        uv = (pts - mu) @ v
        ext = np.percentile(uv, 98, axis=0) - np.percentile(uv, 2, axis=0)
        if ext[1] > la + 0.004 or ext[0] > lb + 0.004:
            return face
        d = (float(np.arctan2(a[1], a[0])) - th + np.pi / 2) % np.pi - np.pi / 2
        if abs(d) > np.radians(35):
            return face
        return (kind, mu if np.linalg.norm(mu - centre) < 0.004 else centre, th + d, la, lb, level, n)

    def _at_edge(self, xy: np.ndarray) -> bool:
        """Cut by the work area's border: part of something larger outside it (rail, wall, table edge)."""
        x0, x1, y0, y1 = self.workspace
        m = 0.004
        return bool(xy[:, 0].min() < x0 + m or xy[:, 0].max() > x1 - m
                    or xy[:, 1].min() < y0 + m or xy[:, 1].max() > y1 - m)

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
        cut = self.H + self.T + 0.012  # a domino may stand on a flat one
        low = (h > -0.015) & (h < cut)
        top_xy, top_h = self._top_map(P[low], h[low])
        keep = (h > self.min_height) & (h < cut)
        P, h = P[keep], h[keep]
        out: list[BoxDetection] = []
        if len(P) == 0:
            self.last_detections = out
            return out
        refs = {n: (np.asarray(r[0], float), np.asarray(r[1], float), bool(r[2]) if len(r) > 2 else True)
                for n, r in self.refs.items()}
        # patches that reach the cut (arm) or the work area's border are not dominoes
        # (a whole face beside the hand is still a face: the arm test is only for the leftovers)
        valid = np.zeros(len(P), bool)
        tall = np.zeros(len(P), bool)
        for idx in self._patches(P[:, :2]):
            if len(idx) >= self.min_points and not self._at_edge(P[idx, :2]):
                valid[idx] = True
                tall[idx] = float(h[idx].max()) > cut - 0.005
        P, h, tall = P[valid], h[valid], tall[valid]
        if len(P) == 0:
            self.last_detections = out
            return out
        # 1. whole horizontal faces of the known sizes
        tree_free = np.ones(len(P), bool)
        faces = []
        for face in self._faces(top_xy, top_h, refs):
            _kind, centre, th, la, lb, level, _n = face
            R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
            mine = tree_free & np.all(np.abs((P[:, :2] - centre) @ R.T) < np.array([la, lb]) / 2 + 0.005, axis=1)
            mine &= h < level + 0.006
            if int(mine.sum()) < self.min_points:
                continue
            tree_free &= ~mine
            if _kind == "standing":
                face = self._standing_yaw(face, P[:, :2], h)
            faces.append((face, int(mine.sum())))
        # names: one record to one face, nearest first
        pairs = sorted((float(np.linalg.norm(f[1] - refs[n][0][:2])), n, k)
                       for k, (f, _c) in enumerate(faces) for n in refs)
        named: dict[int, str] = {}
        for dist, n, k in pairs:
            if dist < self.name_reach and k not in named and n not in named.values():
                named[k] = n
        for k, (face, count) in enumerate(faces):
            out.append(self._from_face(face, count, refs.get(named.get(k)), named.get(k)))
        refs = {n: r for n, r in refs.items() if n not in named.values()}
        # 2. what no level face explains (leaning, half hidden): patches, as before
        P, h = P[tree_free & ~tall], h[tree_free & ~tall]
        for idx in (self._patches(P[:, :2]) if len(P) else []):
            if len(idx) < self.min_points:
                continue
            xy, hz = P[idx, :2], h[idx]
            inside = [n for n, (p, _q, _b) in refs.items()
                      if float(np.min(np.linalg.norm(xy - p[:2], axis=1))) < self.ref_reach
                      or self._covers(p, _q, xy)]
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
        self.settle = 10  # width readings within 1 mm before a new hold is booked (> the twin's 7-step
        # and the arm's 0.3-0.4 s width refresh, so one held reading cannot look steady): see _holding
        self._camera_pos: np.ndarray | None = None
        self.base: dict[str, np.ndarray] = {}  # name -> where it last stood upright (its base for a lean)
        self._grasp_q: tuple[np.ndarray, np.ndarray] | None = None  # (hand, domino) orientation at the grasp

    def _reset_state(self) -> None:
        super()._reset_state()
        self._grasp_q = None
        self.base = {}
        self._widths: list[float] = []

    def _holding(self, obs) -> bool:
        """Closed on a domino's width OR its length, and (for a new grasp) the fingers have stopped
        there. The slow gripper passes through the bands on every close, also on nothing: booking a
        hold then lifted the record with the hand, and the skill went on grasping air 11-43 cm above
        the domino (camera twin, 2026-12-09). Closing below the band is a slip: the record is re-found
        on the next measurement.

        The length band: on the lab arm (fingers 17 mm apart at 0) a domino on its narrow side is
        pinched end to end, ~50.8 mm. With the width band only, real trial 12 (2026-12-11) carried
        domino_4 and stood it up while its record stayed at its start, and the skill went back to the
        empty spot four times."""
        w = 2 * float(self.inner.radius)
        length = 2 * float(self.inner.half_height)
        g = self._opening(obs)
        self._widths = (self._widths + [g])[-self.settle:]
        bands = [d for d in (w, length) if d - self.grip_margin < g < d + self.slack]
        if self.held is not None:
            d = getattr(self, "_hold_dim", w)
            self.empty = d - self.grip_margin
            return d - self.grip_margin < g < d + self.slack
        self.empty = w - self.grip_margin
        steady = len(self._widths) == self.settle and max(self._widths) - min(self._widths) < 0.001
        if bands and steady:
            self._hold_dim = bands[0]
            return True
        return False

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
        p, e = np.asarray(p, dtype=float), np.asarray(ee, dtype=float)[:3]  # ee may carry the hand's quaternion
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
            if n in self.booked:
                # booked where the hand let go, not measured: the first clear view replaces it, height and
                # pose too. Real trial 19 (2026-12-11): domino_4, relayed flat at a staging spot, kept its
                # booked centre 22 mm up (lying flat it is 8 mm) because lying records only took the
                # camera's angle; the skill closed on air above it twice. (Cans: TablePerception._apply.)
                self.pos[n], self.quat[n] = p, q
                self.booked.discard(n)
                self.events.append(f"perception:settled:{n}")
                continue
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
