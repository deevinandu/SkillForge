"""T7: pose estimation for several IDENTICAL upright cylinders (the lab's cans), on a real camera.

T6's `DepthEstimator` tells objects apart by colour (one hue per object name). The lab's cans
all look the same (red label, steel top), so that cannot work: every can would land in one
mask. This estimator segments by geometry instead, which the scene allows: the table is flat
and the cans are the only things standing on it.

1. Back-project every camera's depth into one world-frame cloud, inside a workspace box.
2. Fit the table plane to the low points (robustly) and measure every point's height above it.
   Heights come from this plane, not from world z, so a few mm of calibration error in z
   (measured: the table at z -9..0 mm through the 2026-11-27 calibration) does not reach the
   cans' heights. Reported z puts the table at 0, as the tasks do.
3. Per stack layer k (heights k*H .. (k+1)*H, H the can height), take the side-wall band of
   that layer and vote for can centres: each point votes for the centres one radius away
   (a circle Hough transform with the known radius). Peaks, suppressed within 1.5 radii,
   are the cans. Votes work with partial arcs and split cans that touch, which grouping by
   gaps cannot (cans in a 3-2-1 pyramid touch).
4. Each detection is refined with T6's `fit_cylinder` on its own points (top disc included).
5. Names: the cans are interchangeable, but a name must stay on one can. Each name is matched
   to the nearest detection to where it is expected: its previous estimate, or at the start
   of a trial the task's start pose for it (so the can placed at cyl_1's start is cyl_1).
   Names with nothing near take the remaining detections in a fixed order (layer, x, y).

6. Cans on their side (knocked over, `_lying`): object points no upright can explains, between
   one radius and one diameter above the table, grouped into connected patches; a patch about a
   can long and a can wide whose top is one diameter up is a lying can. Its axis is the patch's
   principal direction, its centre the middle of its extent along the axis and the top strip's
   line across it, at one radius up. Points near anything taller than a can (a wall) are left out.
   Tested on rendered sim frames only (knocked cans, the bordered task).

Upright cans tested on rendered sim frames of the cylinder pyramid task and on one real frame of
the six cans (2026-11-27).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from skillforge.contracts import Observation, TaskSpec
from skillforge.perception import CameraFrame, Estimate, backproject
from skillforge.perception.estimators import fit_cylinder, voxel_downsample, yaw_quat


@dataclass
class Detection:
    xy: np.ndarray  # world frame
    z: float  # centre height, table at 0
    layer: int
    votes: float
    n_points: int
    confidence: float
    lying: bool = False  # on its side (knocked over): `yaw` is its axis direction in the table plane
    yaw: float = 0.0  # radians: the axis is (cos yaw, sin yaw, 0) when lying


def detection_quat(d: Detection) -> np.ndarray:
    """Upright: identity (a cylinder's yaw is unobservable). Lying: object z along (cos yaw, sin yaw, 0),
    the convention of the sim's knock-over (qz(yaw + 90 deg) * qx(90 deg))."""
    if not d.lying:
        return yaw_quat(0.0)
    a = d.yaw + np.pi / 2
    qz = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
    qx = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qx
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@dataclass
class IdenticalCylinderEstimator:
    """`PoseEstimator` for the task's movable cylinders, which must all have the same size."""

    workspace: tuple[float, float, float, float] = (0.15, 0.85, -0.45, 0.45)  # x0, x1, y0, y1 (m)
    min_height: float = 0.012  # m above the table plane to count as object
    voxel: float = 0.003
    vote_cell: float = 0.002  # m, accumulator resolution
    ring_tol: float = 0.004  # m, a point "on" a circle
    min_votes: float = 40.0
    rel_votes: float = 0.25  # of the strongest peak in the same layer
    min_fit: float = 0.3  # cylinder-fit confidence a weak peak needs to count as a can
    hold_radius: float = 0.05  # m: a can this close to the tool point, fingers closed, is in the hand
    max_width: float = 0.08  # m: the gripper's full opening (set from the task in reset)
    max_match: float = 0.08  # m: farther than this from its previous estimate, a name is not re-assigned
    needs_frames: bool = True
    names: list[str] = field(default_factory=list)
    radius: float = 0.0
    half_height: float = 0.0
    _last: dict[str, np.ndarray] = field(default_factory=dict)
    _prior: dict[str, np.ndarray] = field(default_factory=dict)  # the task's start poses
    _held: dict[str, np.ndarray] = field(default_factory=dict)  # name -> pose minus tool point when grasped
    last_detections: list[Detection] = field(default_factory=list)
    last_table: tuple[float, float, float] | None = None  # plane z = c0 + c1 x + c2 y

    def reset(self, task: TaskSpec) -> None:
        cyl = [o for o in task.scene.objects if not o.fixed and o.shape == "cylinder"]
        if not cyl:
            raise ValueError("the task has no movable cylinders")
        sizes = {(round(o.size[0], 5), round(o.size[1], 5)) for o in cyl}
        if len(sizes) != 1:
            raise ValueError(f"identical cylinders expected, got sizes {sizes}")
        self.names = sorted(o.name for o in cyl)
        self.max_width = float(task.scene.robot.max_gripper_width)
        self.radius, self.half_height = float(cyl[0].size[0]), float(cyl[0].size[1])
        self._last = {}
        self._held = {}
        self._prior = {o.name: np.array(o.pose.pos, dtype=float) for o in cyl}

    # -- the pipeline --------------------------------------------------------

    def _cloud(self, frames: list[CameraFrame]) -> np.ndarray:
        parts = [backproject(f) for f in frames if f is not None]
        if not parts:
            return np.zeros((0, 3))
        P = np.concatenate(parts)
        x0, x1, y0, y1 = self.workspace
        keep = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > -0.1) & (P[:, 2] < 0.6)
        return voxel_downsample(P[keep], self.voxel)

    @staticmethod
    def table_plane(P: np.ndarray) -> tuple[float, float, float]:
        """z = c0 + c1 x + c2 y through the table: least squares on low points, trimmed 6 times."""
        low = P[P[:, 2] < np.percentile(P[:, 2], 60)] if len(P) else P
        if len(low) < 50:
            return (0.0, 0.0, 0.0)
        A = np.c_[np.ones(len(low)), low[:, :2]]
        keep = np.ones(len(low), bool)
        c = np.zeros(3)
        for _ in range(6):
            c, *_ = np.linalg.lstsq(A[keep], low[keep, 2], rcond=None)
            r = low[:, 2] - A @ c
            keep = np.abs(r) < max(3 * np.std(r[keep]), 0.002)
        return float(c[0]), float(c[1]), float(c[2])

    def _votes(self, xy: np.ndarray, origin: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Circle-Hough accumulator: each point votes for centres at the known radius from it."""
        acc = np.zeros(shape)
        angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = self.radius * np.c_[np.cos(angles), np.sin(angles)]
        for dr in (-self.ring_tol / 2, 0.0, self.ring_tol / 2):  # a thick ring tolerates noise
            c = (xy[:, None, :] + ring[None] * (1 + dr / self.radius)).reshape(-1, 2)
            ij = np.floor((c - origin) / self.vote_cell).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
            np.add.at(acc, (ij[ok, 0], ij[ok, 1]), 1.0)
        # smooth with a 5x5 box so a peak is a neighbourhood, not one lucky cell
        k = 2
        pad = np.pad(acc, k)
        cs = pad.cumsum(0).cumsum(1)
        cs = np.pad(cs, ((1, 0), (1, 0)))
        n = 2 * k + 1
        return (cs[n:, n:] - cs[:-n, n:] - cs[n:, :-n] + cs[:-n, :-n]) / (n * n)

    def detect(self, frames: list[CameraFrame]) -> list[Detection]:
        P = self._cloud(frames)
        if len(P) == 0:
            self.last_table, self.last_detections = None, []
            return []
        c = self.table_plane(P)
        self.last_table = c
        h = P[:, 2] - (c[0] + c[1] * P[:, 0] + c[2] * P[:, 1])
        obj, hobj = P[h > self.min_height], h[h > self.min_height]
        H = 2 * self.half_height
        out: list[Detection] = []
        for layer in range(int(np.ceil(hobj.max() / H)) if len(hobj) else 0):
            band = (hobj > layer * H + 0.25 * H) & (hobj < layer * H + 0.8 * H)  # side wall of this layer only
            if band.sum() < self.min_votes:
                continue
            xy = obj[band, :2]
            origin = xy.min(axis=0) - 2 * self.radius
            shape = tuple(np.ceil((xy.max(axis=0) + 2 * self.radius - origin) / self.vote_cell).astype(int) + 1)
            acc = self._votes(xy, origin, shape)
            peaks: list[tuple[np.ndarray, float]] = []
            # Two upright cans in one layer cannot be closer than a diameter, so suppress that far.
            # (At 1.5 radii, the vote ring around a strong can left ghost peaks ~1.8 radii out.)
            sup = int(np.ceil(1.95 * self.radius / self.vote_cell))
            work = acc.copy()
            top = work.max()
            while True:
                i, j = np.unravel_index(int(np.argmax(work)), work.shape)
                v = work[i, j]
                if v < max(self.min_votes / 25.0, self.rel_votes * top):  # box-smoothed: /25 per cell
                    break
                peaks.append((origin + (np.array([i, j]) + 0.5) * self.vote_cell, float(v)))
                work[max(i - sup, 0):i + sup + 1, max(j - sup, 0):j + sup + 1] = 0.0
            for centre, v in peaks:
                near = np.linalg.norm(obj[:, :2] - centre, axis=1) < 1.3 * self.radius
                in_layer = (hobj > layer * H - 0.01) & (hobj < (layer + 1) * H + 0.015)
                sel = near & in_layer
                # a can standing in this layer shows its top near (layer + 1) * H. On the table a lying can
                # reaches one diameter (0.6 H for these cans), so layer 0 needs 0.75 H: its top is in view.
                need = (0.75 if layer == 0 else 0.6) * H
                if sel.sum() < self.min_votes or hobj[sel].max() < layer * H + need:
                    continue  # not a can standing in this layer (a flat thing, a lying can, or noise)
                pts = np.c_[obj[sel, :2], hobj[sel] - layer * H]  # this can as if it stood on the table
                fit = fit_cylinder(pts, self.radius, self.half_height)
                if fit.confidence < self.min_fit and v < 0.5 * top:
                    continue  # weak votes AND no cylinder shape: a ghost of a neighbour's vote ring
                if abs(float(fit.pos[2]) - self.half_height) > 0.012:
                    # a standing can's centre is at half its height above its layer. A wall's face draws
                    # votes too, and fits with its centre ~1.6 cm up (bordered table, sim, 2026-11-29)
                    continue
                xy_c = fit.xy if fit.xy is not None and fit.xy_confidence >= 0.3 else centre
                if np.linalg.norm(xy_c - centre) > self.radius:  # a fit that wandered off its peak
                    xy_c = centre
                out.append(Detection(np.asarray(xy_c, float), float(fit.pos[2] + layer * H), layer, v,
                                     int(sel.sum()), float(fit.confidence)))
        out += self._lying(obj, hobj, out)
        self.last_detections = out
        return out

    def _lying(self, obj: np.ndarray, hobj: np.ndarray, upright: list[Detection]) -> list[Detection]:
        r = self.radius
        D = 2 * r
        tall = hobj > D + 0.010
        band = (hobj > r) & (hobj <= D + 0.010)
        keep = band.copy()
        for d in upright:  # points of standing cans are theirs
            keep &= np.linalg.norm(obj[:, :2] - d.xy, axis=1) > 1.3 * r
        if tall.any():  # near something taller than a can (a wall): not a can's
            cell = 0.02
            tk = {tuple(c) for c in np.floor(obj[tall, :2] / cell).astype(int)}
            near = np.array([any((i + a, j + b) in tk for a in (-1, 0, 1) for b in (-1, 0, 1))
                             for i, j in np.floor(obj[:, :2] / cell).astype(int)])
            keep &= ~near
        P, h = obj[keep], hobj[keep]
        if len(P) < 30:
            return []
        cell = 0.01
        ij = np.floor(P[:, :2] / cell).astype(int)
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
            idx = np.array(comp)
            if len(idx) < 30:
                continue
            xy, hz = P[idx, :2], h[idx]
            mu = xy.mean(axis=0)
            w, v = np.linalg.eigh(np.cov((xy - mu).T))
            axis = v[:, 1]
            along, across = (xy - mu) @ axis, (xy - mu) @ v[:, 0]
            lo, hi = np.percentile(along, [3, 97])
            length, width = hi - lo, float(np.ptp(np.percentile(across, [3, 97])))
            top = hz > D - 0.008
            if not (0.045 < length < 0.12 and width < 0.07 and top.sum() >= 10 and abs(hz.max() - D) < 0.012):
                continue
            centre = mu + axis * (lo + hi) / 2 + v[:, 0] * float(np.mean(across[top]))
            conf = float(np.clip(1.0 - abs(length - 2 * self.half_height) / (2 * self.half_height), 0.0, 1.0))
            out.append(Detection(centre, r, 0, float(len(idx)), int(len(idx)), conf, lying=True,
                                 yaw=float(np.arctan2(axis[1], axis[0]))))
        return out

    # -- PoseEstimator ---------------------------------------------------------

    def held_names(self, obs: Observation | None) -> set[str]:
        """Names of cans that are in the closed gripper: last estimated within `hold_radius` of the
        tool point while the fingers are closed on something. Their camera estimate is withheld:
        this estimator models cans resting on the table or on cans, so for a can lifted in the hand
        its height stops rising (the hand hides the top) and drifts below the hand. On the arm
        (2026-11-27, trial 5) that drift passed the skill's 3 cm lost-grasp threshold 2.6 cm into
        the lift and it let go, twice. `PerceivedEnv` moves an unseen held object with the hand."""
        if obs is None or not self._last:
            return set()
        w = float(obs.gripper_width)
        ee = np.asarray(obs.ee_pos, dtype=float)
        if not (0.004 < w < 0.92 * self.max_width):
            self._held = {}  # fingers open (or shut on nothing): whatever was held is where the hand left it
            return set()
        # A held can stays held while the fingers stay closed, and its last pose moves with the hand.
        # (Deciding "held" afresh from a pose frozen at the pick spot lost the can once the hand had
        # carried it 5 cm, and its name then attached to a stray detection at the old spot: the
        # skill saw a slip and let go mid-carry. Twin, lagged half-size estimates, 2026-11-27.)
        for n, off in self._held.items():
            self._last[n] = ee + off
        for n, p in self._last.items():
            if n not in self._held and np.linalg.norm(p - ee) < self.hold_radius:
                self._held[n] = p - ee
        return set(self._held)

    def estimate(self, frames: list[CameraFrame], obs: Observation | None = None) -> dict[str, Estimate]:
        held = self.held_names(obs)
        dets = self.detect(frames)
        if held and obs is not None:  # the held can's (and the hand's) points: nobody else's detection
            ee = np.asarray(obs.ee_pos, dtype=float)
            dets = [d for d in dets if np.linalg.norm(d.xy - ee[:2]) > self.radius]
        pos = [np.array([d.xy[0], d.xy[1], d.z]) for d in dets]
        # Where each name is expected: its last estimate once seen, else the task's start pose,
        # so the can an operator puts at cyl_1's start is the one called cyl_1.
        expect = {n: self._last.get(n, self._prior.get(n)) for n in self.names}
        pairs = sorted((float(np.linalg.norm(pos[k] - expect[n])), n, k)
                       for n in self.names if expect[n] is not None and n not in held for k in range(len(dets)))
        assigned: dict[str, int] = {}
        used: set[int] = set()
        for d, n, k in pairs:
            if n in assigned or k in used or d > self.max_match:
                continue
            assigned[n] = k
            used.add(k)
        # Names never seen yet take what is left, in a fixed order (layer, x, y). A name that was
        # seen and is now lost stays unfound rather than jumping to some other can.
        free = sorted((k for k in range(len(dets)) if k not in used),
                      key=lambda k: (dets[k].layer, round(dets[k].xy[0], 2), dets[k].xy[1]))
        for n in self.names:
            if n not in assigned and n not in self._last and n not in held and free:
                assigned[n] = free.pop(0)
        out = {}
        for n in self.names:
            k = assigned.get(n)
            if k is None or n in held:
                out[n] = Estimate(np.zeros(3), yaw_quat(0.0), found=False)
                continue
            d = dets[k]
            self._last[n] = pos[k]
            out[n] = Estimate(pos[k].copy(), detection_quat(d), True, confidence=d.confidence, n_points=d.n_points,
                              xy=d.xy.copy(), xy_confidence=d.confidence)
        return out
