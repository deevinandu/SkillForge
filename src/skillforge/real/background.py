"""T7: run a slow pose estimator in a background thread, so a control step never waits for it.

On the arm (2026-11-27, third pyramid trial) the can estimator took ~270 ms inside every 50 ms
control step. Steps ran at ~4 Hz, RealEnv's watchdog fired on each, and the commanded tool point
went back and forth by ~6 mm a step: the arm jerked. `BackgroundEstimator` wraps the estimator:

- `needs_frames` is False, so `PerceivedEnv` does not capture in the step; this thread captures;
- after `reset(task)`, the FIRST `estimate()` runs synchronously (a trial starts from a real,
  current measurement); the second starts the thread, and from then on calls return the newest
  finished result at once;
- an estimate is one capture-plus-estimate old when it is handed over. For an object that was
  in the hand when its frame was captured (within `hold_radius` of the tool point then), the
  estimate is shifted by how far the hand has moved since, so a carried object does not appear
  to lag behind the fingers. Objects on the table are not shifted.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from skillforge.contracts import Observation, TaskSpec
from skillforge.perception import Estimate
from skillforge.perception.estimators import yaw_quat


class BackgroundEstimator:
    needs_frames = False

    def __init__(self, estimator, frames, camera: str, hold_radius: float = 0.05, decimate: int = 1):
        """decimate: in the background thread, use every `decimate`-th pixel (2: a quarter of the
        points, ~3x faster). The first, synchronous estimate after a reset always uses full frames."""
        self.inner, self.frames, self.camera, self.hold_radius = estimator, frames, camera, hold_radius
        self.decimate = max(1, int(decimate))
        self.min_confidence = getattr(estimator, "min_confidence", 0.0)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._latest: dict[str, Estimate] | None = None
        self._ee_at_capture: np.ndarray | None = None
        self._ee_now: np.ndarray | None = None
        self._obs_now: Observation | None = None
        self.n_results = 0
        self.last_duration = 0.0
        self._calls = 0

    # -- PoseEstimator -------------------------------------------------------

    def reset(self, task: TaskSpec) -> None:
        self.close()
        self.inner.reset(task)
        with self._lock:
            self._latest, self._ee_at_capture = None, None
        self.n_results = 0
        self._calls = 0

    def estimate(self, frames, obs: Observation | None = None) -> dict[str, Estimate]:
        if obs is not None:
            with self._lock:
                self._ee_now = np.asarray(obs.ee_pos, dtype=float).copy()
                self._obs_now = obs
        self._calls += 1
        if self._calls == 1:
            self._once()  # first call after reset: a direct, current measurement
        elif self._thread is None:
            # From the second call on, a trial is running: estimate in the background. (A placement
            # check resets before each single measurement, so it never starts the thread and never
            # competes for the camera with the placement preview.)
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        with self._lock:
            latest, ee0, ee1 = self._latest, self._ee_at_capture, self._ee_now
        if latest is None:
            return {}
        if ee0 is None or ee1 is None:
            return latest
        moved = ee1 - ee0
        out = {}
        for n, e in latest.items():
            if e.found and np.linalg.norm(e.pos - ee0) < self.hold_radius:
                out[n] = Estimate(e.pos + moved, e.quat, e.found, e.confidence, e.n_points,
                                  None if e.xy is None else e.xy + moved[:2], e.xy_confidence)
            else:
                out[n] = e
        return out

    # -- the thread --------------------------------------------------------------

    def _once(self, decimate: int = 1) -> None:
        with self._lock:
            ee = None if self._ee_now is None else self._ee_now.copy()
            obs = self._obs_now  # the robot as of this frame: the estimator needs the hand and gripper
        t0 = time.monotonic()
        frame = self.frames.capture(self.camera)
        if frame is None:
            return
        if decimate > 1:
            frame = _decimated(frame, decimate)
        result = self.inner.estimate([frame], obs)
        self.last_duration = time.monotonic() - t0
        with self._lock:
            self._latest, self._ee_at_capture = result, ee
        self.n_results += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._once(self.decimate)
            except Exception as e:  # keep the last good estimate; say why
                print(f"(background estimator: {type(e).__name__}: {e})")
                self._stop.wait(0.2)

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None


def _decimated(frame, k: int):
    """Every k-th pixel of a CameraFrame, with intrinsics to match (pixel centres preserved)."""
    from skillforge.perception import CameraFrame

    K = np.array(frame.K, dtype=float, copy=True)
    K[0, 0] /= k
    K[1, 1] /= k
    K[0, 2] = (K[0, 2] + 0.5) / k - 0.5
    K[1, 2] = (K[1, 2] + 0.5) / k - 0.5
    return CameraFrame(rgb=frame.rgb[::k, ::k], depth=np.ascontiguousarray(frame.depth[::k, ::k]), K=K,
                       T_world_cam=frame.T_world_cam, t=frame.t, name=frame.name)


def _quat_of(d) -> np.ndarray:
    from .cans import detection_quat

    return detection_quat(d) if hasattr(d, "lying") else yaw_quat(0.0)


def _lying(q) -> bool:
    """Is the object's axis (its z) closer to horizontal than vertical? None: unknown -> upright."""
    if q is None:
        return False
    w, x, y, z = (float(v) for v in q)
    return abs(1 - 2 * (x * x + y * y)) < 0.5  # R[2, 2], the axis' vertical component


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _segment_hits_box(a, b, half) -> bool:
    """Does the segment a-b pass through the axis-aligned box |x| <= half (slab test)?"""
    a, b, half = (np.asarray(v, dtype=float) for v in (a, b, half))
    d = b - a
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(a[i]) > half[i]:
                return False
            continue
        u, v = (-half[i] - a[i]) / d[i], (half[i] - a[i]) / d[i]
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
        if t0 > t1:
            return False
    return True

class TablePerception:
    """Bookkeeping for precision, the camera for change: what the lab uses for the can tasks.

    - At the start of a trial the table is measured (synchronously).
    - Bookkeeping then carries the scene precisely: a can in the hand (fingers closed to about a
      can's width) moves with the hand; a released can stays where the hand left it; the rest stay.
    - Whenever the camera's view is clear (fingers open, the tool point above `clear_z`), the table
      is measured again, in a background thread (`sync=False`) at most every `period` s, at once
      after a release or a slip. A can the camera finds more than `moved` from its record has
      really moved (it fell, or was knocked): its record jumps to the camera's. Smaller differences
      are camera noise next to a precise record and are ignored: a placement is judged against a
      +-8 mm spot, and the camera's error on a half-hidden stacked can reaches ~1 cm.
    - A slip: the fingers collapse (below `empty`) while holding a can. Its record is marked
      dropped and a measurement is due as soon as the view clears; then the skill's own recovery
      ("re-grasp from wherever the object ended up") has the real position.
    A measurement whose frame was captured before a grasp, release or slip is discarded.
    - The held can's offset is taken at the grasp: from the LOWEST hand position of the last
      `grasp_window` steps, not where the hand is when the width reading first says "closed on a
      can". On the arm that reading came 6-10 steps after the grip, with the lift already 21-22 mm
      up, so every can was booked ~2 cm low and released ~2 cm above its spot (trial 10,
      2026-11-28 17:20).
    - A can the arm hides is unknown, not moved: a measurement does not move the record of a can
      within `shadow` of the arm's line from the base to the hand when its frame was captured
      (ASPIRE's rule). On the arm, can 6 hidden by the arm was taken to have moved to a ghost
      outside the workspace (trial 10). A can that slipped still moves at once.

    Why not live estimates: on the arm and twin (2026-11-27) the hand hides the can it holds; the
    estimator reported a lifted can as not rising and the skill let go mid-lift (trial 5).
    """

    needs_frames = False

    def __init__(self, estimator, frames, camera: str, *, hold_radius: float = 0.05, empty: float = 0.004,
                 slack: float = 0.005, clear_z: float = 0.20, moved: float = 0.025, period: float = 1.0,
                 sync: bool = False, remeasure: bool = True, clock=time.monotonic,
                 shadow: float = 0.15, base_xy=(0.0, 0.0), grasp_window: int = 40, pad_gap: float = 0.0):
        self.inner, self.frames, self.camera = estimator, frames, camera
        # pad_gap: metres between the fingertip pads when the gripper reads 0 (the lab arm's fingers sit
        # 17 mm apart fully closed: lab_twin.BASHFUL_PAD_GAP). Every hold check uses the pads' opening,
        # reading + pad_gap; `empty` is the opening at which the fingers count as closed on nothing.
        self.pad_gap = float(pad_gap)
        self.hold_radius, self.empty, self.slack = hold_radius, empty + self.pad_gap, slack
        self.clear_z, self.moved, self.period, self.sync, self.remeasure = clear_z, moved, period, sync, remeasure
        self.clock = clock
        self.shadow, self.base_xy, self.grasp_window = shadow, np.asarray(base_xy, dtype=float), grasp_window
        self.min_confidence = 0.0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.events: list[str] = []
        self._reset_state()

    def _reset_state(self) -> None:
        self.pos: dict[str, np.ndarray] = {}
        self.quat: dict[str, np.ndarray] = {}  # last measured orientation (upright, or lying with its axis)
        self.held: str | None = None
        self.dropped: set[str] = set()
        self.offset = np.zeros(3)
        self.version = 0  # bumps on every grasp, release and slip
        self.due = False
        self.last_measure = -1e9
        self.n_measures = 0
        self._pending: tuple | None = None  # (version at capture, detections, hand at capture)
        self._ee_hist: deque = deque(maxlen=self.grasp_window)  # recent hand positions
        self._width_hist: deque = deque(maxlen=self.grasp_window)  # recent finger widths: see _grasped
        self._held_steps = 0  # steps since the current hold was booked
        self._candidate: dict[str, np.ndarray] = {}  # name -> a far detection seen once (confirm next time)
        # records booked where the hand let go, not yet measured: the next clear view replaces them
        # with the camera's measurement (see _apply)
        self.booked: set[str] = set()
        self._cam_pos: np.ndarray | None = None  # the camera's position, from the last frame's calibration

    def reset(self, task: TaskSpec) -> None:
        self.close()
        self.inner.reset(task)
        self._reset_state()

    # -- the camera ------------------------------------------------------------

    def _detect(self, obs):
        frame = self.frames.capture(self.camera)
        if frame is None:
            return None
        self._cam_pos = np.asarray(frame.T_world_cam, dtype=float)[:3, 3].copy()
        dets = self.inner.detect([frame])
        return self._supported(dets)

    def _supported(self, dets) -> list:
        """Detections that could be cans: on the table (layer 0), or resting on something one layer
        down (detected now, or on record). The arm in view makes floating 'cans' in upper layers
        (twin, 2026-11-27: a record jumped to one at 17 cm with nothing under it)."""
        r = float(getattr(self.inner, "radius", 0.0) or 0.0)
        H = 2 * float(getattr(self.inner, "half_height", 0.0) or 0.0)
        reach = 2 * r * 1.25  # a can on a 3-2-1 pyramid straddles two below it: centres ~1.15 diameters apart
        # support: what the camera sees now, and records of cans that are where we think they are
        # (not the one in the hand, not one that slipped: its record is where the hand was)
        below = [np.r_[d.xy, d.z] for d in dets] + [p for n, p in self.pos.items() if n not in self.dropped and n != self.held]
        out = []
        for d in dets:
            p = np.array([d.xy[0], d.xy[1], d.z])
            if d.layer == 0 or any(abs(q[2] - (p[2] - H)) < 0.4 * H and np.linalg.norm(q[:2] - p[:2]) < reach for q in below):
                out.append(np.r_[p, _quat_of(d)])  # position, then orientation (w, x, y, z)
        return out

    def _initial(self, obs) -> None:
        frame = self.frames.capture(self.camera)
        if frame is None:
            return
        est = self.inner.estimate([frame], obs)  # names from the task's start poses
        self.pos = {n: e.pos.copy() for n, e in est.items() if e.found}
        self.quat = {n: np.asarray(e.quat, float).copy() for n, e in est.items() if e.found}
        self.last_measure = self.clock()
        self.n_measures += 1

    def _measure_async(self, version: int, obs, ee=None) -> None:
        try:
            dets = self._detect(obs)
        except Exception as e:  # keep the record; say why
            print(f"(table perception: {type(e).__name__}: {e})")
            dets = None
        with self._lock:
            if dets is not None:
                self._pending = (version, dets, ee)

    def _shadowed(self, p, ee) -> bool:
        """Is `p` within `shadow` (in x/y) of the arm's line from the base to the hand at `ee`?"""
        if ee is None:
            return False
        a, b, q = self.base_xy, np.asarray(ee, dtype=float)[:2], np.asarray(p, dtype=float)[:2]
        ab = b - a
        t = float(np.clip(np.dot(q - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
        return float(np.linalg.norm(q - (a + t * ab))) < self.shadow

    # The Franka Hand as a box in the hand frame (z from the flange to the fingertips, y the fingers'
    # travel axis): 204 mm across the fingers, 63 mm deep, from the flange to the tool point (the TCP
    # offset, 103.4 mm). Its datasheet size plus 10 mm all round.
    HAND_HALF = np.array([0.0315, 0.102, 0.0517]) + 0.010
    HAND_CENTRE_Z = -0.0517  # metres along the hand's z from the tool point to the box centre (toward the flange)

    def _hand_over(self, p, ee) -> bool:
        """Does the camera's line of sight to the top of the can at `p` pass through the hand? A released
        can is measured only in clear view. `ee`: the hand's position, then its quaternion (w, x, y, z).
        The base-to-hand `_shadowed` test is too wide for this: with the hand above `clear_z` the arm's
        line passes over the whole pyramid (twin: no released can was ever measured). Without the
        camera's position or the hand's orientation, fall back to `_shadowed`."""
        if ee is None:
            return False
        ee = np.asarray(ee, dtype=float)
        if self._cam_pos is None or ee.size < 7:
            return self._shadowed(p, ee)
        q = np.asarray(p, dtype=float).copy()
        q[2] += float(getattr(self.inner, "half_height", 0.0) or 0.0)  # the can's top, what the camera sees
        R = _quat_mat(ee[3:7])
        centre = ee[:3] + R[:, 2] * self.HAND_CENTRE_Z
        a, b = R.T @ (self._cam_pos - centre), R.T @ (q - centre)  # the sight line in the hand's frame
        return _segment_hits_box(a, b, self.HAND_HALF)

    def _apply(self, dets: list, ee=None) -> None:
        """Change detection: move a record only if the camera finds that can far from it.
        `ee`: the hand when the frame was captured; cans under the arm then are not moved."""
        names = [n for n in self.pos if n != self.held]
        free = list(range(len(dets)))
        pairs = sorted((float(np.linalg.norm(dets[k][:3] - self.pos[n])), n, k) for n in names for k in free)
        matched: dict[str, int] = {}
        for d, n, k in pairs:  # 1) each record to the nearest detection within `moved`: it has not moved
            if n in matched or k not in free or d > self.moved:
                continue
            matched[n] = k
            free.remove(k)
            if n in self.booked and not self._hand_over(self.pos[n], ee):
                # a can booked where the hand let go: it settles a few mm from there (released above its
                # spot, it drops onto the can or table below). Measure it once, in clear view. Kept as
                # booked, can trial 4 (2026-12-10) built the pyramid but its records sat 5-10 mm above the
                # spots and the auto check called it a failure.
                self.pos[n], self.quat[n] = dets[k][:3].copy(), dets[k][3:].copy()
                self.booked.discard(n)
                self.events.append(f"perception:settled:{n}")
            elif _lying(dets[k][3:]) != _lying(self.quat.get(n)):  # tipped over (or stood up) in place: real
                self.pos[n], self.quat[n] = dets[k][:3].copy(), dets[k][3:].copy()
                self.events.append(f"perception:tipped:{n}")
            elif _lying(dets[k][3:]):  # a lying can's axis is measured, not booked: keep the latest
                self.quat[n] = dets[k][3:].copy()
        # 2) the rest to what is left, nearest first. A missing detection usually means hidden (by the
        # arm), not moved: only a can that slipped moves at once; any other needs the same new
        # detection in two measurements in a row (twin, 2026-11-27: a hidden can's record jumped to a
        # ghost for one measurement).
        moved_names = [n for n in names if n not in matched
                       and (n in self.dropped or not self._shadowed(self.pos[n], ee))]
        pairs = sorted((float(np.linalg.norm(dets[k][:3] - self.pos[n])), n, k) for n in moved_names for k in free)
        candidates: dict[str, np.ndarray] = {}
        for _d, n, k in pairs:
            if n in matched or k not in free:
                continue
            matched[n] = k
            free.remove(k)
            prev = self._candidate.get(n)
            if n in self.dropped or (prev is not None and np.linalg.norm(prev[:3] - dets[k][:3]) < 0.02):
                self.pos[n], self.quat[n] = dets[k][:3].copy(), dets[k][3:].copy()
                self.dropped.discard(n)
                self.events.append(f"perception:moved:{n}")
            else:
                candidates[n] = dets[k].copy()
        # a can under the arm keeps any earlier sighting, to confirm once it is in view again
        self._candidate = {**{n: p for n, p in self._candidate.items()
                              if n not in matched and n in names and n not in moved_names}, **candidates}

    # -- PoseEstimator ---------------------------------------------------------------

    def _grasped(self) -> bool:
        """A NEW hold needs fingers that CAME DOWN (5 mm within the window) and are not opening.
        The slow gripper passes through the holding band when it opens after a release: that booked
        the can just let go, which then rode up with the hand, and the skill went back to grasp it
        in the air (camera twin, new lab arm, 2026-12-09: 0/20 runs)."""
        w = self._width_hist
        return len(w) >= 2 and max(w) - w[-1] >= 0.005 and w[-1] <= w[-2] + 0.0005

    def _opening(self, obs) -> float:
        """The pads' opening: the gripper's reading plus the gap they keep when it reads 0."""
        return float(obs.gripper_width) + self.pad_gap

    def _holding(self, obs) -> bool:
        d = 2 * float(getattr(self.inner, "radius", 0.0) or 0.0)
        return d > 0 and self.empty < self._opening(obs) < d + self.slack

    def estimate(self, frames, obs: Observation | None = None) -> dict[str, Estimate]:
        if not self.pos:
            self._initial(obs)
        if obs is not None and self.pos:
            ee = np.asarray(obs.ee_pos, dtype=float)
            self._ee_hist.append(ee.copy())
            self._width_hist.append(self._opening(obs))
            holding = self._holding(obs)
            if holding and self.held is None and self._grasped():  # just closed on something: the nearest can within reach
                at = min(self._ee_hist, key=lambda e: float(e[2]))  # the hand at the grasp (see the docstring)
                n, p = min(self.pos.items(), key=lambda kv: float(np.linalg.norm(kv[1] - at)))
                if np.linalg.norm(p - at) < self.hold_radius:
                    self.held, self.offset = n, p - at
                    self.booked.discard(n)
                    self.version += 1
            elif not holding and self.held is not None:
                if self._opening(obs) <= self.empty:  # collapsed: it slipped out
                    self.dropped.add(self.held)
                    self.events.append(f"perception:slip:{self.held}")
                else:  # let go: it stays where the hand was lowest, not where the width reading said so
                    # (the slow opening reads 'holding' for 1-2 s; the hand had lifted the record 5.6 cm
                    # by then and the skill went back to grasp the can in the air: camera twin, new
                    # lab arm, 2026-12-09)
                    since = list(self._ee_hist)[-max(1, min(self._held_steps, len(self._ee_hist))):]
                    at = min(since, key=lambda e: float(e[2]))  # since the grasp only
                    self.pos[self.held] = at + self.offset
                    self.booked.add(self.held)  # until the camera measures it in clear view
                self.held = None
                self.version += 1
                self.due = True
            self._held_steps = self._held_steps + 1 if self.held is not None else 0
            if self.held is not None:
                self.pos[self.held] = ee + self.offset
            # apply a finished measurement, unless the scene changed since its frame
            with self._lock:
                pending, self._pending = self._pending, None
            if pending is not None and pending[0] == self.version and self.held is None:
                self._apply(pending[1], pending[2] if len(pending) > 2 else None)
            # start one when the view is clear
            clear = self.held is None and ee[2] > self.clear_z
            now = self.clock()
            if self.remeasure and clear and (self.due or now - self.last_measure > self.period):
                if self.sync:
                    dets = self._detect(obs)  # already filtered to supported detections
                    if dets is not None:
                        self._apply(dets, np.r_[ee, np.asarray(obs.ee_quat, dtype=float)])
                    self.last_measure, self.due = now, False
                    self.n_measures += 1
                elif self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._measure_async, args=(self.version, obs, np.r_[ee, np.asarray(obs.ee_quat, dtype=float)]),
                                                    daemon=True)
                    self._thread.start()
                    self.last_measure, self.due = now, False
                    self.n_measures += 1
        return {n: Estimate(p.copy(), self.quat.get(n, yaw_quat(0.0)).copy(), True, confidence=1.0, n_points=0)
                for n, p in self.pos.items()}

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class MeasureOnce(TablePerception):
    """`TablePerception` that never re-measures (the table is measured at the start only)."""

    def __init__(self, estimator, frames, camera: str, **kw):
        super().__init__(estimator, frames, camera, remeasure=False, **kw)
