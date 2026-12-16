"""Success predicates, shared by every env so 'success' means the same thing everywhere."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skillforge.contracts import (
    ColorInRegion,
    ObjectHung,
    ObjectInRegion,
    ObjectLifted,
    ObjectOnObject,
    ObjectSpec,
    ObjectToppled,
    TaskSpec,
    success_conditions,
)

from .mug import handle_threaded


def resting_half_height(o: ObjectSpec) -> float:
    """Centre height above a flat surface the object rests on upright (mesh: 0, unknown)."""
    if o.shape == "box":
        return float(o.size[2])
    if o.shape == "cylinder":
        return float(o.size[1])
    if o.shape == "sphere":
        return float(o.size[0])
    if o.shape == "mug":
        return float(o.size[1])
    return 0.0


def footprint_radius(o: ObjectSpec) -> float:
    """Radius of a disc that fits inside the object's top face at ANY yaw (box: the inscribed
    circle, which is conservative at the corners; positions alone do not give the yaw)."""
    if o.shape == "box":
        return float(min(o.size[0], o.size[1]))
    if o.shape == "cylinder":
        return float(o.size[0])
    return 0.0  # a sphere or mesh is not a support


def up_axis(quat: np.ndarray) -> np.ndarray:
    """The body's own z axis in world frame, from a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tilt_of(quat: np.ndarray) -> float:
    """Angle in [0, pi] between the body's z axis and world up (0 = upright)."""
    return float(np.arccos(np.clip(up_axis(quat)[2], -1.0, 1.0)))


STOOD_TILT = 0.15  # radians: "upright again" for object_toppled(restood=True)


def end_tilt(quat: np.ndarray) -> float:
    """Angle in [0, pi/2] between world up and the body's z axis taken either way: a domino stood
    on either end is upright (0). Its two ends are identical, so neither the camera nor the real
    arm can tell which one is the body's +z."""
    t = tilt_of(quat)
    return min(t, float(np.pi) - t)


class RestandTracker:
    """For `object_toppled` leaves with `restood`: which objects have fallen (tilt >= the leaf's
    min_tilt) and afterwards stood upright again (tilt <= STOOD_TILT), on either end (`end_tilt`).
    `up[obj]` is +1 if it last stood with its body z up, -1 if on its other end; `toppled` reads
    the fall direction from that end. Envs call `update` with TRUE orientations every step; it
    returns 'fell:<obj>' / 'restood:<obj>' events, once each."""

    def __init__(self, task: TaskSpec):
        self.leaves = {c.object: c for c in success_conditions(task.success)
                       if isinstance(c, ObjectToppled) and c.restood}
        self.fell: set[str] = set()
        self.restood: set[str] = set()
        self.up: dict[str, float] = {}

    def update(self, quats: dict[str, np.ndarray]) -> list[str]:
        out = []
        for name, leaf in self.leaves.items():
            t = end_tilt(quats[name])
            if name not in self.fell and t >= leaf.min_tilt:
                self.fell.add(name)
                out.append(f"fell:{name}")
            elif name in self.fell and t <= STOOD_TILT:
                self.up[name] = 1.0 if up_axis(quats[name])[2] >= 0 else -1.0
                if name not in self.restood:
                    self.restood.add(name)
                    out.append(f"restood:{name}")
        return out


class SetupTracker:
    """For `object_toppled` leaves with `from_region`: which objects are falling (or lie) from a
    fall that began after the latest "set up" step, i.e. a step at which every such object stood
    upright (tilt <= STOOD_TILT) with its centre inside its own `from_region`, none touched by the
    gripper. Envs call `update` with TRUE poses every step; it returns 'set_up' each time the row
    becomes fully set up. `after_setup`: the objects whose current fall counts."""

    def __init__(self, task: TaskSpec):
        self.task = task
        self.leaves = {c.object: c for c in success_conditions(task.success)
                       if isinstance(c, ObjectToppled) and c.from_region is not None}
        self.step = 0
        self.last_setup: int | None = None
        self.fall_start: dict[str, int] = {}
        self._was_set_up = False

    def update(self, pos: dict[str, np.ndarray], quats: dict[str, np.ndarray],
               touched: set[str] | frozenset[str] = frozenset()) -> list[str]:
        if not self.leaves:
            return []
        self.step += 1
        out = []
        tilts = {n: end_tilt(quats[n]) for n in self.leaves}  # a domino stands on either end
        for n, t in tilts.items():
            if t > STOOD_TILT:
                self.fall_start.setdefault(n, self.step)
            else:
                self.fall_start.pop(n, None)
        set_up = all(t <= STOOD_TILT and n not in touched and _in_region(self.task, self.leaves[n].from_region, pos[n])
                     for n, t in tilts.items())
        if set_up:
            self.last_setup = self.step
            if not self._was_set_up:
                out.append("set_up")
        self._was_set_up = set_up
        return out

    @property
    def after_setup(self) -> set[str]:
        if self.last_setup is None:
            return set()
        return {n for n, k in self.fall_start.items() if k > self.last_setup}


def toppled(s: ObjectToppled, task: TaskSpec, pos: np.ndarray, quat: np.ndarray,
            restood: set[str] | None = None, after_setup: set[str] | None = None,
            restood_up: dict[str, float] | None = None) -> bool:
    """The `object_toppled` leaf on one object's TRUE pose (and, with `restood` / `from_region`,
    its history). With `restood`, the tilt and fall direction are those of the end that was up
    when it was restood (`restood_up`, from `RestandTracker.up`; without it, the end that is up
    now)."""
    if s.from_region is not None:
        if after_setup is None:
            raise ValueError("object_toppled(from_region=...) needs the env's SetupTracker: pass after_setup= to is_success")
        if s.object not in after_setup:
            return False
    if s.restood:
        if restood is None:
            raise ValueError("object_toppled(restood=True) needs the env's restood set: pass restood= to is_success")
        if s.object not in restood:
            return False
    z = up_axis(quat)
    if s.restood:
        sign = (restood_up or {}).get(s.object)
        z = z * (sign if sign is not None else (1.0 if z[2] >= 0 else -1.0))
    if float(np.arccos(np.clip(z[2], -1.0, 1.0))) < s.min_tilt:
        return False
    if s.direction is not None:
        h = z[:2]
        if float(np.linalg.norm(h)) < 1e-9:  # upside down: no direction (cannot pass min_tilt < pi anyway)
            return False
        d = np.asarray(s.direction, dtype=float)
        cos = float(np.dot(h, d) / (np.linalg.norm(h) * np.linalg.norm(d)))
        if float(np.arccos(np.clip(cos, -1.0, 1.0))) > s.dir_tol:
            return False
    return s.region is None or _in_region(task, s.region, pos)


def _in_region(task: TaskSpec, region: str, p: np.ndarray) -> bool:
    r = task.scene.region(region)
    return bool(np.all(np.abs(p - np.asarray(r.center)) <= np.asarray(r.half_extents)))


@dataclass
class ContactState:
    """What only a physics env knows, for success kinds that need more than positions.

    quats: object name -> (w, x, y, z); touching: object name -> names of what it touches (other
    object names, "robot", "table"); speeds: object name -> linear speed of its centre, m/s."""

    quats: dict[str, np.ndarray]
    touching: dict[str, set[str]]
    speeds: dict[str, float]


def _hung(task: TaskSpec, s: ObjectHung, pos: dict[str, np.ndarray], cs: ContactState | None) -> bool:
    if cs is None:
        raise ValueError("object_hung needs contact state (quats, contacts, speeds): only a physics env can judge it")
    fixed = {o.name for o in task.scene.objects if o.fixed}
    if not cs.touching.get(s.object) or not cs.touching[s.object] <= fixed:
        return False  # resting on nothing (falling), or touching the robot, the table or a loose object
    if cs.speeds[s.object] > s.max_speed:
        return False
    mug, peg = task.scene.object(s.object), task.scene.object(s.support)
    return handle_threaded(mug, pos[s.object], cs.quats[s.object], peg, pos[s.support], cs.quats[s.support])


def hold_steps(task: TaskSpec) -> int:
    """Consecutive control steps the instantaneous condition must hold before it counts as success:
    1 for most kinds, `hold_s` worth of steps for object_hung."""
    n = [round(c.hold_s * task.control_hz) for c in success_conditions(task.success) if isinstance(c, ObjectHung)]
    return max([1, *n])


def _leaf(
    task: TaskSpec,
    s,
    pos: dict[str, np.ndarray],
    start: dict[str, np.ndarray],
    colors: dict[str, str],
    quats: dict[str, np.ndarray] | None,
    restood: set[str] | None = None,
    cs: ContactState | None = None,
    after_setup: set[str] | None = None,
    restood_up: dict[str, float] | None = None,
) -> bool:
    if isinstance(s, ObjectHung):
        return _hung(task, s, pos, cs)
    if isinstance(s, ColorInRegion):
        return all(_in_region(task, s.region, pos[n]) for n, c in colors.items() if c == s.color)
    p = pos[s.object]
    if isinstance(s, ObjectToppled):
        if quats is None:
            raise ValueError("object_toppled needs true object orientations: pass quats= to is_success")
        return toppled(s, task, p, quats[s.object], restood, after_setup, restood_up)
    if isinstance(s, ObjectInRegion):
        r = task.scene.region(s.region)
        return bool(np.all(np.abs(p - np.asarray(r.center)) <= np.asarray(r.half_extents)))
    if isinstance(s, ObjectLifted):
        return bool(p[2] - start[s.object][2] >= s.min_height)
    if isinstance(s, ObjectOnObject):
        top, sup = task.scene.object(s.object), task.scene.object(s.support)
        q = pos[s.support]
        dxy = float(np.linalg.norm(p[:2] - q[:2]))
        dz = float(p[2] - q[2])
        want = resting_half_height(top) + resting_half_height(sup)
        return dxy <= footprint_radius(sup) - s.xy_margin and abs(dz - want) <= s.z_tol
    raise TypeError(f"unknown success spec {type(s).__name__}")


def is_success(
    task: TaskSpec,
    true_obj_pos: dict[str, np.ndarray],
    start_obj_pos: dict[str, np.ndarray],
    colors: dict[str, str] | None = None,
    quats: dict[str, np.ndarray] | None = None,
    restood: set[str] | None = None,
    contacts: ContactState | None = None,
    after_setup: set[str] | None = None,
    restood_up: dict[str, float] | None = None,
) -> bool:
    """Evaluate on TRUE object positions (not noisy observations). AllOf: every leaf at once.

    `colors`: each movable object's colour this episode (the env's draw when `shuffle_colors` is
    on). None means the spec's colours. `quats`: TRUE (w, x, y, z) per object; only
    `object_toppled` reads them, and raises without them (taken from `contacts` if not given).
    `contacts`: orientations, contacts and speeds, needed by object_hung only. This is the
    condition at one instant; for object_hung the env also requires it to hold for
    `hold_steps(task)` steps in a row. `after_setup`: `SetupTracker.after_setup`, needed by
    object_toppled leaves with `from_region`. `restood_up`: `RestandTracker.up`, which end of
    each restood object was up."""
    if colors is None:
        colors = {o.name: o.color for o in task.scene.objects if o.color and not o.fixed}
    if quats is None and contacts is not None:
        quats = contacts.quats
    return all(
        _leaf(task, s, true_obj_pos, start_obj_pos, colors, quats, restood, contacts, after_setup, restood_up)
        for s in success_conditions(task.success)
    )
