"""PlaceInOrder v0.2: place several objects at exact spots, one after another (e.g. a block pyramid).

For an `all_of` task whose conditions are each `object_in_region`, where each region is a tight
spot marking exactly where the object must end up (its centre is the object's resting centre, as
in a stack), PlaceInOrder runs one PickPlace per condition in the task's order. Order matters for
a stack: the task lists the bottom row first.

Boxes (and anything that is not a cylinder) are placed with SpotPlace, a PickPlace that:
- aims at the spot's centre, not "region floor + half height" (PickPlace's default suits bins,
  and here would release the object above its spot);
- closes its fingers across the row the spots form, so the fingers stay clear of neighbours.

Cylinders standing upright (v0.2) are placed with TubeIntoRack instead (see `upright_accel`).

0.1.1 (new arm iam-bashful, guarded twin): every hand pose is pitched about the fingers' closing
axis so the approach leans toward the robot base, by an angle fixed per can that grows as the can's
pick or spot gets closer to the base. This keeps j6 below the WristGuard's 2.90 rad near the base
and joint 7 inside the front virtual wall far out.

0.1.1 (rigid fingertips): while a can is held, the hand turns slowly about the closing axis until
the can's measured axis is vertical. Cans that rest on other cans are aimed short of their spot,
toward the base, by 12 mm per radian of pitch, because they land out along the pitch on release.

0.1.2: the upright turn is applied only to cans that rest on other cans (on bottom-row cans it wound
up to 0.2 rad against a few mrad of measured lean and threw them ~10 mm out along the pitch), and
stacked cans are aimed short by 54 mm per radian of the turn actually applied, updated every step,
instead of 18 mm per radian of the fixed pitch.

If one object fails, PlaceInOrder stops and holds. Loadable as a `SkillSource` (imports only
`skillforge.*` and numpy).
"""

from __future__ import annotations

import copy

import numpy as np

from skillforge.contracts import (
    Action,
    AllOf,
    ObjectInRegion,
    Observation,
    TaskSpec,
    success_conditions,
)
from skillforge.skills.grasp import quat_from_axis_angle, quat_mul, quat_to_mat
from skillforge.skills.pick_place import PickPlace, _resting_half_height
from skillforge.skills.primitives import Do, Hold
from skillforge.skills.tube_rack import TubeIntoRack


class SpotPlace(PickPlace):
    """PickPlace that puts the object's centre at its region's centre (an exact spot)."""

    name = "spot_place"
    version = "0.1.0"

    # PickPlace's 6 mm "arrived" tolerance suits a bin; here it released every block 5-11 mm short
    # of its spot, on the side it was carried in from. 2 mm is close enough for a stack.
    tol = 0.002
    # Closing across the row, the block is held along the row by friction alone and slides in the
    # fingers on the carry (4-15 mm, measured). A 40-sample average of the in-hand offset lags that
    # by ~5 mm; the last 8 samples track it.
    offset_window = 8

    carry_clearance = 0.04  # metres between a held object's bottom and the tops of standing ones

    def reset(self, task: TaskSpec) -> None:
        # A tall object held near its top hangs well below the fingers: carry it high enough that
        # its bottom clears neighbours as tall as itself (PickPlace's 10 cm hover suits a 4 cm
        # block, but swept an 8.4 cm cylinder through its neighbours).
        spec = task.scene.object(task.success.object)
        self.hover = max(type(self).hover, 2 * _resting_half_height(spec) + self.carry_clearance)
        super().reset(task)
        self.place_obj = np.asarray(self.region.center, dtype=float).copy()


class _OpenWait(Hold):
    """A release Hold that ends once the measured finger opening reaches `width` (after at least
    `min_steps`, at most `max_steps`), so the hand never retreats with the object still pinched."""

    def __init__(self, base: Hold, width: float, min_steps: int, max_steps: int):
        super().__init__(base.gripper, steps=max_steps, check=base.check, on_done=base.on_done, name=base.name)
        self.width, self.min_steps = width, min_steps

    def tick(self, obs, ctx):
        if self.n >= self.min_steps and float(obs.gripper_width) >= self.width:
            self.n = self.steps  # done: the parent runs on_done and reports DONE
        return super().tick(obs, ctx)


class SeatAbove(TubeIntoRack):
    """TubeIntoRack that ends its insert `seat_lift` above the spot and lets the cylinder drop.

    Without contact force the skill cannot feel touchdown; a held can booked a few mm higher than it
    sits in the hand is driven into the surface until the arm's force stop ends the episode."""

    # 0.004 on the old arm; with the new arm's foam fingertips the can sits lower in the hand and
    # 0.004 drove it into the table (lab twin, new cell: force stops 5/12 -> 0/12 at 0.008-0.016)
    # 0.1.1: with the held can's height booked from geometry (PlaceInOrder._book_held_z) the 10 mm
    # really is 10 mm, and upper cans dropped that far onto two rims landed off their spots; the
    # insert now also ends on touchdown (below), so it can aim low. Measured on the 30 dev seeds:
    # 0.010 -> 23/30 (no touchdown), 0.007 -> 23/30 (no touchdown), 0.004 -> 19/30 (no touchdown,
    # force stops), with touchdown 0.004 -> 27/30, 0.002 -> 27/30, 0.0 -> 24/30.
    seat_lift = 0.002  # metres above the spot's centre at which the insert stops

    # 0.1.1 (twin with the lab's motion limits: tool 0.1 m/s, joints 0.4 rad/s): the six cans need
    # ~2570 of the 2400 steps, so fixed waits are cut. Steps held per gripper command and observed
    # before the verify (None = the library's value).
    grip_hold: int | None = None
    release_hold: int | None = None
    observe_hold: int | None = None

    aim_shift = (0.0, 0.0)  # metres added to the spot's xy for every target (see PlaceInOrder)

    def _build(self):
        tree = super()._build()
        self.slot[2] += self.seat_lift  # every target reads the slot in place
        self.slot[:2] += np.asarray(self.aim_shift, dtype=float)
        holds = {"grip": self.grip_hold, "release": self.release_hold, "observe": self.observe_hold}
        nodes = tree.node.nodes
        for k, node in enumerate(nodes):
            if holds.get(node.name) is not None:
                node.steps = int(holds[node.name])
            if node.name == "release" and self.release_open is not None:
                width = 2 * float(self.spec.size[0]) + self.release_open
                nodes[k] = _OpenWait(node, width, node.steps, self.release_max)
            if node.name == "note_xy" and self.rise_keep is not None:
                nodes[k] = Do(self._rise_waypoint, name="note_xy")
            for sub in getattr(getattr(node, "node", None), "nodes", []):
                if sub.name == "insert" and isinstance(getattr(sub, "n", None), int):
                    self._wrap_insert(sub)
        return tree

    # 0.1.1: end the insert on TOUCHDOWN. The held can's height in the hand is uncertain by several
    # mm (the twin's perception books a held can ~13 mm high; a rigid pinch can also let it settle),
    # so no fixed seat_lift both keeps a can off the table (force stop) and sets an upper can onto
    # its two supports without a drop. While inserting, the commanded tool point leads the hand
    # down by at most `touch_lead` per step, and once the hand has stopped descending (less than
    # `touch_drop` over `touch_window` steps, after `touch_after` steps) the insert ends and the
    # release follows.
    touch_lead = 0.0015  # metres the insert command may lead the hand down
    touch_window = 3  # steps
    touch_drop = 0.0005  # metres of descent over the window below which the hand has stopped
    touch_after = 6  # steps into the insert before a stop counts as touchdown

    def _wrap_insert(self, node) -> None:
        old = node.until
        hist: list[float] = []

        def until(obs, c):
            self._inserting = True
            if node.n <= 1:
                hist.clear()
            hist.append(float(obs.ee_pos[2]))
            if old is not None and old(obs, c):
                return True
            w = self.touch_window
            return len(hist) > max(self.touch_after, w) and hist[-1 - w] - hist[-1] < self.touch_drop

        node.until = until

    def act(self, obs: Observation) -> Action:
        self._inserting = False
        a = super().act(obs)
        if self._inserting and a.mode == "ee" and a.ee_pos is not None and a.gripper > 0.5:
            p = np.array(a.ee_pos, dtype=float)
            p[2] = max(p[2], float(obs.ee_pos[2]) - self.touch_lead)
            a.ee_pos = p
        return a

    # The climb to carry height after the checked lift: None = straight up (library); else it also
    # moves toward the spot, ending `rise_keep` metres (horizontally) short of it, so the carried
    # can reaches carry height before it can overlap any can already standing at the pyramid. A
    # straight diagonal to the spot dragged cyl_6 through cyl_5 (object_dropped, collision).
    rise_keep: float | None = None

    def _rise_waypoint(self, obs: Observation, c) -> None:
        p = np.asarray(obs.ee_pos[:2], dtype=float)
        d = p - self.slot[:2]
        n = float(np.linalg.norm(d))
        c.bb["rise_xy"] = self.slot[:2] + d * (self.rise_keep / n) if n > self.rise_keep else p.copy()
        return None

    # Release: hold until the MEASURED opening exceeds the can's diameter + `release_open` (at least
    # `release_hold` steps, at most `release_max`). A fixed 18-step hold let the retreat lift cyl_4
    # and cyl_6 ~2 cm with the fingers still closed (verify: wrong_placement, z +21 mm).
    release_open: float | None = None
    release_max = 40

    def redirect(self, region) -> None:
        super().redirect(region)
        self.slot[2] += self.seat_lift
        self.slot[:2] += np.asarray(self.aim_shift, dtype=float)


class PlaceInOrder:
    name = "place_in_order"
    version = "0.2.9"

    # 0.1.1 (camera height drift): the fixed camera can read every object's height several mm off
    # (an error that grows with x). The held can's place height comes from that reading, so a can
    # read 12 mm high was driven 2 mm into the table past the 10 mm seat_lift (safety:force at
    # step ~350, during cyl_1's insert). Before any can is touched, every can stands on the table at
    # its known resting height: fit the observed-minus-known height as b + g (x - cal_x0) over the
    # first `cal_steps` steps and subtract it from every object's observed height for the rest of
    # the episode.
    cal_steps = 20
    cal_x0 = 0.45  # metres: the fit's reference x (only conditions the fit)
    cal_max = 0.03  # metres: never correct more than this
    cal_min_spread = 0.05  # metres of x spread needed to fit a slope; otherwise only an offset

    # 0.1.1: a can with another can still standing just radially outward of its pick (within
    # `ahead_dist` ahead and `ahead_side` to the side) gets at most `crowded_tilt` of pitch: the
    # pitched hand housing swings out over that neighbour's top at the bottom of the grasp descent
    # (collision:hand-cyl_5 on cyl_1's grasp, ~step 175).
    crowded_tilt = 0.25
    ahead_dist = 0.09
    ahead_side = 0.125

    # Upright cylinders (tubes, cans) are placed with TubeIntoRack: a speed-ramped carry, alignment
    # above the spot and a slow, corrected descent. Gripped across the body, a cylinder touches each
    # pad along a line and swings about it under acceleration, so it needs a gentle ramp: for 2 in x
    # 3.3 in, 100 g cylinders the pyramid went 75 -> 96 -> 99/100 at 0.0003 -> 0.0002 -> 0.00012.
    upright_accel = 0.0002  # metres per step, per step (0.08 m/s^2 at 20 Hz)
    # metres the fingers open beyond the cylinder's diameter on release. 0.012 before 0.1.1; the
    # fingers close across the row (neighbours stand along it), so a wider release cannot touch them,
    # and with 0.012 the measured opening sometimes never cleared the can (cyl_6 left off its spot).
    release_margin = 0.024
    # Steps to hold a gripper command before moving on. A slow gripper (acts ~10 steps late, settles
    # ~20 steps after that) clamped the can a few mm into the lift with the old 10-step settle; the can
    # then sat lower in the hand than the grasp booking said and was pushed into the table (force stop).
    grip_settle = 32
    # 0.1.1: under the lab's motion limits (tool 0.1 m/s) the pyramid ran out of its 2400 steps
    # while still holding cyl_6 (~2570 steps needed). Shorter fixed waits: the fingers open only to
    # the can's diameter + `open_margin` before a grasp, so the close is short (20 mm at 39 mm/s
    # after a 4-step delay); the release waits for the measured opening instead of a fixed time.
    # Tried and dropped: an empty-hand retreat to only 3 cm above the tallest can top (the open hand
    # then struck the pyramid after cyl_5: safety:force, 4/10 failed).
    grip_hold = 24
    release_hold = 10  # minimum; the release then waits for the measured opening (see SeatAbove)
    release_open = 0.012  # metres beyond the can's diameter the measured opening must reach
    release_max = 40
    observe_hold = 6
    open_margin = 0.020  # metres beyond the can's diameter the fingers open for the approach
    # 0.1.1: the lab arm's pads stay `finger_gap` apart when the gripper READS 0 (fully open: ~96 mm
    # apart at a reading of 80). The pre-grasp command sets a reading, so subtract the gap: without
    # it the pads stood 88 mm apart, not diameter + 20 mm, and the close was 37 mm long. Measured on
    # 60 dev seeds with the touchdown insert: 53/60 without, 56/60 with. (The release keeps the
    # 0.1.0 opening: narrowing it too scored 21/30 against 22/30 on the 30 dev seeds.)
    finger_gap = 0.017
    pregrasp_hover = 0.05  # metres above the grasp for the pre-grasp (library 0.10)
    can_clearance = 0.025  # metres between a carried can's bottom and the tallest top (was 0.04)
    # Steps the can must hang aligned (within 1.5 mm) over its spot before the insert (library 6): a
    # dwell that lets the swing from the faster carry ramp die out before the can is set down.
    align_steps = 16
    rise_keep = 0.09  # metres: the climb to carry height moves toward the spot, stopping this short of it

    def reset(self, task: TaskSpec) -> None:
        conds = success_conditions(task.success)
        if not isinstance(task.success, AllOf) or not all(isinstance(c, ObjectInRegion) for c in conds):
            raise ValueError("PlaceInOrder needs an all_of task of object_in_region conditions")
        self.task = task
        centres = np.array([task.scene.region(c.region).center[:2] for c in conds], dtype=float)
        row = centres.max(axis=0) - centres.min(axis=0)
        across = (1.0, 0.0, 0.0) if row[1] >= row[0] else (0.0, 1.0, 0.0)
        self.skills = []
        self.stack_radial: list[np.ndarray | None] = []
        self.slot_xy: list[np.ndarray | None] = []
        self.tilts = [self._can_tilt(task, c) for c in conds]
        names = [c.object for c in conds]
        for k, c in enumerate(conds):
            if self._crowded(task, c.object, names[k + 1:]):
                self.tilts[k] = min(self.tilts[k], self.crowded_tilt)
        for c, tilt in zip(conds, self.tilts):
            o = task.scene.object(c.object)
            sk = self._placer(o.shape)
            sk.closing_axis = across
            spot = np.asarray(task.scene.region(c.region).center, dtype=float)
            radial = None
            if o.shape == "cylinder" and spot[2] > 2.5 * _resting_half_height(o):  # rests on other cans
                radial = spot[:2] / max(float(np.linalg.norm(spot[:2])), 1e-6)
                sk.aim_shift = tuple(-self.stack_aim_per_rad * tilt * radial)
            sk.reset(task.model_copy(update={"success": c}))
            self.skills.append(sk)
            self.stack_radial.append(radial)
            self.slot_xy.append(np.array(sk.slot[:2], dtype=float) if radial is not None else None)
        self.names = [c.object for c in conds]
        self.rest_z = [float(task.scene.object(c.object).pose.pos[2]) for c in conds]
        self.upright = 0.0  # radians: hand turn about the closing axis that stands the held can upright
        self.upright_i = 0
        wmax = float(task.scene.robot.max_gripper_width)
        self.open_cmds = []  # before the grasp: pads at diameter + open_margin (short close)
        self.wide_cmds = []  # once the can has been held: the release/retreat opening of 0.1.0
        self.held = [False] * len(conds)
        for c in conds:
            o = task.scene.object(c.object)
            w = 2 * float(o.size[0]) + self.open_margin if o.shape == "cylinder" else wmax
            self.wide_cmds.append(float(np.clip(1.0 - w / wmax, 0.0, 0.45)))
            # the command sets the READING; the pads stand `finger_gap` wider than it reads
            self.open_cmds.append(float(np.clip(1.0 - (w - self.finger_gap) / wmax, 0.0, 0.45)))
        self.i = 0
        # held can's height in the hand, booked from geometry at the grip (see _book_held_z)
        self.grip_ez: list[float | None] = [None] * len(conds)
        self.held_dz: list[float | None] = [None] * len(conds)
        self.book_off = [False] * len(conds)
        self.prev_grip = 0.0
        # camera height calibration (see cal_steps): cans that start standing on the table
        self.cal_ref = {o.name: float(o.pose.pos[2]) for o in task.scene.objects
                        if not o.fixed and o.shape == "cylinder"
                        and abs(float(o.pose.pos[2]) - _resting_half_height(o)) < 0.005}
        self.cal_x: list[float] = []
        self.cal_e: list[float] = []
        self.cal = (0.0, 0.0)
        self.k = 0

    def _crowded(self, task: TaskSpec, name: str, later: list[str]) -> bool:
        """True if an object still standing (picked later) is just radially outward of `name`'s pick."""
        p = np.asarray(task.scene.object(name).pose.pos[:2], dtype=float)
        rad = p / max(float(np.linalg.norm(p)), 1e-6)
        for n in later:
            d = np.asarray(task.scene.object(n).pose.pos[:2], dtype=float) - p
            ahead = float(np.dot(d, rad))
            side = abs(float(d[0] * rad[1] - d[1] * rad[0]))
            if 0.0 < ahead < self.ahead_dist and side < self.ahead_side:
                return True
        return False

    def _calibrate(self, obs: Observation) -> Observation:
        if self.k < self.cal_steps and self.cal_ref:
            for n, z0 in self.cal_ref.items():
                o = obs.objects.get(n)
                if o is not None:
                    self.cal_x.append(float(o.pos[0]) - self.cal_x0)
                    self.cal_e.append(float(o.pos[2]) - z0)
            x, e = np.asarray(self.cal_x), np.asarray(self.cal_e)
            if len(e):
                if float(np.ptp(x)) >= self.cal_min_spread:
                    A = np.stack([np.ones_like(x), x], axis=1)
                    b, g = np.linalg.lstsq(A, e, rcond=None)[0]
                else:
                    b, g = float(np.mean(e)), 0.0
                self.cal = (float(b), float(g))
        self.k += 1
        b, g = self.cal
        if b == 0.0 and g == 0.0:
            return obs
        objs = {}
        for n, st in obs.objects.items():
            st = copy.copy(st)
            st.pos = np.asarray(st.pos, dtype=float).copy()
            st.pos[2] -= float(np.clip(b + g * (st.pos[0] - self.cal_x0), -self.cal_max, self.cal_max))
            objs[n] = st
        out = copy.copy(obs)
        out.objects = objs
        return out

    def _placer(self, shape: str):
        if shape == "cylinder":
            sk = SeatAbove()
            sk.carry_accel, sk.release_margin = self.upright_accel, self.release_margin
            sk.settle_steps = self.grip_settle
            sk.grip_hold, sk.release_hold, sk.observe_hold = self.grip_hold, self.release_hold, self.observe_hold
            sk.release_open, sk.release_max = self.release_open, self.release_max
            sk.rise_keep = self.rise_keep
            sk.hover, sk.carry_clearance = self.pregrasp_hover, self.can_clearance
            sk.align_steps = self.align_steps
            return sk
        return SpotPlace()

    # 0.1.1: a held can's observed height is not the camera's. Debug readout, seed 100000: the can's
    # centre read 16 mm below the tool point while gripped on the table and for the first 10 mm of
    # lift, then jumped to 3 mm below it within one step (step 207, same xy) and stayed there through
    # the carry: the twin's perception switches to its own booking of a held can, ~13 mm high here.
    # The insert's target comes from that reading, so the can was driven ~3 mm into the table past
    # the 10 mm seat_lift (safety:force at step ~340, cyl_1). Book the can's height in the hand
    # from geometry instead: while the
    # fingers close on a can standing at its known resting height, its centre is rest_z - tool z
    # below the tool point; a rigid pinch keeps that while the can is held, so the held can's
    # observed z is replaced by tool z + that offset until the fingers open.
    book_lift = 0.002  # metres the hand may rise before the booking is frozen
    book_rest_tol = 0.015  # metres: the can must read this close to its resting height to book

    def _book_held_z(self, obs: Observation) -> Observation:
        i = self.i
        o = obs.objects.get(self.names[i])
        if self.book_off[i] or o is None:
            return obs
        if self.prev_grip <= 0.5:  # fingers open: a can gripped before is let go; stop for good
            if self.grip_ez[i] is not None:
                self.book_off[i] = True
            return obs
        ez = float(obs.ee_pos[2])
        if self.grip_ez[i] is None:  # the first closed step: book only a can standing at rest
            if (abs(float(o.pos[2]) - self.rest_z[i]) > self.book_rest_tol
                    or float(np.linalg.norm(np.asarray(o.pos[:2]) - obs.ee_pos[:2])) > 0.03):
                self.book_off[i] = True
                return obs
            self.grip_ez[i] = ez
        if ez < self.grip_ez[i] + self.book_lift:  # not lifted yet: the can stands at rest_z
            self.held_dz[i] = self.rest_z[i] - ez
            return obs
        st = copy.copy(o)
        st.pos = np.asarray(o.pos, dtype=float).copy()
        st.pos[2] = ez + float(self.held_dz[i])
        out = copy.copy(obs)
        out.objects = dict(obs.objects)
        out.objects[self.names[i]] = st
        return out

    def act(self, obs: Observation) -> Action:
        obs = self._calibrate(obs)
        obs = self._book_held_z(obs)
        sk = self.skills[self.i]
        st = sk.runner.status
        if not st.running and not st.failed and self.i < len(self.skills) - 1:
            self.i += 1
            sk = self.skills[self.i]
        base = self.slot_xy[self.i]
        if base is not None:  # a can resting on others: aim short by the live upright correction
            sk.slot[:2] = base - self.stack_aim_per_up * abs(self.upright) * self.stack_radial[self.i]
        a = sk.act(obs)
        if a.gripper > 0.5:
            self.held[self.i] = True
        if a.gripper < 0.5:  # open, but only as wide as this can needs (shorter close)
            cmds = self.wide_cmds if self.held[self.i] else self.open_cmds
            a.gripper = max(float(a.gripper), cmds[self.i])
        self.prev_grip = float(a.gripper)
        return self._tilt(a, obs)

    # A straight-down hand low and near the base drives the Panda's j6 toward pi (wrist singularity;
    # the guard stops the arm at 2.90 rad). Pitch the hand by a constant angle about its own closing
    # axis: an upright can pinched across that axis is still pinched the same way, and since the
    # tilt never changes, a held can is never rotated.
    # The tilt that keeps j6 low near the base pushes joint 7 past the front virtual wall (x 0.75,
    # 70 mm margin) far out, so it falls with reach: tilt_gain * (tilt_reach - r), clipped to
    # [0, tilt_max], where r is the nearer horizontal distance from the base of the can's pick and
    # its spot (both nominal, from the task). It is fixed per can. (0.1.1: only the small, slow
    # upright correction below changes while a can is held. Blending the pitch to 0 on the carry
    # turned the can with the hand, -0.46 rad, and it landed 23 mm off: 1/30.)
    tilt_gain = 2.25  # radians per metre of reach
    tilt_reach = 0.60  # metres: no tilt beyond this reach
    tilt_max = 0.60  # radians
    tilt_sign = -1.0  # -1: the approach axis leans toward the robot base (+1 raised j6: worse)
    # 0.1.1 (rigid fingertips): the bare pads hold the can's orientation fixed to the hand's, and the
    # pitched pinch leaves it leaning ~0.03 rad toward the base. A leaning middle can lands on one
    # support's rim first and slid 7-12 mm (+x) off its spot as the fingers opened. While a can is held,
    # turn the hand about the closing axis until the can's MEASURED axis is vertical (integral, slow).
    upright_gain = 0.2  # fraction of the measured lean corrected per step
    upright_rate = 0.004  # radians per step, at most
    upright_max = 0.2  # radians, at most in total
    # 0.1.2: only for cans that rest on other cans. On the bottom-row cans the measured lean was
    # only 2-9 mrad, but the integrator wound up to 0.12-0.19 rad (the hand turn barely moves the
    # measured lean), and those cans then landed out along it: cyl_1 +9/+10 mm, cyl_2 +7 mm off
    # their spots at the end of dev seeds 100022 and 100039 (debug readout).
    upright_stacked_only = True
    # Even upright, a can set onto two support rims by a pitched hand landed out along the pitch
    # (away from the base) as the fingers opened: ~7 mm at 0.54 rad (cyl_4), ~4 mm at 0.30 (cyl_5).
    # Aim cans that rest on other cans this many metres per radian of pitch short, toward the base.
    # 0.1.1: with the touchdown insert (SeatAbove) the release happens with the can resting, and
    # the measured best is higher: 60 dev seeds at 0 / 0.012 / 0.018 / 0.024 m per rad scored
    # 18 / 46 / 56 / 48.
    stack_aim_per_rad = 0.0  # 0.1.1 used 0.018 (fixed per radian of pitch); replaced by the below
    # 0.1.2: a debug readout of cyl_4 (8 dev seeds) showed the outward landing tracks the upright
    # correction actually applied, not the fixed pitch: +3..+11 mm at |upright| 0.10..0.20 rad,
    # ~54 mm per radian with ~1 mm scatter (the fixed 18 mm/rad of pitch scattered ~2.7 mm). Cans
    # that rest on other cans are aimed short, toward the base, by this much per radian of the
    # current correction, updated every step until the release.
    stack_aim_per_up = 0.054

    def _can_tilt(self, task: TaskSpec, c: ObjectInRegion) -> float:
        pick = np.asarray(task.scene.object(c.object).pose.pos[:2], dtype=float)
        spot = np.asarray(task.scene.region(c.region).center[:2], dtype=float)
        r = min(float(np.linalg.norm(pick)), float(np.linalg.norm(spot)))
        return float(np.clip(self.tilt_gain * (self.tilt_reach - r), 0.0, self.tilt_max))

    def _update_upright(self, obs: Observation, a: Action, close_ax: np.ndarray) -> None:
        o = obs.objects.get(self.names[self.i])
        held = (
            o is not None
            and (self.slot_xy[self.i] is not None or not self.upright_stacked_only)
            and a.gripper > 0.5
            and float(np.linalg.norm(np.asarray(o.pos) - obs.ee_pos)) < 0.05
            and float(o.pos[2]) > self.rest_z[self.i] + 0.01
        )
        if held:
            self.upright_i = self.i
            u = quat_to_mat(np.asarray(o.quat, dtype=float))[:, 2]  # the can's axis
            up = u - float(np.dot(u, close_ax)) * close_ax
            # signed angle about close_ax that takes world z onto the can's axis
            lean = float(np.arctan2(np.dot(np.cross([0.0, 0.0, 1.0], up), close_ax), up[2]))
            step = float(np.clip(-self.upright_gain * lean, -self.upright_rate, self.upright_rate))
            self.upright = float(np.clip(self.upright + step, -self.upright_max, self.upright_max))
        elif self.upright_i != self.i:  # a new can, not yet held: turn the correction back out
            self.upright -= float(np.clip(self.upright, -2 * self.upright_rate, 2 * self.upright_rate))

    def _tilt(self, a: Action, obs: Observation) -> Action:
        self.wrist_tilt = self.tilts[self.i]
        if a.mode != "ee" or a.ee_quat is None:
            return a
        q = np.asarray(a.ee_quat, dtype=float)
        r = quat_to_mat(q)
        close_ax, approach = r[:, 1], r[:, 2]
        self._update_upright(obs, a, close_ax)
        radial = np.array([a.ee_pos[0], a.ee_pos[1], 0.0])
        n = float(np.linalg.norm(radial))
        radial = radial / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        # rotating `approach` by +angle about `close_ax` moves it along close_ax x approach
        s = 1.0 if float(np.dot(np.cross(close_ax, approach), radial)) >= 0.0 else -1.0
        angle = s * self.tilt_sign * self.wrist_tilt + self.upright
        if angle != 0.0:
            a.ee_quat = quat_mul(quat_from_axis_angle(close_ax, angle), q)
        return a
