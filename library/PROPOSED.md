# Proposed entries (not yet in the library)

Each waits for a blind verifier to reproduce its fix from the text alone; until then no improver is shown it.

## Gentle speed ramp when carrying an upright cylinder

`L001-gentle-speed-ramp-when-carrying-an-uprig` · scope **undecided** · fixes grasp_slip, object_dropped, wrong_placement · from franka_panda/franka_stack_cylinder_pyramid

**Trigger.** An upright cylinder gripped across its body swings or slides in the fingers during the carry, then is dropped or placed off its spot.

**Precondition.** The held object is a cylinder gripped from the side (pads touch it along a line, not a face).

**Do.** Ramp the carry speed up and down at a small constant acceleration instead of jumping to full speed. A flat pad on a cylinder is a line contact: the cylinder pivots about it under any acceleration, whatever the grip force, so lower acceleration, not more force, is the fix.

```python
sk = TubeIntoRack()
sk.carry_accel = 0.00012  # m per step per step (0.048 m/s^2 at 20 Hz)
sk.release_margin = 0.012  # open only 12 mm wider than the diameter on release
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `carry_accel = 0.00012`, `release_margin = 0.012`

**Why it works + evidence.** franka_stack_cylinder_pyramid: ramp 0.0003 -> place_in_order 0.2.0, dev 75% -> 99%.

**Transfer.** not yet confirmed beyond its source task.

---

## Carry tall objects high enough to clear standing neighbours

`L002-carry-tall-objects-high-enough-to-clear-` · scope **undecided** · fixes collision · from franka_panda/franka_stack_cylinder_pyramid

**Trigger.** A held tall object (a cylinder held near its top) sweeps into objects already standing while it is carried.

**Do.** Set the carry height from the held object's own height: its bottom must clear the tops of standing objects as tall as itself by a margin, so carry at least 2 x half-height + clearance above the table.

```python
hover = max(default_hover, 2 * resting_half_height(obj) + carry_clearance)  # carry_clearance = 0.04
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `carry_clearance = 0.04`

**Why it works + evidence.** franka_stack_cylinder_pyramid: 0.1.0 -> place_in_order 0.2.0, dev 22% -> 29%.

**Transfer.** not yet confirmed beyond its source task.

---

## Stand a lying cylinder up with a low, feedback-loosened gravity swing

`L003-stand-a-lying-cylinder-up-with-a-low-fee` · scope **undecided** · fixes grasp_slip, timeout · from franka_panda/franka_stack_cylinder_pyramid_knocked

**Trigger.** A cylinder lies on its side and must be stood upright; the hand points down and cannot pinch it end-on (the hand body would hit the table).

**Precondition.** The open hand fits beside the end you grip (see 'Check the open hand fits').

**Do.** Grip it from above across its body 1 cm from one end (never closer: half a pad past the end catches the corner and flings it). Lift slowly to only ~10 cm, then loosen the grip a little each step while watching the cylinder; tighten if it slides; grip firmly once it hangs vertical. Lifted low, its bottom hangs ~2.6 cm above the table, so if it slides in the fingers the table catches it standing. Set it down where it was picked; do not carry it hanging (at low friction it slides to its very end and drops at any acceleration).

```python
end_margin = 0.010   # grip 1 cm from the end
lift_z = 0.10        # TCP height for the swing
# each step: grip = max(floor, grip - step) unless it slid >4 mm (then grip += 0.01);
# vertical (|axis_z| > 0.97) -> grip = firm; done after 15 still steps
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `end_margin = 0.01`, `lift_z = 0.1`

**Why it works + evidence.** franka_stack_cylinder_pyramid_knocked: wrist turn / fixed force -> upright_cylinder 0.1.0, dev 0% -> 96%.

**Transfer.** not yet confirmed beyond its source task.

---

## Check the open hand fits before picking a lying cylinder

`L004-check-the-open-hand-fits-before-picking-` · scope **undecided** · fixes collision · from franka_panda/franka_stack_cylinder_pyramid_knocked

**Trigger.** Picking a lying cylinder next to standing objects: the hand hits a neighbour on the way down and knocks more over.

**Do.** Before descending, test both ends: the open fingers reach 6.6 cm from the tool point, and the hand body is +-10.4 cm wide along the opening direction with its underside only 3.7 cm above the tool point, so at a low grasp it is below the tops of standing 8.4 cm cylinders. Pick the end with room; if neither has room, first move a standing neighbour (one with nothing on top) to a free spot clear of the lying cylinder's hand patch.

```python
hand_half_width, hand_bottom = 0.104, 0.037  # m: hand body along the opening axis; its underside above the TCP
for end in (p + d*axis, p - d*axis):
    gaps = pick_gaps(tcp(end), closing, axis, radius, obs, others)  # fingers + hand body vs every object
if min(best_gaps.values()) < 0.005:
    move(standing_neighbour_without_load, free_spot_clear_of(lying))
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `hand_bottom = 0.037`, `hand_half_width = 0.104`

**Why it works + evidence.** franka_stack_cylinder_pyramid_knocked: - -> stack_with_recovery 0.1.0, dev 76% -> 86%.

**Transfer.** not yet confirmed beyond its source task.

---

## Re-place a cylinder just outside its spot before building on it

`L005-re-place-a-cylinder-just-outside-its-spo` · scope **undecided** · fixes wrong_placement · from franka_panda/franka_stack_cylinder_pyramid_knocked

**Trigger.** The structure looks finished but one cylinder sits a few mm outside its spot (nudged earlier); once something stands on it, it can no longer be fixed.

**Do.** Judge 'in its spot' on the mean of the last 10 observed positions with only 2 mm slack, and require a cylinder that nothing stands on yet to be 1.5 mm INSIDE its spot, else re-place it before placing anything on it. Never pick a cylinder that is holding others up.

```python
spot_margin, strict_margin = 0.002, 0.0015  # m: slack on a spot; how far inside a free cylinder must be
pos = mean(last_10_positions[obj])
filled = all(abs(pos - centre) <= half_extents + spot_margin)
settled = filled if carrying_others(obj) else all(abs(pos - centre) <= half_extents - strict_margin)
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `spot_margin = 0.002`, `strict_margin = 0.0015`

**Why it works + evidence.** franka_stack_cylinder_pyramid_knocked: - -> stack_with_recovery 0.1.0, dev 97% -> 99%.

**Transfer.** not yet confirmed beyond its source task.

---

## Ramp a loaded motion on an advancing reference, not ahead of the measured hand

`L006-ramp-a-loaded-motion-on-an-advancing-ref` · scope **undecided** · fixes timeout · from franka_panda/franka_stack_cylinder_pyramid_knocked

**Trigger.** A slow lift or carry with a load times out: the hand crawls far below the planned speed.

**Do.** A ramp that leads the hand's MEASURED position by one step stalls under load (lifting a cylinder it climbed ~0.65 mm/step instead of 3 mm). Advance the reference itself by the step each tick (it then pulls the servo harder), and for a hanging load also limit its acceleration.

```python
ref = bb.get('ref', obs.ee_pos)
v = min(v + accel, step, sqrt(2 * accel * dist_to_goal))
ref = ref + dir * v; bb['ref'] = ref  # command ref, not ee_pos + step
```

**Numbers** (measured on franka_panda; a property of that arm and scene, re-measure elsewhere): `accel = 0.00012`, `step = 0.0015`

**Why it works + evidence.** franka_stack_cylinder_pyramid_knocked: - -> upright_cylinder 0.1.0, dev 40% -> 76%.

**Transfer.** not yet confirmed beyond its source task.

