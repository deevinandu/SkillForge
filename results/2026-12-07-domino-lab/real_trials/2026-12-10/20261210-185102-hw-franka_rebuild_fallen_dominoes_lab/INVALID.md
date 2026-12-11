# Domino trial 5 (lab_cell 0.1.5, seed 20, 2026-12-10 18:51): INVALID, stopped by the operator

Not a skill result. The gripper's width calibration was off: it read 49 mm fully open (true 80 mm) and
~0-1 mm on every close, so grasps were loose ("not fully picking it up"). Same fault as trial 4.
The bridge log (runs/real/bridge.jsonl, last session) shows open max 49.2 mm. Can trial 2 before it read
80 mm after a homing; its force stop on cyl_4's rim (fingers hit) is the likely cause, as can trial 1's
table hit was before trial 4. Gripper re-homed (81 mm). reset.sh now homes the gripper and refuses a
trial unless it opens to >= 75 mm. Do not feed this run to the forge as a skill failure.
