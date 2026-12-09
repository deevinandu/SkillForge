# Can pyramid on the new lab arm (iam-bashful): ready for a real trial (2026-12-09)

Branch `track/domino-lab`. The 3-2-1 can pyramid (six identical cans) on the new arm, its shelves,
foam fingertips and new camera mount. Everything here was measured in sim (lab twin = true poses;
camera twin = what the D415 at `results/2026-12-07-domino-lab/lab_camera/T_world_cam.json` sees).
**Nothing here has run on the new arm yet.**

## What changed and why

| | Lab twin (new arm) | Camera twin (new arm) |
|---|---|---|
| PlaceInOrder 0.2.2 (the old arm's skill), old start rows | 0/30 (collision 19, dropped 11) | 0/20 |
| 0.2.2, start rows 6 cm further from the shelf | 7/12 (5 force stops when setting a can down) | |
| **0.2.3** (sets the can down 1 cm higher), new start rows | **48/50 (CI 87-99%)** | 0/20 before the perception fixes, **23/30 = 77% (CI 59-88%)** after |

1. **New task** `tasks/franka_stack_can_pyramid_bashful.json`: the old can task with the new cell's
   table, shelves and foam fingertips (copied from `franka_rebuild_fallen_dominoes_lab.json`). The cans
   start in two rows at **y -0.06 and -0.16** (x 0.38/0.50/0.62 and 0.32/0.44/0.56). The old rows at
   y -0.10/-0.22 put the hand and fingers into the right-hand shelf (`hand-shelf_1`) on every second-row grasp.
2. **Skill** `place_in_order.py` = PlaceInOrder **0.2.3**: `seat_lift` 0.004 -> 0.010. With foam pads the can
   sits lower in the hand, and 4 mm drove it into the table (20 N force stop); 8, 12 and 16 mm all gave 11/12.
   Its gripper wait (32 steps) was already long enough for the new gripper (0.2.2: 8/10 with the new
   gripper on the old task).
3. **Perception** (`real/background.py` TablePerception, also used by the dominoes): the camera twin
   dropped every can because (a) the slow opening still read "holding" for 1-2 s while the hand lifted, so
   the released can's record rode up 5.6 cm and the skill went back to grasp it in the air; now a released
   can stays where the hand was lowest since the grasp; (b) fingers opening through the can-width band could
   book a grasp; now a new grasp needs fingers that came down 5 mm and are not opening. Tests in
   `tests/test_background_estimator.py`. Domino results unchanged (lab twin 0-29: same 13 successes).

Remaining camera-twin failures (7/30): dropped cans on the second row (12, 17, 18, 19, 21) and two
cans a few mm off their spots (13, 28). Not yet looked at.

## Tonight / next lab visit: one real trial

On the lab PC:
```bash
cd ~/Echo_Project/SkillForge && git checkout track/domino-lab && git pull
# Desk: ssh -X student@iam-bashful, then google-chrome --disable-gpu https://172.16.0.2 -> unlock (blue)
TASK=tasks/franka_stack_can_pyramid_bashful.json PLACEMENT=--free-placement SPEED=0.1 \
  results/2026-12-07-domino-lab/hardware_run.sh "malavikm" results/2026-12-09-cans-bashful/place_in_order.py:PlaceInOrder 0
```
The same script as the dominoes: it starts franka-interface if needed, registers 0.2.3 on the lab twin
(48/50 here; bar 0.25), asks you to approve it, dry-runs seeds 0-2 in sim (3/3 on the laptop), homes the
arm and runs one trial. `--free-placement`: put the six cans anywhere in the start area, **in two rows
left of the right-hand shelf (y about -0.06 and -0.16, i.e. 6 and 16 cm to the right of the pyramid's line
toward the shelf, not closer)**; the runner measures them with the camera, previews and predicts the run.
`SPEED=0.1` m/s as in the old arm's can trials (the pyramid takes ~2200 of its 2400 steps at that speed;
0.05 would run out of time). Watch the right shelf on the second row and each set-down. Ctrl-C before
the e-stop. Label the trial when asked.

After it (any machine with the session folder), repair from the real failure:
```bash
export SKILLFORGE_SANDBOX_MAX_MEMORY_GB=64 MUJOCO_GL=egl
.venv/bin/python -m skillforge.real learn tasks/franka_stack_can_pyramid_bashful.json runs/real/<session> \
    --improver claude-code --env skillforge.real.camera_twin:make_env_bashful --rounds 3
```
