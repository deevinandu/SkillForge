# Can pyramid through the lesson library: 3 cans, then 6 (2026-12-04)

The lab can pyramid built up the same way as the dominoes: from scratch (a skill that holds still),
step by step, each step shown the lessons the earlier steps promoted and every earlier round's
failure notes. All sim; nothing here ran on the arm.

| step | task | env | result (50 gate seeds) |
|---|---|---|---|
| 1 | `franka_stack_can_pyramid3_lab` (new: 2 cans, 1 on top) | lab twin | 0 -> 31 -> **50/50** (round 2) |
| 2 | `franka_stack_can_pyramid_lab` (6 cans, 3-2-1) | lab twin | 0 -> **46/50** (round 1) |
| 3 | `franka_stack_can_pyramid_lab` | camera twin | 14 -> 28 -> 28 -> 39 -> 39 -> **44/50 (88%)** (5 rounds, from step 2's program) |

- **Lab twin** (`skillforge.real.lab_twin:make_env`): the lab arm's slow gripper, booked held cans,
  no contact force for the skill and the 20 N force stop.
- **Camera twin** (`skillforge.real.camera_twin:make_env`): the lab twin seen through the lab's D415
  at its calibrated pose, with the lab's own perception. Step 2's program reached only 14/50 there,
  so step 3 kept improving it on the camera twin.
- For reference, `PlaceInOrder` 0.2.2 (results/2026-11-29-camera-campaign) is 85/100 on the camera
  twin. Step 3's 44/50 is on 50 seeds (Wilson 95% 76%-94%), so the two are close, not ranked.
- Remaining step-3 failures: wrong placement 3, collision 2, grasp slip 1.

## Files
| File | What |
|---|---|
| `skills/three_cans_v0.0.2.py` | step 1 best (class `Scratch`) |
| `skills/six_cans_labtwin_v0.0.1.py` | step 2 best |
| `skills/six_cans_camera_v0.1.5.py` | step 3 best: **the one to try on the arm** |
| `lessons/` | L001-L006: five promoted (each re-derived blind on seeds 1000-1029), L006 refuted |
| `FAILURE_NOTES.md` | every round: what changed, why it still failed, the gate verdict |

Lessons, in order: compose one pick-and-place per can with a low carry (L001); cap the hand's motion
per step while carrying (L002), tighter for deeper pyramids (L003); settle longer and arrive tighter
under action latency (L004); cap carry speed for every stacked can, not only the top one (L005).
L006 (slow lift-off for the top can only) did not reproduce blind.

## Reproduce
```bash
export SKILLFORGE_FAILURE_NOTES=$HOME/can_notes.md MUJOCO_GL=egl
mkdir -p ~/empty_lib
FORGE_ENV=skillforge.real.lab_twin:make_env AGENT_ROUNDS=5 \
  scripts/domino_lessons.sh build THREE_CAN franka_stack_can_pyramid3_lab ~/empty_lib scoped
FORGE_ENV=skillforge.real.lab_twin:make_env AGENT_ROUNDS=7 \
  scripts/domino_lessons.sh build SIX_CAN franka_stack_can_pyramid_lab ~/sf_runs_dom/THREE_CAN/lib scoped
# step 3: forge on the camera twin from step 2's best, with SIX_CAN/lib and the same notes;
# camera rendering needs more address space per sandbox, and fewer of them:
export SKILLFORGE_SANDBOX_MAX_MEMORY_GB=12 SKILLFORGE_SANDBOX_WORKERS=3
```
`SKILLFORGE_SANDBOX_MAX_MEMORY_GB` (new, default 4): at 4 GB the camera renderer could not allocate
and every episode crashed.

## On the arm
```bash
python -m skillforge.real register tasks/franka_stack_can_pyramid_lab.json \
    --skill-file results/2026-12-05-can-lessons/skills/six_cans_camera_v0.1.5.py:Scratch --version 0.1.5 \
    --env skillforge.real.camera_twin:make_env --seeds 0-99 --min-lower 0.75
python -m skillforge.real approve tasks/franka_stack_can_pyramid_lab.json 0.1.5 --by "<name>"
```
then `SKILL=0.1.5` in run.sh, `./run.sh dry 0-4`, and a real trial with a person at the e-stop.
