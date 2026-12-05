# Dominoes on the lab Franka: handover

Everything needed to take the domino skills from sim to the lab arm. Read the whole page before
touching the robot. Section 3 lists what is **not** ready yet. Nothing here has run on a real arm.

## 1. What is in this folder

| File | What it is | Sim result (50 gate seeds) |
|---|---|---|
| `skills/one_domino_v0.0.1.py` | stand up 1 domino (`franka_standup_one_domino_free`) | 37/50 |
| `skills/two_dominoes_v0.0.2.py` | rebuild 2 fallen dominoes, then topple (`franka_rebuild_2_fallen_dominoes_free`) | 28/50 |
| `skills/three_dominoes_v0.0.2.py` | rebuild 3 (`franka_rebuild_3_fallen_dominoes_free`) | 15/50 |
| `skills/four_dominoes_v0.0.3.py` | rebuild 4 and topple the row (`franka_rebuild_fallen_dominoes_free`) | **42/50 (84%)** |
| `lessons/L001`-`L006` | the lesson library the skills were built with (L002 refuted, the rest promoted) | |
| `FAILURE_NOTES.md` | per-round notes: why each attempt failed and what the next one changed | |

Every skill file has one class, `Scratch`. The **four-domino skill is the one to take to the arm**.
The others are the curriculum steps, useful for debugging one piece at a time (start on 1 domino).

Hardware-runner dry runs (`skillforge.real run --dry-run`: the sim twin behind the same safety
layer the arm uses), seeds 0-4:

| Skill | Result | Failures |
|---|---|---|
| four_dominoes_v0.0.3 | 4/5 | 1 collision (link 6 hit `shelf_back`), with a `safety:force` stop |
| two_dominoes_v0.0.2 | 1/5 | 2 collisions, 1 IK failure, 1 dropped domino |

Every trial also logs `safety:joint_speed` (the safety layer limits joint speed and the trial goes
on). The 2-domino skill is much weaker behind the safety layer than in the plain sim.

Runner fix in this push: `RealEnv` (`src/skillforge/real/core.py`) now judges `object_toppled`
from measured orientations and tracks fell-then-restood, like the sim does. Before it, every domino
trial on the hardware runner ended with an exception at step 0.

## 2. One-time setup (lab PC)

```bash
git checkout track/domino-lessons
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev,sim]'
./run.sh test                       # unit tests, no robot
export MUJOCO_GL=egl                # headless rendering
```
The arm side (control PC, frankapy, bridge, camera calibration) is the same as for the can pyramid,
see `run.sh` at the repo root: `./run.sh stack` starts the control PC, the bridge listens on port
8765, and the camera calibration is `runs/real/handeye/2026-11-27/T_world_cam.json`.

## 3. What is missing before a real domino trial (do these first)

1. **No camera estimator for dominoes.** The lab perception only knows identical cylinders
   (`IdenticalCylinderEstimator`, `src/skillforge/real/lab.py`). `skillforge.real run` without
   `--dry-run` refuses a domino task ("only tasks whose movable objects are identical cylinders are
   wired"). Needed: a thin-box estimator giving position, yaw (modulo pi) and **tilt** (fallen or
   standing, and which way), as `docs/tracks/dominoes/T6-perception.md` item 1 describes, plugged
   into `make_lab_env` next to the can estimator. Success on the arm needs the tilt: a domino counts
   only if it was seen fallen, then standing again, then toppled the right way inside the lane.
2. **Placement prompts.** The runner's operator prompts (`runner.py`, `place`) were written for
   upright cans at their start spots. The domino task starts with all four dominoes **lying**,
   scattered in two areas. Check what the runner asks you to place before the first trial, and
   extend it to say "lying, at x, y, yaw" if needed.
3. **Real domino size.** The task's domino is 50.7 x 25.1 x 15.7 mm and 24 g. The lab's dominoes
   are about 48 x 24 x 7.5 mm (`docs/tracks/dominoes/T7-real.md`), about half as thick. Measure yours
   (calipers, and weigh one), put the numbers in `tasks/franka_rebuild_fallen_dominoes_free.json`
   (`size` is half-extents, in m), and re-check the skill in sim before the arm. A thinner domino
   changes the pinch width, the best hand tilt (L003, L005) and how easily it topples. Expect to run
   the forge again for a few rounds on the resized task (section 6).
4. **The scene has fixtures.** The task includes the lab cell's shelves, back panel and frame
   (`shelf_1..3`, `shelf_back`, `frame_post_back`, `frame_post_front`, `frame_beam`). The one
   dry-run failure of the 4-domino skill is link 6 hitting `shelf_back`. Make sure the real cell
   matches the task file (or change the task file to match the cell) before trusting it.
5. **The lab gripper is slower than the sim's.** The can work found that the lab gripper closes 5-8
   control steps late and that the arm stops above 20 N (`src/skillforge/real/lab_twin.py`). The
   domino skills were built on the plain sim. Check them on the lab twin first (step b below). If
   the result is poor, run the forge on the lab twin (section 6) before going near the arm.

## 4. Running it

Only after section 3. A person stays at the e-stop for every real trial.

```bash
TASK=tasks/franka_rebuild_fallen_dominoes_free.json
SK=results/2026-12-01-domino-lessons/hardware/skills/four_dominoes_v0.0.3.py:Scratch

# a) dry run through the hardware runner (sim twin, same safety layer), 5 seeds
.venv/bin/python -m skillforge.real run $TASK --skill-file $SK --dry-run --seeds 0-4

# b) evaluate on the lab twin and store it in the skill library; refused if the Wilson 95% lower
#    bound is below --min-lower (agree the bar as a team; the cans used 0.75)
.venv/bin/python -m skillforge.real register $TASK --skill-file $SK --version 0.0.3 \
  --env skillforge.real.lab_twin:make_env --seeds 0-49 --min-lower 0.6

# c) a named person approves that exact version for the arm
.venv/bin/python -m skillforge.real approve $TASK 0.0.3 --by "<your name>"

# d) dry run of the approved library version
.venv/bin/python -m skillforge.real run $TASK --skill 0.0.3 --dry-run --seeds 0-2

# e) real arm: robot unlocked and blue, ./run.sh stack running, bridge up, then ONE seed, slow
.venv/bin/python -m skillforge.real run $TASK --skill 0.0.3 --seeds 0-0 \
  --extrinsics runs/real/handeye/2026-11-27/T_world_cam.json --port 8765 --speed 0.05
```
`--speed` is the tool speed limit in m/s (default 0.1); start at 0.05. The `real)` block of `run.sh`
shows how to start the bridge before a trial and stop it after; copy it with `TASK` and `SKILL`
changed. Ctrl-C the runner **before** pressing the e-stop or the grey buttons (doing it mid-skill
crashes franka_interface; then restart from `./run.sh stack`).

Layout (task frame, metres): the four target spots are on the line y = 0 at x = 0.44, 0.474, 0.508
and 0.542 (34 mm apart). Fallen dominoes start in two areas centred at (0.41, -0.105) and
(0.41, 0.165). The row must fall toward +x inside the lane, x 0.39-0.61, |y| < 0.07.

## 5. What can go wrong (from the sim runs, the dry runs and the failure notes)

- **Collisions with the fixtures**: link 6 or the hand against `shelf_back` while reaching across.
  Watch the first trials with a hand on the e-stop, and lower `--speed` if the arm swings wide.
- **Force stops (20 N)**: pushing a domino into the table while standing it up, or the fingers
  landing on a neighbour. The runner ends the trial. That is the safety layer working, not a crash.
- **IK failures**: reaching the far spots with the hand tilted (the 2-domino skill hit this).
- **Dropped domino**: the pinch slips on a thin domino. A thinner real domino makes this worse.
- **A neighbour knocked over**: the skill re-stands dominoes that fell early, but on the arm this
  depends on the estimator noticing it (section 3.1).
- **The row toppling early**: the last push must start at the first domino after all four stand.

`FAILURE_NOTES.md` has the sim history of each of these and what fixed it.

## 6. If the skill needs changes

Run the same loop again in sim on the corrected task, on your own machine:
```bash
mkdir -p ~/dom_lib && cp results/2026-12-01-domino-lessons/hardware/lessons/*.json ~/dom_lib/
export SKILLFORGE_FAILURE_NOTES=$PWD/results/2026-12-01-domino-lessons/hardware/FAILURE_NOTES.md
FORGE_ENV=skillforge.real.lab_twin:make_env AGENT_ROUNDS=5 \
  scripts/domino_lessons.sh build FOUR_LAB franka_rebuild_fallen_dominoes_free ~/dom_lib scoped
```
Each round reads the failure notes and adds its own. After a real session,
`python -m skillforge.real learn <task> <session dir>` repairs its failed trials in sim
(see `run.sh learn`).

## 7. What to record for every real trial

The runner writes a session folder under `runs/real/<time>-hw-<task>/` (`episodes.jsonl`,
`real.json`, the placement picture). Keep it, and add to the team notes for each trial:
- date, who ran it, who was at the e-stop, skill version, seed, `--speed`
- the measured domino size and mass, and which gripper pads were on
- your success label (the runner asks for it) and whether the estimator agreed
- which domino failed and how: missed grasp, dropped, knocked a neighbour, did not stand, row did
  not fall, collision, force stop. A phone video of each trial helps a lot.
- every e-stop press and why

`skillforge.real learn` and `skillforge.real scoreboard` read these session folders.
