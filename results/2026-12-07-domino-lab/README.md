# Lying dominoes on the new lab arm: state on 2026-12-07 and what to do next

Branch `track/domino-lab`. Read this whole page before changing anything. Two jobs:
**A0 + A. tonight, on a laptop:** the skill forge on the corrected twin (A0, start it first), and a perception lesson library for the domino estimator (A, option 2).
**B. tomorrow morning, in the lab:** one real trial, with `hardware_run.sh`.

## Overnight 2026-12-09 -> 12-10 (laptop), then the morning trial: START HERE

**Real trials on 2026-12-09 (lab PC, seed layouts placed by hand, 0.05 m/s), all failures, each fed back into the twin:**
1. `lab_cell_0.1.1` seed 3: the wrist shook at j6 ~3 rad (singularity), e-stopped. -> `WristGuard` in the safety layer and the twins.
2. `lab_cell_0.1.2` seed 28: franka-interface's BOTTOM virtual wall ended the skill (flange 8.4 cm, tilted pinch), no contact. -> franka walls in the twins.
3. `lab_cell_0.1.3` seed 20: no wall stop, no shake. It HELD domino_4 (finger width 8 mm) and released it on purpose, because the camera estimate said the domino was still on the table; the estimator then swapped records and reported a ghost near the right shelves; the hand swept there at up to 0.37 m/s and hit the lowest shelf (31 N force stop). Also, all four dominoes had been laid FLAT where the seed wanted three on the narrow side.
   -> fixes (human-owned infrastructure, not the skill): `Safety.limit_joints` now holds JOINT targets to the tool-speed limit (`safety:ee_speed`; it applied only to ee-mode actions); the placement check also compares which face is down (`lying_mismatch`); the trial GIF is downscaled (the runner died writing a 356 MB GIF before saving records, trials 2 and 3; both reconstructed by hand, `reconstructed: true`).
   -> the skill and the estimator are left to the agents: next skill forge on the CAMERA twin (the skill sees camera estimates, as on the arm), estimator problems (ghosts, a narrow-side domino read as flat) to the perception forge.

**Forge results (lab PC):** Opus on the lab twin with walls + wrist guard: 0.1.2 -> 16/50 -> **32/50** (`skills/lab_cell_0.1.4.py` = that run's best, version renamed). On the CAMERA twin the same skill scores **0/50** (collision 40, ik_failure 7, grasp_slip 3), matching real trial 3. A camera-twin Opus forge from it was running at push time: see `forge_state/STATUS.md`.

**`forge_state/`** = everything the next run needs to continue rather than restart: `best_skill.py` (the best skill so far), `FAILURE_NOTES.md` (the full notes history: sim, lab-cell rounds, all real trials, every agent round), `lessons/` (the 9 lessons, with their verify status). Runs carry this forward via `run_forge.sh`'s `SEED`, `NOTES` and `LESSONS`.

**2026-12-10 (laptop):** the camera-twin forge below was started at 10:01 and stopped at 10:40 (no new version). The cause of the camera-twin and real-trial-3 failures was found by hand: the skill holds a lying domino across its LENGTH (~45 mm) and the domino perception only counts a hold at its WIDTH (20-31 mm), so the camera estimate never leaves the table, the skill decides the pick failed and opens the hand; slips and shelf collisions follow. Details and fix options at the end of `forge_state/FAILURE_NOTES.md`; restart the forge with the same command (it reads that).

**Laptop, tonight (one command, runs for hours; Opus rounds take 45-90 min on the camera twin, so TIMEOUT=6000):**
```bash
cd ~/SkillForge && git checkout track/domino-lab && git pull
S=results/2026-12-07-domino-lab/forge_state
ENV=camera MODEL=claude-opus-5-5 ROUNDS=5 TIMEOUT=6000 SEED=$S/best_skill.py:Scratch \
  NOTES=$S/FAILURE_NOTES.md LESSONS=$S/lessons L=$PWD/runs/forge_camera_night \
  nohup results/2026-12-07-domino-lab/run_forge.sh > runs/forge_camera_night.log 2>&1 &
grep "^round" runs/forge_camera_night.log   # progress; round 0 = the seed on 50 camera-twin seeds
```
**Morning (laptop, before going to the lab):** take the best version of `runs/forge_camera_night/library/franka_rebuild_fallen_dominoes_lab/`, copy its `skill.py` to `results/2026-12-07-domino-lab/skills/lab_cell_0.2.0.py`, set its class attribute `version = "0.2.0"` (the lab PC already holds 0.1.0, 0.1.2 and 0.1.3: `hardware_run.sh` refuses a version that holds different code), refresh `forge_state/` from `runs/forge_camera_night` (FAILURE_NOTES.md, lib/*.json, best skill), note the scores here, commit, push.
**Lab:** `git pull`, start the stack, unlock (blue), then `results/2026-12-07-domino-lab/hardware_run.sh "malavikm" results/2026-12-07-domino-lab/skills/lab_cell_0.2.0.py:Scratch <seed>`. The runner says where each domino goes and which face is down, and checks both with the camera; press `f` only if the depth agrees and the estimator does not.
Only if the camera-twin score is above 0 is a real trial informative; a 0/50 skill will fail as trial 3 did.

## Tonight (2026-12-09): what to run on the arm, and what the laptop found

**Results of A0 and A (laptop, 2026-12-08/09):**
- A0, skill forge on the corrected lab twin: **`skills/lab_cell_0.1.1.py` (class `Scratch`) scores 27/50 = 54% (95% CI 40-67%) on `lab_twin:make_env_bashful`, seeds 0-49; `four_dominoes_v0.0.3` scored 0/50.** It waits for the slow gripper to close (measured finger width) and keeps wider margins to the shelves. Failures: collision 15, grasp_slip 5, object_dropped 2, sim_artifact 1. That clears the gate above ("clearly beats 0/10").
  - Seeds 0-34 on the lab twin: succeed 3, 6, 8, 9, 10, 11, 14, 16, 17, 18, 20, 22, 26, 30, 32; fail 0, 1, 2, 4, 5, 7, 12, 13, 15, 19, 21, 23, 24, 25, 27, 28, 29, 31, 33, 34.
- **Caveat, read it: on the camera twin (what the arm sees through the D415) the same skill scored 0/10 (seeds 0-9) and 0/50 in a 4-round camera forge.** One cause was found and fixed on 2026-12-09 (below); the rest is a slip of the first, side-lying domino at the lift, then shelf/table collisions on the retries. So expect tonight's real trial to fail at the first grasp or the retry; it is still the best thing to run, and its session is what `learn` needs.
- A, perception library: `src/skillforge/real/dominoes.py` is now the library's estimator (`perception_lessons/`, `domino_score.py`, `domino_perception_forge.py`): camera twin held-out frames 62% -> 89% good, phantoms 541 -> 6, real probe frame 4/4. Revert with `git checkout 30dbd7f -- src/skillforge/real/dominoes.py` if it misbehaves on the real camera.
- 2026-12-09 fix in `DominoTablePerception._holding`: a hold is booked only once the finger width has stopped inside the domino-width band; before, every close (also on air) booked one as the fingers passed 20-30 mm, the slipped domino's record rode up with the hand, and the skill grasped air 11-43 cm above it. On the real arm the width reading refreshes every 0.3-0.4 s, so a stale reading can still look "stopped": watch the first close.
  After the fix, camera twin seeds 0-9: still 0/10 (collision 9, grasp_slip 1): the fix removes the grasping-at-air loop, not the first slip.

**Cans:** the can pyramid is set up for this arm too: `results/2026-12-09-cans-bashful/README.md` (lab twin 48/50, camera twin 23/30, one command).

**Tonight, on the lab PC (that is all):**
```bash
cd ~/Echo_Project/SkillForge && git checkout track/domino-lab && git pull
# Desk: ssh -X student@iam-bashful, then google-chrome --disable-gpu https://172.16.0.2 -> unlock (blue)
results/2026-12-07-domino-lab/hardware_run.sh "malavikm" results/2026-12-07-domino-lab/skills/lab_cell_0.1.1.py:Scratch 3
results/2026-12-07-domino-lab/hardware_run.sh "malavikm" results/2026-12-07-domino-lab/skills/lab_cell_0.1.1.py:Scratch 6   # second trial
```
Seed 3 and 6 are start layouts the skill solves on the lab twin (seed 3: three flat, one on its side). The script registers (bar 0.25; the skill's lower bound 0.40 passes), asks you to approve, dry-runs seeds 0-2 in sim (it does not stop on dry-run failures, that is expected), homes the arm and runs one trial at 0.05 m/s. Lay the dominoes where the runner says; label the trial when it asks. Ctrl-C before the e-stop. Watch the left shelf and right shelf 2.

**After the trial (optional, any machine with the session folder): repair from the real failure, with every earlier failure note and fix shown to the agent:**
```bash
export SKILLFORGE_FAILURE_NOTES=$PWD/results/2026-12-07-domino-lab/FAILURE_NOTES_seed.md SKILLFORGE_SANDBOX_MAX_MEMORY_GB=64 MUJOCO_GL=egl
.venv/bin/python -m skillforge.real learn franka_rebuild_fallen_dominoes_lab runs/real/<session> --improver claude-code \
    --env skillforge.real.camera_twin:make_env_bashful --rounds 3
```
Or a camera-twin forge from 0.1.1 (hours): `ENV=camera ROUNDS=4 TIMEOUT=6000 SEED=results/2026-12-07-domino-lab/skills/lab_cell_0.1.1.py:Scratch results/2026-12-07-domino-lab/run_forge.sh > runs/forge_camera2.log 2>&1 &`.
`FAILURE_NOTES_seed.md` now holds every round's notes from both forges (what was tried and must not be repeated) plus the 2026-12-09 measurement; every new run starts from it. **The camera twin needs `SKILLFORGE_SANDBOX_MAX_MEMORY_GB=64`** (the sandbox's default memory cap breaks EGL rendering: OpenBLAS/EGL errors, every episode a crash).

## What is true now (measured, not assumed)

| Item | Value | How it was measured |
|---|---|---|
| Arm | new Franka, control PC `iam-bashful` (not `iam-sleepy`, which `run.sh` still names) | |
| Camera | D415 on its new wall mount, `lab_camera/T_world_cam.json`, 1280x720 | hand-eye 2026-11-30, 21 pairs, 1.76 mm rms |
| Camera vs arm | x -4..+9 mm, y +1..+4 mm (arm higher) | guide-mode probe of 4 lying dominoes, `probe_2026-12-07.json` |
| Camera height | raised 8.3 mm so the table plane is z 0 (`T_world_cam_raw.json` = before) | table plane fit at z -0.0083; probe + 9.8 mm sim fingertip offset put the table at z ~0.000 |
| Lying dominoes on the real camera | 770-1000 depth points each, 1 mm repeat, long axis right | 2 frames, `runs/real/camera/20261207-*` (lab PC only) |
| Gripper | starts ~0.3 s after a close command, then ~35-40 mm/s; width reading refreshes every 0.3-0.4 s | 2026-11-30 trial log on this arm |
| Cell | right: 3 shelves, tops 14.5 / 34.3 / 54.2 cm, y -0.28..-0.45, x -0.20..0.61. Left: 1 shelf, top 12.5 cm, y +0.31..+0.45. Table x 0..0.745, y +-0.55 | tape measure + the depth image |
| Dominoes | 50.87 x 25.6 x 16.2 mm, 24 g | calipers, scale |

All of it is in `tasks/franka_rebuild_fallen_dominoes_lab.json` and two env factories:
- `skillforge.real.lab_twin:make_env_bashful`: the lab twin with this arm's gripper (`BASHFUL_GRIP`).
- `skillforge.real.camera_twin:make_env_bashful`: the same seen through the calibrated camera at
  1280x720 (its principal point included) and the real `DominoEstimator`. Rendered over the real
  frame, the twin's dominoes, table edges and shelf line up (checked with the probe positions).

Known gaps of the twin: the real table starts ~0.19 m in front of the base (the contract needs
`back >= 0`, so the twin's table starts at the base); the shelves' backs are modelled as solid
panels (really aluminium extrusion: more conservative); the left shelf's length along x is assumed
equal to the right one's.

Skill status: `four_dominoes_v0.0.3` (Malavika's best, 42/50 in the plain sim) gets **0/10** on
`lab_twin:make_env_bashful` (5 grasp misses: it lifts before this arm's slow fingers close; 2
left-shelf and 1 right-shelf collisions; 2 hand-domino). It is NOT fit for the arm. The skill forge
on the corrected twin (job A0 below) has to fix that; the perception library (job A) does not, it
only makes the camera's estimates better. The lab PC is switched off overnight: both jobs run on
the laptop.

## A0. Skill forge on the corrected twin (laptop, start this FIRST, it runs for hours)

```bash
ENV=lab ROUNDS=6 results/2026-12-07-domino-lab/run_forge.sh > runs/forge_lab_cell.log 2>&1 &
```
5 agent rounds on `lab_twin:make_env_bashful` from `four_dominoes_v0.0.3`, failure notes on
(`FAILURE_NOTES_seed.md` -> `runs/forge_lab_cell/FAILURE_NOTES.md`, the agent reads and extends
them), output `runs/forge_lab_cell/` (gitignored). `SKILLFORGE_SANDBOX_WORKERS` = parallel
evaluations (default 8; lower it on a small laptop). Uses the Claude Code login (`claude -p ok`
must answer). Progress: `grep '^round' runs/forge_lab_cell/forge/*/history.json` or the log.
Optional afterwards, slower: `ENV=camera ROUNDS=4 TIMEOUT=6000 SEED=<best skill.py:Scratch> ...run_forge.sh`.

When it stops, put the best version in the repo so the lab PC gets it (`runs/` is not in git):
```bash
.venv/bin/python - <<'PY'
from skillforge.agents import SkillLibrary
lib = SkillLibrary("runs/forge_lab_cell/library"); t = "franka_rebuild_fallen_dominoes_lab"
src, rep = lib.best(t); print(src.version, rep.success_rate, f"{lib._dir(t, src.version)}/skill.py")
PY
mkdir -p results/2026-12-07-domino-lab/skills
cp <that skill.py> results/2026-12-07-domino-lab/skills/lab_cell_<version>.py
git add results/2026-12-07-domino-lab/skills && git commit -m "lab-cell skill <version>: <rate> on the corrected lab twin" && git push
```
Only worth taking to the arm if it clearly beats 0/10 on the corrected lab twin. Add a line with
its score and main failures to this README.

## A. Perception lesson library (laptop)

Goal: the same loop as the skill library (agent changes code -> gated on held-out scores ->
lessons filed and verified blind), but the code is the domino estimator and the score is perception
error, not task success.

1. Setup: `git checkout track/domino-lab`, `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev,sim]'`,
   `export MUJOCO_GL=egl` (or `osmesa` without a GPU). The MuJoCo menagerie fetch needs git >= 2.27.
2. Scorer (new, e.g. `src/skillforge/perception/domino_score.py` or under `real/`): for seeds,
   reset `camera_twin:make_env_bashful` on the lab-cell task, render the camera (`env.frames.capture(CAMERA)`),
   run the estimator under test on the frame, and compare with the TRUE sim poses
   (`env._mujoco().data.xpos/xquat`): position error, yaw error (modulo pi for a lying domino),
   tilt class (standing / leaning / lying), missed and phantom detections. Include frames mid-task
   (a skill moving the dominoes, the hand over them) as well as start layouts: on the twin the errors
   so far were at the start, near the image edge (seed 1 domino_4: 14 mm; seed 2 domino_4: 20 mm and
   66 deg; seed 1 domino_2: 35 deg yaw) — see `start_at` in `real/dominoes.py`.
3. Real held-out check: `probe_2026-12-07.json` (arm positions of 4 lying dominoes: fingertips on
   each top centre; labels near/far x left/right of the robot) + the matching real frame
   `real_frame_probe.npz` (rgb, depth in metres, K, and T_world_cam = the RAW calibration: use
   `lab_camera/T_world_cam.json`, the corrected one, when you back-project it).
4. Improver: the existing claude-code improver and lesson store are written for skills
   (`contracts.SkillImprover`; contracts are frozen). Either a thin adapter that presents the
   estimator's parameters/code as the "skill" being improved and the scorer as its evaluation, or
   a contract request in HANDOVER.md. Scope lessons to the camera ("perception:d415-lab-wall"), not
   to the robot.
5. Keep `DominoEstimator`'s interface (`reset`, `start_at`, `detect`, `estimate`) and the tests in
   `tests/test_real_dominoes.py` passing; `min_points` is 100 now (glare/tape blobs on the real
   camera are 17-58 points).
6. Push the result to `track/domino-lab` before the morning; the lab PC pulls it (step B0).

## B. Tomorrow morning in the lab

B0. On the lab PC: `cd ~/Echo_Project/SkillForge && git pull` (gets the laptop's skill in
`results/2026-12-07-domino-lab/skills/` and any estimator changes). The lab PC's `.venv` already
exists.

B1. Desk: unlock the arm (blue). Desk is reached from the lab PC with `ssh -X student@iam-bashful`
then `google-chrome --disable-gpu https://172.16.0.2`.

B2. One command:
```bash
results/2026-12-07-domino-lab/hardware_run.sh "<your name>" results/2026-12-07-domino-lab/skills/lab_cell_0.1.1.py:Scratch 3   # seed 3 (see 'Tonight' above)
results/2026-12-07-domino-lab/hardware_run.sh "<your name>" results/2026-12-07-domino-lab/skills/lab_cell_0.1.1.py:Scratch 6   # seed 6
```
It checks franka-interface (starts the stack if needed), registers the skill on the lab-cell twin
(bar `MIN_LOWER`, default 0.25), asks you to approve it, dry-runs it, homes the arm, starts the
bridge and runs one trial at 0.05 m/s. The runner then asks you to lay each domino at x, y,
"LYING FLAT / ON ITS NARROW SIDE, long side pointing N deg", and checks each with the camera
(`f` accepts one as placed if the camera disagrees). After the trial it asks for your label.

B3. Watch the left shelf (12.5 cm, close to the left start area) and right shelf 2. Ctrl-C the
script before pressing the e-stop. Keep the session folder (`runs/real/<time>-hw-...`).

If the forge produced nothing clearly better than 0.0.3's 0/10 on the lab-cell twin, do not go to
the arm: 0.0.3 lifts before this gripper closes. Run the forge longer or fix the grasp wait by hand first.
