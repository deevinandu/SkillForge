# Lying dominoes on the new lab arm: state on 2026-12-07 and what to do next

Branch `track/domino-lab`. Read this whole page before changing anything. Two jobs:
**A0 + A. tonight, on a laptop:** the skill forge on the corrected twin (A0, start it first), and a perception lesson library for the domino estimator (A, option 2).
**B. tomorrow morning, in the lab:** one real trial, with `hardware_run.sh`.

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
results/2026-12-07-domino-lab/hardware_run.sh "<your name>" results/2026-12-07-domino-lab/skills/lab_cell_<version>.py:Scratch     # seed 0
results/2026-12-07-domino-lab/hardware_run.sh "<your name>" results/2026-12-07-domino-lab/skills/lab_cell_<version>.py:Scratch 1   # seed 1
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
