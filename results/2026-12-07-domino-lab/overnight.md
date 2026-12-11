# Overnight: domino forges on the laptops, real-arm test in the morning (2026-12-11)

Goal: a domino skill (`franka_rebuild_fallen_dominoes_lab`, lab arm iam-bashful) to try on the real arm this
morning, for today's submission. Part 1 is for the laptops tonight; part 2 is the morning test on the lab PC.

## Part 1: tonight, on each laptop (A, B, C)

Paste into each laptop's Claude (change the letter):

> You are laptop **A**. `git pull` on track/domino-lab, then follow `results/2026-12-07-domino-lab/overnight.md`
> Part 1 exactly. Keep the laptop awake and plugged in.

1. `git pull` on `track/domino-lab`. Read `results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md` from
   "The lab arm's fingers cannot close below 17 mm" to the end: what the twin now models (bare pads, a 17 mm
   finger gap, camera height error, motion limits, wrist guard at j6 2.70) and what real trials 6-13 showed.
2. Stop any forge still running: let its current round finish if it is within ~15 min of the end, then
   `pkill -f run_forge.sh`.
3. Start the overnight forge (8 rounds, ~8 h) from the most advanced code, `skills/lab_cell_tilt_D1.py`
   (never closes unless the hand reached the grasp point; finger direction from the arm's posture; up to
   0.5 rad tilt toward the base), with your laptop's focus:

| Laptop | L | Focus (append to `<L>/FAILURE_NOTES.md`) |
| --- | --- | --- |
| A | `runs/night_A` | FOCUS: reach domino_4 near the base (x 0.36, y 0.11) without pinning j6 (cap 2.60) or j4 (-3.0): approach from farther out or leaning toward the base, or first slide it outward to x >= 0.40 with the closed fingers. Never close in the air. |
| B | `runs/night_B` | FOCUS: the collisions with the shelves and table during carry, stand and push (43-44/50 of the twin's failures). Find which link hits what, and plan clear paths. |
| C | `runs/night_C` | FOCUS: grasp slips and narrow-side dominoes: pinch only across the 25.6 mm width or end to end (50.8 mm); tip narrow-side dominoes flat when easier; a close at ~0 is a miss. |

   With only ONE laptop, run A.

```bash
L=runs/night_A   # B / C on the other laptops
mkdir -p $L && cp results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md $L/FAILURE_NOTES.md
echo "<the focus paragraph from the table>" >> $L/FAILURE_NOTES.md
NOTES=results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md \
LESSONS=results/2026-12-07-domino-lab/forge_state/lessons \
TASK=franka_rebuild_fallen_dominoes_lab ENV=lab MODEL=claude-opus-5-5 \
ROUNDS=8 TARGET=0.9 TIMEOUT=5400 SKILLFORGE_AGENT_TIMEOUT=5400 \
SKILLFORGE_SANDBOX_WORKERS=<CPU cores minus 2> \
SEED=results/2026-12-07-domino-lab/skills/lab_cell_tilt_D1.py:Scratch L=$L \
nohup results/2026-12-07-domino-lab/run_forge.sh > $L/forge.log 2>&1 &
```

   Progress: `grep -E "^round|stopped" $L/forge.log`.

4. Push (as `malavikm <malavikm@andrew.cmu.edu>`, no `Co-Authored-By` lines, `git pull --rebase` first; if
   `LAPTOP_RESULTS.md` conflicts keep every line from both sides; never edit `src/`, `tests/`, `tasks/`, never
   hand-edit skill logic):
   - **After every round, accepted or not**, copy the round's skill to
     `results/2026-12-07-domino-lab/skills/lab_cell_night_<A|B|C>_r<round>.py`. Accepted rounds come from
     `$L/library/franka_rebuild_fallen_dominoes_lab/<version>/skill.py`; rejected ones from the newest
     `$L/claude_code/franka_rebuild_fallen_dominoes_lab/<stamp>/skill.py`. Set its `version` line to
     `"0.3.<round>.<A|B|C>"`, and append to `results/2026-12-07-domino-lab/LAPTOP_RESULTS.md`:
     `<A|B|C> r<round>: <k>/50 accepted|rejected; <the agent's one-line change>; arrive guard kept: yes/no`.
     Rejected rounds are pushed too tonight: on the real arm a low twin score has still done useful work.
   - At the end (or when the forge stops), append the agent's notes for every round to `LAPTOP_RESULTS.md`
     under `## laptop <A|B|C> overnight`.

## Part 2: the morning, on the lab PC

1. Control PC: desk in Chrome, unlock the arm, start the stack
   (`bash bash_scripts/start_control_pc.sh -u student -i iam-bashful -p <password>` in `~/Documents/frankapy`).
   Ready when `rostopic echo -n1 /franka_interface_status_publisher_node_1/franka_interface_status` shows
   `is_ready: True`.
2. Home: `./reset.sh` (someone at the e-stop; it homes the gripper and checks it opens to ~80 mm).
3. `git pull`. Read `LAPTOP_RESULTS.md`. Pick the skill to try:
   1. the best ACCEPTED round, if any;
   2. otherwise the newest round that kept the arrive guard and whose agent says it reaches domino_4;
   3. otherwise `skills/lab_cell_tilt_D1.py` (never tried on the arm).
   Register it on the lab twin (bar 0 for a data run):
   `python -m skillforge.real register tasks/franka_rebuild_fallen_dominoes_lab.json --skill-file <file>:Scratch --version <version> --env skillforge.real.lab_twin:make_env_bashful --seeds 0-49 --min-lower 0.0`
   (`--min-lower 0.25` for a skill that should pass the normal bar).
4. Camera check: `python -m skillforge.real camera --extrinsics results/2026-12-07-domino-lab/lab_camera/T_world_cam.json --width 1280 --height 720 --out runs/real/camera/<stamp>`.
   If no frame arrives, reset the D415 (`pyrealsense2`: `rs.context().query_devices()[0].hardware_reset()`), wait 8 s, retry.
5. Place the dominoes for seed 20: D1 FLAT at (0.439, 0.147); D2 (0.397, -0.105), D3 (0.482, -0.105) and
   D4 (0.353, 0.133) on their LONG NARROW SIDE (26 mm tall). The runner's placement prompts give the angles.
6. Run: `results/2026-12-07-domino-lab/hardware_run.sh "malavikm" <file>:Scratch 20`, someone at the e-stop.
   Watch `runs/real/<session>/live.log` and `live.jpg` while it runs. To stop: e-stop, then Ctrl+C, and keep the
   window open until it says the record was written (the video takes ~1 min).
7. Label it at the prompt. Copy the text records into `results/2026-12-07-domino-lab/real_trials/2026-12-11/`
   and the findings into `forge_state/FAILURE_NOTES.md`, then push.

## Known state at 01:45

- Real trials 12-13: with the wrist fix nothing swung or shook; domino_4 near the base is the blocker; trial 12
  picked and stood one domino. The camera now follows a domino held end to end.
- Every domino skill so far scores 0-1/50 in the lab twin; the real arm has done better than that predicts.
- The lab PC's run D (rounds 2-4 of 4) runs on until ~04:00; its results stay on the lab PC (not pushed).
- The arm was left stopped where trial 13 ended (not homed): home it first in the morning.
