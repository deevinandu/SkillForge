> Superseded by `overnight.md` in this folder (01:45): follow that file instead.

# Overnight domino forges on the laptops, 2026-12-11 (after 01:40)

For the Claude sessions on laptops A, B and C. The operator has left the lab; the arm is stopped. Goal by
morning: a domino skill that is worth a real trial for the submission later on 2026-12-11.

## What the real arm showed tonight (trials 12 and 13: read before anything else)

- The wrist fix works on the real arm: with j6 capped at 2.60 nothing swung, froze or shook.
- domino_4 starts near the base (x 0.36, y 0.11). With j6 held at 2.60 and j4 at its -3.00 limit, the hand
  could NOT get down to it: the skill closed 6-12 cm above the table, or wandered to (0.28, -0.05) near the
  base and closed there, on air, again and again. Once (trial 12) it did reach it, pinched it end to end
  (pads ~50 mm), carried it and stood it up, ~6 cm short of its spot.
- After that carry the camera's record of domino_4 never moved (perception only counted a width hold).
  That is fixed now (a length hold counts too).
- The real arm did BETTER than the twin predicts: trial 12's code scores 0/50 in the lab twin (mostly
  collisions) but picked and stood a domino for real. Lab-twin scores near 0 are not the whole story.
- The lab PC's run D (round 1, `skills/lab_cell_tilt_D1.py`) found the same failure in the twin and added
  `ARRIVE_GUARD` (never close unless the hand reached the grasp point), `RELAY_FLIP` (finger direction
  from the current posture) and 0.5 rad tilts toward the base. Rejected at 0/50, but it is the most
  advanced code for the real failure. It has not been tried on the arm.
- All of it is in `forge_state/FAILURE_NOTES.md` (pull first).

## Overnight plan

1. `git pull` on `track/domino-lab`.
2. If your forge is still running, let its current round finish, then stop it (`pkill -f run_forge.sh`).
   If it has stopped, go on.
3. Restart with the newest code and notes, **ROUNDS=8** (runs ~8 h), a NEW `L`, and your focus:

| Laptop | SEED | L | Focus paragraph (append to `<L>/FAILURE_NOTES.md` before starting) |
| --- | --- | --- | --- |
| A | `results/2026-12-07-domino-lab/skills/lab_cell_tilt_D1.py:Scratch` | `runs/night_A` | "FOCUS: reach domino_4 near the base without pinning j6 or j4: approach it from farther out or with the hand leaning toward the base, or first slide it outward (to x >= 0.40) with the closed fingers. Never close unless the hand reached the grasp point." |
| B | `results/2026-12-07-domino-lab/skills/lab_cell_tilt_D1.py:Scratch` | `runs/night_B` | "FOCUS: collisions with the shelves and table during carry, stand and push (43-44/50 of the twin's failures). Find which link hits what and plan clear paths." |
| C | `results/2026-12-07-domino-lab/skills/lab_cell_tilt_D1.py:Scratch` | `runs/night_C` | "FOCUS: grasp slips and narrow-side dominoes: pinch only across the 25.6 mm width or end to end (50.8 mm); tip narrow-side dominoes flat when that is easier; a close at ~0 is a miss." |

```bash
mkdir -p <L> && cp results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md <L>/FAILURE_NOTES.md
echo "<your focus paragraph>" >> <L>/FAILURE_NOTES.md
NOTES=results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md \
LESSONS=results/2026-12-07-domino-lab/forge_state/lessons \
TASK=franka_rebuild_fallen_dominoes_lab ENV=lab MODEL=claude-opus-5-5 \
ROUNDS=8 TARGET=0.9 TIMEOUT=5400 SKILLFORGE_AGENT_TIMEOUT=5400 \
SKILLFORGE_SANDBOX_WORKERS=<CPU cores minus 2> \
SEED=results/2026-12-07-domino-lab/skills/lab_cell_tilt_D1.py:Scratch L=<L> \
nohup results/2026-12-07-domino-lab/run_forge.sh > <L>/forge.log 2>&1 &
```

Keep the laptop awake and plugged in (disable sleep/suspend).

## Pushing results (same rules as before)

- After each ACCEPTED round: copy that version's `skill.py` from `<L>/library/franka_rebuild_fallen_dominoes_lab/<version>/`
  to `results/2026-12-07-domino-lab/skills/lab_cell_night_<A|B|C>.py` (overwrite), set its `version` line to
  `"0.3.<round>.<A|B|C>"`, and append one line to `results/2026-12-07-domino-lab/LAPTOP_RESULTS.md`.
- Also once, at the end of the night (or when the forge stops): append the agent's notes for every round
  (the "Change / Why it still fails / next" entries from `<L>/FAILURE_NOTES.md`) to `LAPTOP_RESULTS.md`
  under a heading `## laptop <A|B|C> overnight`.
- Commit as `malavikm <malavikm@andrew.cmu.edu>`, no `Co-Authored-By` lines, `git pull --rebase` before
  `git push`, and keep every line on both sides if `LAPTOP_RESULTS.md` conflicts.
- Do not edit `src/`, `tests/` or `tasks/`, and do not hand-edit skill logic.

## In the morning

The lab PC registers the best pushed skill on its lab twin; the operator runs it on the arm. Prefer a skill
that never closes in the air and reaches domino_4, even at a low twin score: the real arm has done better
than the twin tonight.
