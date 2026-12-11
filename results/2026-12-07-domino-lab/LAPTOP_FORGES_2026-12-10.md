# Domino forges on three laptops, night of 2026-12-10

You are one of three laptops (A, B or C) running a domino forge in parallel. The operator tells you which.
Deadline: the domino task (`franka_rebuild_fallen_dominoes_lab`, lab arm iam-bashful) must be ready for a
real trial by 2026-12-11. The can pyramid already works on the real arm (trials 4 and 5).

## Before you start

1. `git pull` on `track/domino-lab` (needs commit `395480f` or later).
2. Read `results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md`, at least the sections from
   "The lab arm's fingers cannot close below 17 mm" to the end. What changed today, all already built into
   the lab twin (`skillforge.real.lab_twin:make_env_bashful`):
   - bare rigid fingertips (no foam);
   - the fingers stop **17 mm apart** at a reading of 0, so a domino's 16.2 mm thickness can never be
     pinched (pinch its 25.6 mm width; read widths as reading + 17 mm);
   - the camera's height error is drawn per episode;
   - the lab motion limits (0.4 rad/s joints, 0.1 m/s tool);
   - **wrist guard at j6 2.70** (every bad real run held j6 at 2.70-2.80);
   - **every domino spot is reachable within that limit with the hand tilted ~0.3 rad TOWARD the base**
     (j6 2.23-2.43). Tilting away from the base needs j6 > 2.9. The last forge round wrongly concluded
     domino_4's spot was unreachable.
3. Do not edit anything under `src/`, `tests/` or `tasks/`, and do not hand-edit skill logic. The lab PC
   owns the twin and the runner, and the forge's agent writes the skill.

## Run

Same command on every laptop; only `SEED` and `L` differ.

| Laptop | SEED | L |
| --- | --- | --- |
| A | `results/2026-12-07-domino-lab/skills/lab_cell_0.1.7.py:Scratch` | `runs/forge_tilt_A` |
| B | `results/2026-12-07-domino-lab/skills/lab_cell_0.1.6.py:Scratch` | `runs/forge_tilt_B` |
| C | `results/2026-12-07-domino-lab/skills/lab_cell_0.1.5.py:Scratch` | `runs/forge_tilt_C` |

```bash
NOTES=results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md \
LESSONS=results/2026-12-07-domino-lab/forge_state/lessons \
TASK=franka_rebuild_fallen_dominoes_lab ENV=lab MODEL=claude-opus-5-5 \
ROUNDS=4 TARGET=0.9 TIMEOUT=5400 SKILLFORGE_AGENT_TIMEOUT=5400 \
SKILLFORGE_SANDBOX_WORKERS=<your CPU cores minus 2> \
SEED=<from the table> L=<from the table> \
nohup results/2026-12-07-domino-lab/run_forge.sh > <L>/forge.log 2>&1 &
```

Use `ENV=lab`, not `camera`: the camera twin takes ~1.5 h a round, too slow for tonight. Expect ~1 h per
round. Check progress with `grep -E "^round|stopped" <L>/forge.log`.

## When a round is ACCEPTED (it passes the gate)

Copy the accepted version's `skill.py` from `<L>/library/franka_rebuild_fallen_dominoes_lab/<version>/` to
`results/2026-12-07-domino-lab/skills/lab_cell_tilt_<A|B|C>.py`, overwriting your earlier one, and set its
`version` line to `"0.2.<round>.<A|B|C>"`. Then commit and push **only that file** and a one-line entry in
`results/2026-12-07-domino-lab/LAPTOP_RESULTS.md` (append:
`<A|B|C> round <n>: <k>/50, <one-line what changed>`).

- Commit as `malavikm <malavikm@andrew.cmu.edu>`: `git -c user.name=malavikm -c user.email=malavikm@andrew.cmu.edu commit ...`
- No `Co-Authored-By` or other Claude attribution lines in commit messages.
- `git pull --rebase` right before `git push`. If `LAPTOP_RESULTS.md` conflicts, keep every line from both sides.
- Rejected rounds: push nothing. The forge carries their notes into its next round by itself.

## Report to the operator after each round

The round's score (`k/50`), accepted or rejected, the main failure tags, and one sentence from the agent's
rationale. The lab PC registers the best pushed skill on its own lab twin and runs it on the arm.

## UPDATE 00:15: laptops B and C, restart from the most advanced code

Seeds 0.1.6 and 0.1.5 lack two fixes (no thickness pinch from 0.1.7, and the wrist fix from the lab PC's
round 2), so their first round would redo them. Stop your forge (`pkill -f run_forge.sh`, then
`pkill -f "skillforge"` for its workers), `git pull`, and restart with
`SEED=results/2026-12-07-domino-lab/skills/lab_cell_tilt_D_seed.py:Scratch` and a NEW `L`
(`runs/forge_tilt_B2` / `runs/forge_tilt_C2`). The notes in `forge_state/FAILURE_NOTES.md` now include the lab
PC's rounds 1-2. Before starting, append your focus paragraph to `<L>/FAILURE_NOTES.md`
(create `<L>` and copy the notes file there first; `run_forge.sh` keeps an existing one):

- **B, focus: collisions.** "FOCUS FOR THIS RUN: 44/50 failures are collisions (shelves and table) once the
  wrist stays under 2.70. Find which links hit what and when (carry, stand, push), and plan paths that keep
  the elbow and hand clear, using the hand tilted ~0.3 rad toward the base."
- **C, focus: slips and narrow-side dominoes.** "FOCUS FOR THIS RUN: grasp slips and dominoes on their narrow
  side. Pinch only across the 25.6 mm width (reads ~8.6 mm); tip narrow-side dominoes flat first; treat a
  close at ~0 as a miss on a narrow-side domino."

Laptop A: keep running (0.1.7 is one fix behind; it is already well into its round).
