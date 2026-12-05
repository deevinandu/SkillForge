# Dominoes through the lesson library, from scratch (2026-12-01, in progress)

**Simulation only (MuJoCo, Franka Panda).** Agent: Claude Code CLI, model `claude-sonnet-5-5`.

## Task
`tasks/franka_rebuild_fallen_dominoes_free.json` = `franka_rebuild_fallen_dominoes` with the top
shelf's `ledge` flag off. Four dominoes start fallen (face down or on a side, any yaw) around the
table; the robot must stand them up, put them on their spots and topple the row away from itself.
Success: every domino **fell, was stood upright again (tilt <= 0.15 rad) and then toppled** in the
lane toward +x (`object_toppled` with `restood: true`). The shelf boards and frame stay in the scene as obstacles;
nothing in the task file points at standing dominoes up against them, so if a program uses the
shelf, the agent came up with it. Hand-written `ToppleChain`: 23/30 on the original task (Sumedha,
before the pad change; 3/3 on seeds 0-2 here), but **0/16 on this task**: its stand-up goes only
through the ledge (`LedgeStandUp`; plain `StandUp` is off by default), so there is no hand-written
program for this exact task to compare with or copy.

## Curriculum: 1 -> 2 -> 3 -> 4 dominoes
Standing four fallen dominoes up next to the shelves from nothing was too hard for two sessions
(below), so the library is built ASPIRE-style from an easier task up. Every step is the same scene
and the same test (each domino stood up, then the row toppled away from you), with one more domino,
and is shown every lesson verified so far (its lesson library starts as the previous step's):
| step | task | run | status |
|---|---|---|---|
| 1 | `franka_standup_one_domino_free` | ONE_A | done: 37/50, lesson L001 verified |
| 2 | `franka_rebuild_2_fallen_dominoes_free` | TWO_A | done (Malavika): 28/50; L003 verified, L002 refuted; `TWO_A.tgz` pushed |
| 3 | `franka_rebuild_3_fallen_dominoes_free` | THREE_A | teammate A, after `TWO_A.tgz` appears |
| 4 | `franka_rebuild_fallen_dominoes_free` | FOUR_A | teammate B, after teammate A pushes `THREE_A.tgz` |
Up to 3 agent rounds per step, stopping at 90%. After each step its archive is pushed here
(`TWO_A.tgz`, ...). Cross-arm (later): the same steps on `panda_locked_*`, shown the Franka's
library (`share_all`) vs none.

It is a relay: each step needs the previous step's library, so the steps run one after another
on three laptops (each its own Claude account), not at the same time.

**Teammate A (3 dominoes)**, once `git pull` shows `results/2026-12-01-domino-lessons/TWO_A.tgz`:
```bash
git pull && scripts/domino_lessons.sh unpack results/2026-12-01-domino-lessons/TWO_A.tgz
AGENT_ROUNDS=3 nohup scripts/domino_lessons.sh build THREE_A franka_rebuild_3_fallen_dominoes_free ~/sf_runs_dom/TWO_A/lib scoped > dom.out 2>&1 &
# when ~/sf_runs_dom/queue.log says "THREE_A done":
scripts/domino_lessons.sh pack THREE_A && cp ~/sf_runs_dom/THREE_A.tgz results/2026-12-01-domino-lessons/
git add results/2026-12-01-domino-lessons/THREE_A.tgz && git commit -m "Domino curriculum step 3 output" && git push
```
**Teammate B (4 dominoes)**, once `THREE_A.tgz` is pushed:
```bash
git pull && scripts/domino_lessons.sh unpack results/2026-12-01-domino-lessons/THREE_A.tgz
AGENT_ROUNDS=3 nohup scripts/domino_lessons.sh build FOUR_A franka_rebuild_fallen_dominoes_free ~/sf_runs_dom/THREE_A/lib scoped > dom.out 2>&1 &
# when it says "FOUR_A done": pack FOUR_A, copy, commit and push the same way
```
(A step that was cut off half way is continued with `scripts/domino_lessons.sh run NAME` after
unpacking it, with `TASK=` set to its task.)

## Protocol (`scripts/domino_lessons.sh`)
- From scratch, ASPIRE's v00: the run starts from `blank:Scratch` (holds still) and the agent sees
  only its own workspace (task.json, CONTEXT.md, REPORT.md, dev_eval). No lessons shown.
- Up to 5 agent rounds, 50 gate seeds (0-49), paired McNemar gate, target 90%.
- Each proposed lesson is re-derived blind by a fresh agent on seeds 1000-1029 and promoted only
  if that works.
- The run is split across two laptops/accounts: one person runs the first rounds, packs the run
  (`pack DOM_A`), the other unpacks it and runs the same command, which continues from the best
  version with the rounds left (`forge --from-scratch --resume-from`). A usage limit pauses the
  script, and the run continues afterwards from the best version.

### Step 2: two dominoes, shown L001 (Malavika's laptop, 2026-12-01 22:09 - 2026-12-02 00:30)
| round | gate 0-49 | |
|---|---|---|
| 0 blank | 0/50 | |
| 1 | 17/50 | accepted, +17/-0; ik_failure 31 |
| 2 | **28/50 (56%)** | accepted, +18/-7 vs round 1, p=0.02; ik_failure 20, collision 2 |
| 3 | 28/50 | no change, rejected |
- L001 (from step 1) was shown and **graded helpful 3 times** by the step-2 agents (+3/-0).
- **L003** "tilt the pinch hand further from vertical" (parameter-only, Franka): verified blind,
  17/30 vs its parent, +10/-4. Promoted.
- **L002** "re-lay a lying domino at a canonical pose first" (code, Franka): **refuted**: two blind
  attempts reached 0/30 and 3/30 (p=0.125). Not shown to later steps.
- The two lessons were verified at the same time (forge now does this by default, `--verify-parallel`).

## Who runs what (each on their own laptop and Claude account)
Setup once (about 10 minutes):
```bash
git clone https://github.com/deevinandu/SkillForge.git && cd SkillForge && git checkout track/domino-lessons
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,sim]"
.venv/bin/python -m skillforge.sim.assets
claude -p ok          # must answer (logged in to Claude Code); on a Mac also: brew install coreutils
```
Each part takes one archive in and sends one back (`scripts/domino_lessons.sh pack NAME` writes
`~/sf_runs_dom/NAME.tgz`). Keep the laptop plugged in, lid open, set not to sleep.

| part | who | needs | command (from the repo root) | send back |
|---|---|---|---|---|
| 1 | Malavika | - | `TASK=franka_standup_one_domino_free scripts/domino_lessons.sh run ONE_A` | `ONE_A.tgz` |
| 2 | teammate 2 | `ONE_A.tgz` | `scripts/domino_lessons.sh unpack results/2026-12-01-domino-lessons/ONE_A.tgz`, then `scripts/domino_lessons.sh build FOUR_A franka_rebuild_fallen_dominoes_free ~/sf_runs_dom/ONE_A/lib scoped` | `FOUR_A.tgz` |
| 3 | teammate 3 | `ONE_A.tgz` | `scripts/domino_lessons.sh unpack results/2026-12-01-domino-lessons/ONE_A.tgz`, then `build ONE_C_shareall panda_locked_standup_one_domino_free ~/sf_runs_dom/ONE_A/lib share_all`, then `build ONE_C_none panda_locked_standup_one_domino_free ~/sf_runs_dom/ONE_A/lib none` | `ONE_C_shareall.tgz`, `ONE_C_none.tgz` |
| 4 | teammate 4 | `FOUR_A.tgz` | `unpack FOUR_A.tgz`, then `build FOUR_C panda_locked_rebuild_fallen_dominoes_free ~/sf_runs_dom/FOUR_A/lib scoped` | `FOUR_C.tgz` |

Part 1's output is in the repo: `results/2026-12-01-domino-lessons/ONE_A.tgz` (the library, the
verified lesson L001 and the forge history). Parts 2 and 3 can run at the same time. Run each command with
`nohup ... > dom.out 2>&1 &` and watch `tail -f ~/sf_runs_dom/queue.log`. If a part stops early
(laptop asleep, limit), running the same `run NAME` again continues it.

## Continue it on another laptop
```bash
git clone https://github.com/deevinandu/SkillForge.git && cd SkillForge && git checkout track/domino-lessons
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,sim]"
.venv/bin/python -m skillforge.sim.assets
mkdir -p ~/sf_runs_dom && scripts/domino_lessons.sh unpack /path/to/DOM_A.tgz
nohup scripts/domino_lessons.sh run DOM_A > dom.out 2>&1 &
tail -f ~/sf_runs_dom/queue.log          # until "DOM_A done"
scripts/domino_lessons.sh pack DOM_A     # send back ~/sf_runs_dom/DOM_A.tgz
```
Keep the laptop plugged in, lid open, and set to not sleep. `claude -p ok` must answer.

## Results
### First attempt: the agent gamed the success test (kept, not counted)
With the original leaves (`restood` false), round 1 of the from-scratch run scored **41/50 (82%,
+41/-0 vs the blank)** with a program that never stands a domino up or topples anything: it picks
each fallen domino and lays it flat in the lane with its top toward +x, which is all the old test
checked (tilted, in the lane, facing +x; a domino lying down already has the tilt). Its lesson
said so outright: *"if restood is false and tilt >= min_tilt is already true at start, standing the
objects up is not needed"*. That is specification gaming, found by the agent in about seven
minutes, and the same hole is in `franka_rebuild_fallen_dominoes` (no `restood` there either: the
hand-written skill just never exploits it). The task file now requires `restood: true`; the
gamed program scores 0/12 on it. Run kept in `~/sf_runs_dom/DOM_A.spec_gamed_1201` (not committed).

### Second attempt (restood required): four dominoes from scratch, 2 rounds
| round | gate 0-49 | |
|---|---|---|
| 0 blank | 0/50 | timeout |
| 1 | 0/50 | rejected; ik_failure 50 |
| 2 | 1/50 | rejected (+1/-0, p=0.5); ik_failure 31, collision 18 |
The agent planned the right thing (pinch each domino, pitch the hand 90 degrees so it hangs
upright, place it, push the first) but grasps slipped and the sideways hand drove the arm into the
shelves and frame posts; placement and the push were never reached. No lessons (only accepted
repairs file one). Run in `~/sf_runs_dom/DOM_A` (not committed). Estimated $2.14 + $4.72 (Pro).

### Step 1: one domino, from scratch (Malavika's laptop, 2026-12-01 19:36-19:46)
| round | gate 0-49 | |
|---|---|---|
| 0 blank | 0/50 | |
| 1 | **37/50 (74%)** | accepted, +37/-0, p=7e-12; fails ik_failure 8, collision 5 |
| 2-5 | 37, 37, 33, 34 | rejected (no gain / regressions) |
**L001 verified:** a fresh agent given only the lesson text and the blank skill reached 22/30 on
seeds 1000-1029 (0/30 before, p=2e-7); promoted. The agent labelled its scope `robot:franka_panda`
(Franka only). **Copy unchanged:** the Franka's 0.0.1 run as is on the locked-joint arm scores
**24/50** (37/50 on the Franka; ik_failure 21 vs 8): the narrow wrist matters for this skill.

Round 1 wrote the whole program: pinch the lying domino from above, carry it while turning the
hand horizontal so the long axis ends up vertical, set it on the spot, release, back off and sweep
the closed gripper through its top toward +x. Dev 26/30. Its lesson (`L001 stand a lying thin
object by carrying it ...`) is being verified blind. The remaining failures are IK failures at
large domino yaw and the hand hitting `shelf_3` for dominoes on the right side.
**Rounds 4-5 were handicapped:** the agent's `sed -i` / `python` commands were refused (only
`./dev_eval` and read-only commands run in its shell), it concluded the shell was gone and
submitted untested edits. The agent instructions now say what runs and what is refused (later runs
only). One session also tried `find /` for the repo's source; refused, as intended.

## Hardware
The best program for each step, the lessons, the failure notes and step-by-step instructions for
the lab arm are in [hardware/](hardware/HANDOVER.md). Nothing has run on a real arm yet: read
section 3 of the handover first (the domino camera estimator and the real domino size are missing).
