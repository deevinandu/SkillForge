# Mug hanging: building the lesson library in sim (2026-11-29, overnight)

**Everything here is simulation (MuJoCo). Nothing ran on a real arm.** Robot A is the Franka
Panda. Robot C is the `franka_panda_locked` profile: the same Panda with joint 3 held at home (a
6-DoF arm) and joint 7 narrowed to +-1.6 rad around home. It is a **weak stand-in for a different
arm type** (same links, hand and gripper), as PROJECT.md says; label it so in any report.

Improver: Claude Code CLI on the Pro login, model `claude-sonnet-5-5`. Gate: paired one-sided
McNemar on gate seeds 0-99, alpha 0.1. Held-out seeds 5000-5199. Dev seeds (the agent's own) are
separate. Dollar figures are the CLI's estimate; on Pro they count against the usage limit, not
billed.

## What was added
- `skills/hang_mug_naive.py` `HangMugNaive` 0.0.1: HangMug with the two decisions that make
  hanging work removed (grasp ignores the handle; mug never turned toward the peg).
- `skills/blank.py` and `skillforge forge --from-scratch`: start from a skill that holds still,
  and the agent writes the first program itself, as ASPIRE's actor writes `v00` from the task and
  the allowed API. The agent is told not to read anything outside its workspace (ASPIRE: "do not
  read external baseline code"); workspaces live outside the repo (no repo CLAUDE.md, no
  HangMug source). **Checked from the session logs: no tool call touched a path outside the
  workspace** (runs A, B).
- `sim/robots.py` `PandaLockedProfile`, source `menagerie:franka_emika_panda#locked` ("#variant"
  picks a profile, not a file). Tasks `panda_locked_hang_mug*.json`.
- Tasks `franka_hang_mug_far` / `panda_locked_hang_mug_far`: the stand near the edge of reach
  (post at (0.74, 0.22), peg at 0.30 m pointing back-left), mug at (0.58, -0.22).

## 1. Repair from the naive seed (single peg, Franka)
| | gate 0-99 | held-out 5000-5199 | handle fixed | 3-peg tree |
|---|---|---|---|---|
| naive seed 0.0.1 | 28/100 | 71/200 | 91/100 | 27/100 |
| after one round, 0.1.1 | **99/100** (+71/-0, p=4e-22) | **194/200** | 100/100 | 98/100 |

One Claude Code round ($0.44). It rediscovered both removed strategies (rim pinch opposite the
handle; turn the handle hole onto the peg, gradually, re-measuring the mug in the hand) and on
its own deepened the pinch 18 -> 30 mm. Its log shows it read only its workspace.

The proposal became lesson **L001** ("Handle-aware rim pinch, turn to the peg, pinch deep").
- Agent's scope label: general ("object geometry"; it said the 30 mm depth and wrist limits need
  retuning per arm). Structural label: `code` (not a number-only change).
- **Blind verification:** a fresh agent given only the naive skill and the lesson text reached
  22/50 -> 50/50 on fresh seeds 1000-1049 (p=4e-9) in one attempt: verified.
- **Cross-robot check** on the locked robot: a fresh agent applied the lesson to the locked
  robot's naive skill, scored paired on 50 fresh seeds: helps, +28/-0 (p_gain 4e-9), no loss ->
  scope by checking: **general**. Agent and checking agree.
- The lesson bundles a general strategy with a robot-specific number (30 mm). The check cannot
  separate them; splitting lessons is a design question for later.

## 2. The same skills on the locked robot, unchanged ("copy unchanged")
| skill | Franka single peg | locked single peg |
|---|---|---|
| naive 0.0.1 | 28/100 | 30/100 |
| HangMug 0.1.0 (hand-written) | 82/100 | 88/100 |
| repaired 0.1.1 (agent) | 99/100 | 98/100 |

On the single-peg task the locked robot is barely different: no negative transfer to find there.

## 3. From scratch (ASPIRE-style), Franka
| run | task | library shown | rounds to >= 90% | gate | agent effort (session log) |
|---|---|---|---|---|---|
| A | single peg | none | 1 | 97/100 | 15 dev_eval calls, 52 tool calls, 12.6 min, $1.06 |
| B | 3-peg tree | L001 (scoped) | 1 | 98/100 | 9 dev_eval calls, 29 tool calls, 11.7 min, $0.65 |
| C | 3-peg tree | none | 1 | 99/100 | 9 dev_eval calls, 30 tool calls, 7.2 min, $0.72 |

- A, writing alone, chose a different strategy from L001: a top-down **body grasp** across the
  65 mm mug (the Franka hand opens to 80 mm). Its first version scored 3/10 on its dev seeds.
- B followed L001 (rim pinch opposite the handle, turn to the peg); its first version already
  scored 92/100 on dev seeds. That is ASPIRE's effect: the library makes the first program good.
- C (B's matched control, no library) also wrote a body grasp, in 1 round, with the same number
  of dev_eval calls as B and less wall time. **On the tree task the library did not save effort;
  it changed the strategy** (B used L001's rim pinch, A and C invented body grasps).
- **One session solves these tasks from nothing**, so "rounds to target" cannot separate the
  conditions here; n = 1 run each, so the effort numbers are anecdotes, not a comparison.

## 4. Far-reach variant: where robot differences show
Zero-shot, 50 gate seeds:
| skill | Franka far | locked far |
|---|---|---|
| L001 rim-pinch skill (0.1.1) | 26/50 | 26/50 |
| A (body grasp) | **50/50** | 34/50 |
| B (rim pinch, from L001; tree task) | 28/50 | 27/50 |
| C (body grasp, no library; tree task) | **0/50** | **0/50** |

Failures are mostly `ik_failure` near the edge of reach. Two body-grasp programs written from
scratch behave completely differently here (A 50/50, C 0/50), so "body grasp beats rim pinch" is
**not** supported: each from-scratch program fits its own task's geometry. Of the two tree
programs, the one written with the library (B) carried over better than the one without (C). A's
program loses 16 seeds on the locked arm, the first robot-dependent gap seen. This task is where
the scoped-library protocol runs overnight (section 5).

## 5. Scoped-library protocol on the far task
Script: `scripts/mug_scoped_protocol.sh` (phases below; `all` runs them in order on one laptop).
| step | what | measures |
|---|---|---|
| G | Franka writes the far-task program from scratch, no lessons shown; its lessons verified blind | robot A's lessons |
| H1 | the same on the locked robot | robot C's own program and lessons |
| check G -> locked | each G lesson applied to H1's program, paired on the locked robot | scope by checking |
| check H1 -> Franka | each H1 lesson applied to G's program, paired on the Franka | **negative transfer** |
| H2 | locked robot from scratch, every promoted lesson shown | share everything |
| H3 | locked robot from scratch, only general + its own lessons shown | scoped (ours) |
"From scratch, nothing shown" is H1; "copy unchanged" is G's program run on the locked robot.

**First attempt (2026-11-29, 01:23-01:40), not a result:** G reached 36/100 and H1 21/100 after
one real round each; rounds 2-5 of both failed within a minute with zero tokens, i.e. the Pro
usage limit, not the agent. The script now waits for the CLI to answer before every agent step
and reruns a forge that lost rounds to a limit.

### Running it on another laptop (own Claude account)
Needs Python >= 3.10, git, and Claude Code installed and logged in (`claude -p ok` must answer).
```bash
git clone https://github.com/deevinandu/SkillForge.git && cd SkillForge
git checkout track/mug-lessons
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,sim]"
.venv/bin/python -m skillforge.sim.assets          # fetches the robot models (git)
nohup scripts/mug_scoped_protocol.sh all > protocol.out 2>&1 &
```
Progress: `tail -f ~/sf_runs/protocol.log`. Keep the laptop awake and plugged in. When it says
"all phases done", send back `~/sf_runs/protocol.log`, `~/sf_runs/G.tgz` and `~/sf_runs/H.tgz`
(from `scripts/mug_scoped_protocol.sh pack G` and `... pack H`). On Linux without a GPU set
`MUJOCO_GL=osmesa` first.

## Gotchas
- The sandbox runs Python with `-I`, which ignores `PYTHONPATH`, so a worktree must have its own
  venv (`.venv` with `pip install -e .`), or sandboxed evals silently import another checkout.
  Franka results above are unaffected (same code); the first two locked-robot checks failed on it
  and were rerun.
- A usage-limit error in a forge round costs that round, not the run: the queue scripts wait for
  the CLI to answer before each agent step and rerun a forge that hit a limit.
