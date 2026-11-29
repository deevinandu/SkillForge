# Franka -> Franka: one-shot transfer through the scoped library

The lab has two Frankas. Sim-to-real is being done on one (**lab_1**, T7). The goal: what the
agent learns on lab_1 (as scoped lessons, docs/LESSONS.md) should make the second arm (**lab_2**)
work at once, "one-shot", with few or no repairs, and without carrying over numbers that only
suit lab_1. This page is the sim experiment for that. Code: `src/skillforge/agents/transfer.py`,
`src/skillforge/sim/arm_twin.py`, `src/skillforge/agents/scripted.py`, `src/skillforge/agents/patch.py`.

## The two arms in sim
Both are the same MuJoCo Panda; what differs is the arm (`robots/*.json`, `ArmQuirks`):

| arm | gripper delay | hand offset (tcp_bias) | force for skills | force stop | measured? |
|---|---|---|---|---|---|
| `franka_ideal` | 0 | 0 | yes | no | (the plain twin) |
| `franka_lab_1` | 10 steps (0.5 s) | +4 mm z | hidden | 20 N | delay fitted to trial 11; offset not fitted |
| `franka_lab_2` | 16 steps | (+2, -2, -3) mm | hidden | 20 N | **no: plausible, different numbers** |

`ArmTwinEnv` applies them to any task: gripper commands act late; the hand goes to command +
bias but reports itself at true - bias (so closing the loop on `ee_pos` does not remove it);
contact force is hidden; a true force above the limit ends the episode (`safety:force`). Success
is judged on the true state. **Replace lab_2's numbers with measured ones** as soon as that arm
has run: gripper width vs time after a close command, and hand position vs command at grasp height.

## The experiment (`skillforge transfer CONFIG`)
Per task:
1. **Library on lab_1.** Forge from the seed skill on lab_1's twin with the lesson store on. Each
   accepted repair files a lesson with the agent's scope label. Each lesson is then verified
   (re-derived blind from its text, on seeds 1000+), checked on `franka_ideal` (applied to the
   same parent skill; paired score), and admitted (`checking`: general only if no checked arm loses).
2. **Transfer to lab_2**, per condition:

| condition | lab_2 starts from | repairs |
|---|---|---|
| `copy` | lab_1's best skill, unchanged | none |
| `scoped` | seed + the diffs of lessons lab_2 may see (general + its own) | with those lessons shown |
| `share_all` | seed + every promoted lesson's diff | with all lessons shown |
| `none` | seed | no lessons |

   Measured: **one-shot** success on held-out seeds (before any repair), rounds until the target
   rate, final held-out success; which lesson diffs applied and which did not.

Output: `runs/transfer/<name>-<stamp>/REPORT.md` (and `report.json`, `lessons/`, `history/`).

## Tasks (experiments/franka_to_franka/config.json)
`franka_rebuild_domino_chain` (ToppleChain), `franka_stack_cylinder_pyramid` (PlaceInOrder),
`franka_hang_mug` (HangMug).

## The agent
`"improver": "fake"` until the real agent is configured: `ScriptedLessonImprover` plays the
coding agent from `experiments/franka_to_franka/fake_agent.json` (per task and arm: a code edit
and the lesson it would write), and `LessonFollower` applies a lesson's diff exactly when
verifying or checking it. The scripted lessons: wait for the gripper to finish closing (measured
width, not a fixed count; agent says general), a grasp 4 mm deeper on lab_1 (robot-specific),
and for the cans a longer fixed wait (a number the agent calls general: a scope-label test).
**With the fake, results test the pipeline on real simulated physics, not an agent.** Switch to
`"improver": "claude-code"` (or `--improver claude-code`) once `claude` is logged in on the laptop.

## Not done
Share-back (does lab_1 get worse once lab_2's fixes come back), repeats per condition, cost
accounting per condition, lab_2's real quirks, the Kinova.
