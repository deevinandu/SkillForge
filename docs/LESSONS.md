# Scoped lessons: the skill library, rebuilt on ASPIRE

Design for brief item 5 of [`tracks/scoped-library.md`](tracks/scoped-library.md). Background:
[`PROJECT.md`](PROJECT.md). Code: `src/skillforge/agents/lessons.py` (store, retrieval,
rendering, grades), `agents/scope.py` (structural label, scope decision), `agents/curate.py`
(verifier and cross-robot check), wired into `agents/loop.py` and the improvers.

## What was wrong
`agents/library.py` `SkillLibrary` stores **versions of whole skill files, per task**. What an
improver learned lived in `ClaudeCodeImprover.notes`, in memory, for one run, the last ten lines,
and never reached another task, another robot, or a later run. Operator labels and notes from real
trials never reached it either. So nothing learned was reused, and there was nothing to scope.

## ASPIRE, as its code does it (NVlabs/ASPIRE, `.claude/skills/iterative-debugging/`)
- **Library = text lessons**, grouped by topic (`grasp.md`, `transport.md`, ...). An entry is
  *trigger -> code -> evidence*: the symptom or scene condition, a 5-20 line working snippet,
  and provenance (task, seeds it flipped, held-out result, date). Thresholds go in one-line tables.
- **Route in**: the actor (one coding agent per task) writes `skill_report.json` with
  `proposed_new` / `proposed_edits`. It never edits the library.
- **Verifier**: a fresh agent re-solves the *same* task from the library plus the proposal alone,
  denied the proposer's program; 5 seeds, 2 attempts, pass at >= 4/5. Proposals are graded
  `sound` / `defective` / `untested`. Passing shows the text *transmits*, not that it transfers.
- **Coordinator** promotes verified proposals only, and repairs entries first: every actor grades
  each section it opened `useful` / `misleading` / `wrong` / `not-applicable`. `wrong` is fixed
  at once, `misleading` gets a narrower trigger or a runnable precondition.
- **Library hash** in every report; a final **rerun sweep** re-solves low scorers that ran on an
  older library. A rerun that scores worse is read as a harmful entry.
- **Not in ASPIRE**: entries are checked only on the task they came from, and nothing says
  which robot an entry is for (its code carries Panda offsets implicitly). No negative-transfer
  measurement.

## What we build (ASPIRE + scope)
| Piece | ASPIRE | Ours |
| --- | --- | --- |
| Entry | trigger, code, evidence | `Lesson`: title, topic, `failure_signature` (our failure tags), trigger, precondition, strategy, code sketch, `params` (the numbers it sets), provenance (robot, task, skill version and parent, the diff, the paired gate result) **and a scope** |
| Proposal | actor's `skill_report.json` | the improver writes `LESSONS.json` next to `RATIONALE.md`: grades of the lessons it was shown, and a proposal for its change with **its own scope label and reason** |
| Admission | blind verifier, same task | `curate.verify_lesson`: a fresh improver gets the parent skill and the lesson text only and must reproduce a **paired** gain on seeds the proposer never saw |
| Scope | none | three labels, all recorded: **agent** (the proposer's), **structural** (`scope.structural_scope`: a change that only moves numbers is parameter-only), **checking** (`curate.check_scope`: the lesson applied to each other robot's best skill, paired gate on that robot's seeds; any significant loss makes it robot-specific) |
| Retrieval | the whole library, as files | `LessonStore.for_robot(robot, policy)`; policies are the experiment's conditions: `scoped` (general + this robot's), `share_all` (every promoted lesson), `none` (from scratch) |
| Grades | per section opened | `Grade` on the lesson, with robot and task, so a lesson that is `useful` on one arm and `misleading` on another is visible as a scope problem |
| Library hash | per report | `LessonStore.sha()` in every round of `history.json` |

Status flow: `proposed -> verified | refuted -> promoted -> retired`. Only `promoted` lessons
are ever shown to an improver. A lesson's decided scope is `general` or `robot:<name>`.

### Deciding scope (the experiment variable)
`scope.decide_scope(lesson, method)` with `method` one of PROJECT.md's three ways:
- `structure`: parameter-only -> robot-specific, otherwise general;
- `agent`: the proposer's label;
- `checking` (default): robot-specific unless checked on at least one other robot with no
  significant loss there; with no other robot checked yet it stays robot-specific (safe default).
The scope-label error (agent vs checking) is `scope.label_confusion(lessons)`.

### Robot-specific numbers
Until `RobotSpec.params` exists (a contracts request in HANDOVER.md), a robot-specific lesson
carries its numbers in `params` (e.g. `{"upright_accel": 0.00012}`), and the rendered lesson
says which robot they were measured on. Once the contract lands, the same `params` become
`task.robot.params` entries.

## The campaign (ASPIRE's iterative debugging, `skillforge campaign`)

Read from the paper (Lu et al. 2026, arXiv:2607.00272) and its repo (NVlabs/ASPIRE,
`.claude/skills/iterative-debugging/`: SKILL.md, subagent-prompt.md, verifier-prompt.md,
main-agent-prompt.md, skills/*.md). Code: `agents/campaign.py`, `agents/skill_library.py`.

    skillforge campaign tasks.json --improver claude-code      # tasks.json: [{task, seed_skill, robot?, env?, why?}]
    skillforge library render | lint | list                      # library/ (committed): entries/*.json + topic .md

Per task (worker, ASPIRE Stage 0-1): v00 = the seed skill, scored on all dev seeds; failures grouped
by mode; each attempt targets the largest mode, is scored on ALL dev seeds, and is kept only with
more passes than the best so far; 3 attempts per mode, `total` in all; an unfixed mode gets
`blocked/<mode>.md`. Then the selected version (`fix_code.py`) is measured ONCE on unseen seeds, and
the worker writes `findings.md` and `skill_report.json` (grades of every library entry it read,
proposals). The coordinator runs Stage 2 on held-out seeds, acts on the grades (wrong -> retired at
once; misleading -> a Limits line; useful -> evidence, and transfer if from another task), files the
proposals, and sends them to a verifier: a FRESH improver that starts from the task's v00 (never the
proposer's program) with the library plus the candidates, 2 attempts, verified at >= 80% of the
verify seeds and a paired gain over v00. Per candidate: sound -> promoted (scope decided), defective
-> refuted, untested -> stays proposed. The library Markdown is re-rendered after every task;
`curriculum.md` and `progress.md` record the order and the state. After all tasks, the rerun sweep
reruns low scorers that ran under an older library; a worse rerun marks the entries it newly saw.

**Every fix attempted is on disk**: `<task>/attempts.jsonl` (one record per attempt: mode targeted,
the change in the worker's words, the diff, each dev seed's outcome and failure, seeds flipped each
way, paired counts, kept or reverted, cost) and `<task>/code/CHANGELOG.md` (ASPIRE's one line per
version), with every version's code in `<task>/code/vNN.py`.

What we add to ASPIRE: scope (general vs one robot) and a scope check on other robots; a Transfer
line per entry and `library/TRANSFER.md` (where each entry was graded useful / misleading beyond its
source task); the structured attempt log; paired statistics in the verifier; real-arm lessons
(`real/learn.py`); `INDEX.json` with each entry's lint result.

## In use
- `skillforge forge` uses the library by default (`--lessons runs/lessons`; `--no-lessons` turns it
  off) and curates what the run proposed: each proposal is verified by a fresh improver on unseen
  seeds (`--verify-seeds`, default 1000-1049) and promoted if it reproduces (`--no-curate` skips).
- Real-trial lessons (`skillforge/real/learn.py`, `python -m skillforge.real learn`,
  `./run.sh learn`): after a session on the arm, each failed trial is pinned in sim at the measured
  placement; the reproduced ones are repaired by the improver (told the operator's label and note);
  a repair is kept only if the ordinary task is not significantly worse (paired), and is added to
  the library under the ordinary task for a person to approve. Its lesson records the trial it
  answers (`Provenance.real`) and is scoped to the lab arm (`robot:<robot>_lab`), so improvers for
  that arm see it and the plain sim robot does not until it is checked there. A failure the twin
  does not reproduce is recorded as a sim-to-real gap in `<session>/learn.json`, not "fixed".

## Not done yet
- The experiment runner (brief item 6) that runs the four conditions and the share-back step.
- Lessons from failures the twin does not reproduce (they need a twin fix first: sysid, perception).
- Edits to promoted lessons (ASPIRE's `proposed_edits`): today a repair is a new lesson that
  retires the old one.
