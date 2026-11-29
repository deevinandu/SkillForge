"""T7: learn from a real session. Every failed real trial is reproduced in sim, repaired there, and
the repair is taught back, so the next session (sim or real) starts from it.

`learn_from_session(session, ...)`, in order:

1. **Pin** (`pin_session`): each failed trial in `<session>/real.json` becomes a sim task with the
   objects where they were MEASURED (`failures.pin_failure`) and a baseline of the deployed skill on
   it. A pinned task the skill passes in sim is a failure the twin does not reproduce: a measured
   piece of the sim-to-real gap. It is recorded, not "fixed" (there is nothing in sim to fix).
2. **Repair**: for each reproduced failure, the improver works on the pinned task (`run_loop`),
   starting from the skill that ran on the arm, told what the operator labelled and said.
3. **No regression**: a repair is kept only if it is not significantly worse on the ordinary task
   (paired, the same seeds for both versions). Kept repairs build on each other.
4. **Library**: a kept repair is added to the library under the ordinary task's id, accepted, so a
   person can approve it for the arm (`skillforge.real approve`). Nothing reaches the arm unapproved.
5. **Lessons**: a lesson the repair proposed records the real trial it answers (`Provenance.real`),
   is scoped to this arm (`robot`), and with `curate` is verified and promoted, so the next
   improver for this arm is shown it.

Everything is written to `<session>/learn.json` (and per-case `history.json` under `learn/`).
Only the improver costs anything; this module never moves the arm.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from skillforge.contracts import SimEnv, SkillImprover, SkillSource, TaskSpec
from skillforge.eval.regression import make_baseline, save_baseline

from .failures import PinnedCase, pin_failure, write_task
from .sysid import Calibration

REAL_DIRECTIVE = (
    "This task reproduces a failure on the REAL arm: trial {seed} of session {session} ended in "
    "'{failure}'{note}. The objects are where the camera measured them in that trial. Fix the skill "
    "so this case succeeds without making the ordinary task worse: the fix will run on the real arm."
)


def lab_robot(task: TaskSpec) -> str:
    """The scope name for lessons learned on the lab arm (its twin shares the sim robot's name)."""
    return f"{task.scene.robot.name}_lab"


def _real(side: dict, trial: dict, session: Path) -> dict:
    return {"session": session.name, "seed": int(trial["seed"]), "failure": trial.get("label_failure"),
            "note": trial.get("note") or "", "skill_version": side.get("skill_version")}


# ---------------------------------------------------------------- 1. pin


def pin_session(
    session: str | Path, task: TaskSpec, src: SkillSource, make_env: Callable,
    tasks_dir: str | Path, baselines_dir: str | Path, *, seeds: Iterable[int] = range(20),
    calibration: Calibration | None = None, pool=None,
) -> list[tuple[dict, PinnedCase]]:
    """`failures.close_loop`, made safe to run again: a pinned task already written for a trial is
    reused (it must be the same task), so `skillforge.real run` can pin right after a session and
    `learn` later finds the same cases. Returns (trial, case) for every failed trial."""
    session = Path(session)
    side = json.loads((session / "real.json").read_text())
    if side["task_id"] != task.id:
        raise ValueError(f"session is for task {side['task_id']}, not {task.id}")
    out = []
    for trial in side["trials"]:
        if trial["label_success"]:
            continue
        pinned = pin_failure(task, trial, calibration)
        path = Path(tasks_dir) / f"{pinned.id}.json"
        if path.exists():
            if TaskSpec.model_validate_json(path.read_text()) != pinned:
                raise FileExistsError(f"{path} exists and differs from this trial's pin: another session with "
                                      "the same task and seed? Move one aside; pinned tasks are never overwritten")
        else:
            path = write_task(pinned, tasks_dir)
        base = make_baseline(make_env, src, pinned, seeds, pool=pool)
        out.append((trial, PinnedCase(trial["seed"], trial["label_failure"], pinned, path, base,
                                      save_baseline(base, Path(baselines_dir)))))
    return out


# ---------------------------------------------------------------- 2-5. repair, check, library, lessons


@dataclass
class CaseResult:
    seed: int
    failure: str | None
    note: str
    task_path: str
    sim_before: str  # "n/N" of the deployed skill on the pinned task
    reproduced: bool
    outcome: str  # "gap" | "not_repaired" | "worse_on_task" | "repaired"
    repaired_version: str | None = None
    sim_after: str | None = None
    nominal: dict | None = None  # the no-regression check (ScopeCheck fields)
    lessons: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class LearnReport:
    session: str
    task_id: str
    deployed_version: str
    final_version: str
    robot: str
    cases: list[CaseResult]
    lessons_promoted: list[str] = field(default_factory=list)
    lessons_refuted: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def lines(self) -> list[str]:
        out = [f"{self.session}: {len(self.cases)} failed trial(s); deployed {self.deployed_version} -> {self.final_version}"]
        for c in self.cases:
            what = {
                "gap": "sim does NOT reproduce it (sim-to-real gap: nothing to fix in sim)",
                "not_repaired": "reproduced; no repair passed the gate",
                "worse_on_task": f"reproduced; repair {c.repaired_version} rejected: worse on the ordinary task",
                "repaired": f"reproduced; repaired as {c.repaired_version} (pinned {c.sim_before} -> {c.sim_after})",
            }[c.outcome]
            out.append(f"  trial {c.seed} ({c.failure}): sim {c.sim_before}; {what}"
                       + (f"; lessons {', '.join(c.lessons)}" if c.lessons else ""))
        if self.lessons_promoted:
            out.append(f"  promoted (shown to the next improver for {self.robot}): {', '.join(self.lessons_promoted)}")
        if self.lessons_refuted:
            out.append(f"  refuted: {', '.join(self.lessons_refuted)}")
        if self.final_version != self.deployed_version:
            out.append(f"  next: a person approves {self.task_id}@{self.final_version} for the arm "
                       "(skillforge.real approve), then runs it")
        return out


def _frac(n: int, d: int) -> str:
    return f"{n}/{d}"


def learn_from_session(
    session: str | Path,
    task: TaskSpec,
    *,
    library,
    make_env: Callable[[TaskSpec], SimEnv] | str,
    improver_factory: Callable[[], SkillImprover],
    tasks_dir: str | Path,
    baselines_dir: str | Path,
    lessons=None,
    robot: str | None = None,
    deployed_version: str | None = None,
    case_seeds: int = 20,
    nominal_seeds: Sequence[int] = range(100),
    rounds: int = 3,
    alpha: float | None = None,
    calibration: Calibration | None = None,
    timeout_s: float = 600.0,
    curate: bool = True,
    verify_seeds: Sequence[int] | None = None,
    say: Callable[[str], None] = print,
) -> LearnReport:
    from skillforge.agents.curate import DEFAULT_VERIFY_SEEDS, admit, verify_lesson
    from skillforge.agents.library import DEFAULT_ALPHA
    from skillforge.agents.loop import run_loop
    from skillforge.agents.sandbox import evaluate_source
    from skillforge.agents.scope import check_from_outcomes

    alpha = DEFAULT_ALPHA if alpha is None else alpha
    verify_seeds = list(DEFAULT_VERIFY_SEEDS if verify_seeds is None else verify_seeds)
    session = Path(session)
    side = json.loads((session / "real.json").read_text())
    robot = robot or lab_robot(task)
    deployed = deployed_version or side["skill_version"]
    current, _ = library.load(task.id, deployed)
    nominal_seeds = list(nominal_seeds)

    def make_env_obj():  # pinning evaluates in this process: a 'module:attr' string -> the object
        if isinstance(make_env, str):
            import importlib

            mod, _, attr = make_env.partition(":")
            obj = importlib.import_module(mod)
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj
        return make_env

    say(f"pinning the failed trials of {session.name} (sim, {case_seeds} seeds each)...")
    pinned = pin_session(session, task, current, make_env_obj(), tasks_dir, baselines_dir,
                         seeds=range(case_seeds), calibration=calibration)
    cases: list[CaseResult] = []
    cur_nom = None
    learn_dir = session / "learn"
    for trial, case in sorted(pinned, key=lambda tc: tc[1].seed):
        b = case.baseline
        res = CaseResult(seed=case.seed, failure=case.label_failure, note=trial.get("note") or "",
                         task_path=str(case.task_path), sim_before=_frac(b.n_success, len(b.seeds)),
                         reproduced=case.reproduced, outcome="gap")
        cases.append(res)
        if not case.reproduced:
            res.reason = "the deployed skill passes this placement in sim; look at the trial's video and the sysid fit"
            continue
        improver = improver_factory()
        if hasattr(improver, "directive"):
            note = f", operator's note: \"{res.note}\"" if res.note else ""
            improver.directive = REAL_DIRECTIVE.format(seed=case.seed, session=session.name, failure=res.failure, note=note)
        say(f"trial {case.seed} ({res.failure}): reproduced in sim ({res.sim_before}); repairing...")
        loop = run_loop(case.task, current, improver, make_env, rounds=rounds, rollouts=case_seeds, target=0.9,
                        timeout_s=timeout_s, library=library, history_path=learn_dir / f"trial_{case.seed}.json",
                        alpha=alpha, lessons=lessons, robot=robot,
                        meta={"real_session": session.name, "real_seed": case.seed})
        proposed = [r.lesson_proposed for r in loop.rounds if r.lesson_proposed]
        if lessons is not None:
            for lid in proposed:  # say which real trial this lesson answers
                les = lessons.get(lid)
                les.source.real = _real(side, trial, session)
                les.log(f"answers real trial {case.seed} of {session.name} ({res.failure})")
                lessons.save(les)
        res.lessons = proposed
        best = loop.best
        if best.round == 0:  # nothing beat the deployed skill (the loop renames it; compare rounds)
            res.outcome, res.reason = "not_repaired", loop.stopped
            continue
        res.sim_after = _frac(best.report.n_success, best.report.n_rollouts)
        if cur_nom is None:
            cur_nom = evaluate_source(task, current, make_env, nominal_seeds, timeout_s=timeout_s, max_failures=len(nominal_seeds))
        cand_nom = evaluate_source(task, best.source, make_env, nominal_seeds, timeout_s=timeout_s, max_failures=len(nominal_seeds))
        chk = check_from_outcomes(robot, task.id, current.version, best.source.version, cur_nom.outcomes or {},
                                  cand_nom.outcomes, alpha, note=cand_nom.error)
        res.nominal = chk.model_dump()
        res.repaired_version = best.source.version
        if not cand_nom.ok or chk.verdict == "hurts":
            res.outcome = "worse_on_task"
            res.reason = (f"ordinary task: {cur_nom.report.n_success} -> {cand_nom.report.n_success} of {len(nominal_seeds)}"
                          + (f" ({cand_nom.error})" if cand_nom.error else ""))
            if lessons is not None:
                for lid in proposed:
                    if lessons.get(lid).status == "proposed":
                        lessons.set_verification(lid, False, {"verdict": "refuted", "reason": "the repair made the ordinary task worse",
                                                              "nominal": res.nominal})
            continue
        # keep it: register under the ordinary task (that is where hardware runs load from)
        src = best.source
        if library.has(task.id, src.version):
            src = src.model_copy(update={"version": library.unique_version(task.id, src.version)})
        library.add(src, cand_nom.report, True, note=(
            f"repair of real trial {case.seed} ({res.failure}) of {session.name}: pinned {res.sim_before} -> "
            f"{res.sim_after}; ordinary task {cur_nom.report.n_success} -> {cand_nom.report.n_success}/{len(nominal_seeds)} "
            f"({chk.verdict})"))
        res.outcome, res.repaired_version = "repaired", src.version
        current, cur_nom = src, cand_nom

    report = LearnReport(session=session.name, task_id=task.id, deployed_version=deployed, final_version=current.version,
                         robot=robot, cases=cases)
    if lessons is not None and curate:
        for c in cases:
            for lid in c.lessons:
                les = lessons.get(lid)
                if les.status != "proposed":
                    continue
                say(f"verifying lesson {lid} with a fresh improver ({len(verify_seeds)} unseen seeds)...")
                case_task = TaskSpec.model_validate_json(Path(c.task_path).read_text())
                parent, _ = library.load(case_task.id, les.source.parent_version)
                les = verify_lesson(lessons, lid, task=case_task, parent=parent, make_env=make_env,
                                    improver_factory=improver_factory, seeds=verify_seeds, alpha=alpha, timeout_s=timeout_s)
                les = admit(lessons, lid)
                (report.lessons_promoted if les.status == "promoted" else report.lessons_refuted).append(lid)
    (session / "learn.json").write_text(json.dumps(asdict(report), indent=2))
    for line in report.lines():
        say(line)
    return report
