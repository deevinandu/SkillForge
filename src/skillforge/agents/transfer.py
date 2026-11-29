"""Franka -> Franka transfer through the scoped skill library: the experiment runner.

The lab has two Frankas. Sim-to-real is being done on one (lab_1); the library built there
should let the other (lab_2) work at once ("one-shot"), with few or no repairs. In sim each arm
is its own twin (`sim/arm_twin.py`, `robots/*.json`). Design: docs/TRANSFER.md.

For each task in the config:

A. **Build the library on the source arm.** `run_loop` from the seed skill on the source twin,
   with the lesson store on: every accepted repair files a proposed lesson (the agent's own scope
   label included). Each proposal is then verified (a fresh agent re-derives the gain from the
   text, `curate.verify_lesson`), checked on the `check_on` arms (`curate.check_scope`, the
   lesson applied to the same parent skill on each, paired score), and admitted with
   `scope_method` (default `checking`: general only if no checked arm loses).
B. **Transfer to the target arm**, under each condition (docs/PROJECT.md):
   - `copy`: the source's best skill, unchanged, no repairs allowed;
   - `scoped`: the seed skill + the diffs of the lessons the target may see (general + its own),
     then repairs with those lessons shown;
   - `share_all`: the seed + every promoted lesson's diff, then repairs with all lessons shown;
   - `none`: the seed, repairs with no lessons.
   For each: **one-shot** success of the starting skill on held-out seeds (no repair), then up to
   `target_rounds` repair rounds on the gate seeds, rounds until `target_rate`, and the final
   skill on the held-out seeds. Diffs that no longer apply are recorded, not dropped silently.

Everything lands in `<out>/<name>-<stamp>/`: `lessons/`, `library/<arm or condition>/`, per-run
`history.json`, `report.json` and `REPORT.md`.

With `improver: "fake"` the agent is scripted (`agents/scripted.py`): this tests the pipeline on
real simulated physics, not an agent. Share-back (does the source get worse once the target's
fixes are shared back?) is not run yet.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from skillforge.contracts import SkillSource, TaskSpec

from .curate import Target, admit, check_scope, verify_lesson
from .lessons import LessonStore
from .library import SkillLibrary
from .loop import LoopResult, run_loop
from .patch import apply_all
from .sandbox import evaluate_source
from .scope import label_confusion
from .scripted import LessonFollower, ScriptedLessonImprover, load_script

Condition = Literal["copy", "scoped", "share_all", "none"]
CONDITIONS: tuple[str, ...] = ("copy", "scoped", "share_all", "none")


class ArmRef(BaseModel):
    robot: str  # the name lessons are scoped to (robot:<name>)
    env: str  # env factory, module:attr (e.g. skillforge.sim.arm_twin:franka_lab_1)


class TaskRef(BaseModel):
    task: str  # path to a TaskSpec JSON
    seed_skill: str  # skillforge.skills module name, or path.py[:Class]


class TransferConfig(BaseModel):
    name: str
    tasks: list[TaskRef]
    source: ArmRef
    target: ArmRef
    check_on: list[ArmRef] = Field(default_factory=list)
    conditions: list[Condition] = Field(default_factory=lambda: list(CONDITIONS))
    improver: Literal["fake", "claude-code", "claude"] = "fake"
    fake_script: str | None = None  # JSON for the scripted agent (agents/scripted.py)
    model: str = "claude-opus-5-5"
    budget_usd: float | None = None
    per_call_budget_usd: float = 5.0
    dev_seeds: int = 30
    source_rounds: int = 4  # evaluations, seed included
    target_rounds: int = 3
    rollouts: int = 30  # gate seeds 0..rollouts-1, every round
    verify_seeds: tuple[int, int] = (1000, 1029)
    heldout_seeds: tuple[int, int] = (2000, 2049)
    target_rate: float = 0.9
    scope_method: Literal["checking", "structure", "agent"] = "checking"
    gate_alpha: float = 0.1
    timeout_s: float = 900.0
    out: str = "runs/transfer"


def _seeds(r: tuple[int, int]) -> list[int]:
    return list(range(r[0], r[1] + 1))


def _load_skill(ref: str) -> SkillSource:
    from skillforge.cli import load_seed_skill

    return load_seed_skill(ref)


class _Agents:
    """Improver factories for one run: per role, per task, per arm."""

    def __init__(self, cfg: TransferConfig, store: LessonStore, work: Path):
        self.cfg, self.store, self.work = cfg, store, work
        self.script = load_script(cfg.fake_script) if cfg.improver == "fake" and cfg.fake_script else {}

    def _real(self, env: str):
        from skillforge.cli import make_improver

        ns = argparse.Namespace(model=self.cfg.model, budget_usd=self.cfg.budget_usd,
                                per_call_budget_usd=self.cfg.per_call_budget_usd, env=env,
                                dev_seeds=self.cfg.dev_seeds, out=str(self.work / "forge"))
        return make_improver(self.cfg.improver, ns)

    def repairer(self, task: TaskSpec, arm: ArmRef):
        if self.cfg.improver == "fake":
            steps = self.script.get(task.id, {}).get(arm.robot, [])
            return ScriptedLessonImprover([s.model_copy(deep=True) for s in steps], name=f"scripted:{arm.robot}")
        return self._real(arm.env)

    def follower(self, env: str | None = None):
        if self.cfg.improver == "fake":
            return LessonFollower(self.store)
        return self._real(env or self.cfg.source.env)


def _rounds_to(res: LoopResult, rate: float) -> int | None:
    for r in res.rounds:
        if r.accepted and r.report.success_rate >= rate:
            return r.round
    return None


def _source_of(res: LoopResult, version: str | None) -> SkillSource | None:
    for r in res.rounds:
        if r.source.version == version:
            return r.source
    return None


def _save_skill(run_dir: Path, task_id: str, label: str, src: SkillSource) -> Path:
    """`<run>/skills/<task>/<label>.py`: what an arm starts from, for videos and real trials
    (`scripts/record_twins.py --panel ARM=<path>:<Entrypoint>`)."""
    p = run_dir / "skills" / task_id / f"{label}.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {src.name} {src.version} ({src.entrypoint}): {src.rationale}\n" + src.code)
    return p


def _log_round(r, log) -> None:
    log(f"  round {r.round} {r.source.version} {r.report.success_rate:.0%} "
        f"{'ACCEPT' if r.accepted else 'reject'} {r.reason[:70]}")
    if r.sandbox_error and r.sandbox_stage != "ok":  # say why, or every later number is a mystery
        log("    sandbox " + r.sandbox_stage + ": " + r.sandbox_error.strip()[-1200:].replace("\n", "\n    "))


def _heldout(task: TaskSpec, skill: SkillSource, env: str, cfg: TransferConfig) -> dict:
    seeds = _seeds(cfg.heldout_seeds)
    res = evaluate_source(task, skill, env, seeds, timeout_s=cfg.timeout_s, max_failures=len(seeds))
    rep = res.report
    return {"version": skill.version, "n": rep.n_rollouts, "success": rep.n_success, "rate": rep.success_rate,
            "ci95": list(rep.ci95), "failures": rep.failure_counts, "error": res.error}


def build_library(cfg: TransferConfig, tref: TaskRef, store: LessonStore, agents: _Agents, run_dir: Path,
                  log=print) -> dict:
    """Phase A for one task: forge on the source arm, then verify, check and admit each proposal."""
    task = TaskSpec.model_validate(json.loads(Path(tref.task).read_text()))
    seed = _load_skill(tref.seed_skill)
    src = cfg.source
    log(f"[{task.id}] A: forge on {src.robot} ({src.env}), {cfg.source_rounds} rounds x {cfg.rollouts} seeds")
    res = run_loop(task, seed, agents.repairer(task, src), src.env, rounds=cfg.source_rounds, rollouts=cfg.rollouts,
                   target=1.01, timeout_s=cfg.timeout_s, library=SkillLibrary(run_dir / "library" / src.robot),
                   history_path=run_dir / "history" / task.id / f"source-{src.robot}.json", gate="paired",
                   alpha=cfg.gate_alpha, lessons=store, robot=src.robot, lesson_policy="scoped",
                   on_round=lambda r: _log_round(r, log))
    lessons = []
    for r in res.rounds:
        if not r.lesson_proposed:
            continue
        les = store.get(r.lesson_proposed)
        parent = _source_of(res, les.source.parent_version)
        if parent is None:
            log(f"  {les.id}: parent {les.source.parent_version} not in this run; left proposed")
            continue
        les = verify_lesson(store, les.id, task=task, parent=parent, make_env=src.env,
                            improver_factory=lambda: agents.follower(src.env), seeds=_seeds(cfg.verify_seeds),
                            alpha=cfg.gate_alpha, timeout_s=cfg.timeout_s)
        log(f"  {les.id}: {les.status}")
        if les.status == "verified" and cfg.check_on:
            targets = [Target(a.robot, task, parent, make_env=a.env) for a in cfg.check_on]
            les = check_scope(store, les.id, targets, make_env=src.env,
                              improver_factory=lambda env=None: agents.follower(env), seeds=_seeds(cfg.verify_seeds),
                              alpha=cfg.gate_alpha, timeout_s=cfg.timeout_s)
            for c in les.scope_checks:
                log(f"    check {c.robot}: {c.verdict} (+{c.cand_only}/-{c.best_only})")
        les = admit(store, les.id, cfg.scope_method)
        log(f"    -> {les.status}" + (f", scope {les.scope.label()}" if les.scope else ""))
        lessons.append(les.id)
    best = res.best.source
    _save_skill(run_dir, task.id, f"source_best-{src.robot}", best)
    return {
        "task": task.id, "task_file": tref.task, "seed_skill": tref.seed_skill,
        "seed": {"version": res.rounds[0].source.version, "gate_rate": res.rounds[0].report.success_rate},
        "best": {"version": best.version, "gate_rate": res.best.report.success_rate},
        "heldout_source_best": _heldout(task, best, src.env, cfg),
        "rounds": [{"round": r.round, "version": r.source.version, "rate": r.report.success_rate,
                    "accepted": r.accepted, "reason": r.reason, "lesson": r.lesson_proposed} for r in res.rounds],
        "lessons": lessons, "_task": task, "_seed": res.rounds[0].source, "_best": best,
    }


def transfer_task(cfg: TransferConfig, a: dict, store: LessonStore, agents: _Agents, run_dir: Path,
                  log=print) -> dict:
    """Phase B for one task: every condition on the target arm."""
    task: TaskSpec = a["_task"]
    tgt = cfg.target
    mine = [store.get(i) for i in a["lessons"]]
    promoted = [les for les in mine if les.status == "promoted"]
    out = {}
    for cond in cfg.conditions:
        if cond == "copy":
            start, applied, failed = a["_best"], [], []
        else:
            shown = {les.id for les in store.for_robot(tgt.robot, cond)} if cond != "none" else set()
            pick = [(les.id, les.source.diff) for les in promoted if les.id in shown]
            code, applied, failed = apply_all(a["_seed"].code, pick)
            start = a["_seed"].model_copy(update={"code": code, "version": f"{a['_seed'].version}+{cond}",
                                                  "rationale": f"seed + lessons {applied}"})
        log(f"[{task.id}] B/{cond}: start {start.version} (lessons applied {applied}, failed {[f[0] for f in failed]})")
        _save_skill(run_dir, task.id, cond, start)
        one = _heldout(task, start, tgt.env, cfg)
        log(f"  one-shot on {tgt.robot}: {one['success']}/{one['n']} ({one['rate']:.0%})")
        if one["error"]:
            log("    sandbox: " + one["error"].strip()[-1200:].replace("\n", "\n    "))
        rec = {"start": start.version, "applied": applied, "not_applied": failed, "one_shot": one}
        if cond != "copy" and cfg.target_rounds > 1 and one["rate"] < cfg.target_rate:
            res = run_loop(task, start, agents.repairer(task, tgt), tgt.env, rounds=cfg.target_rounds,
                           rollouts=cfg.rollouts, target=cfg.target_rate, timeout_s=cfg.timeout_s,
                           library=SkillLibrary(run_dir / "library" / f"{tgt.robot}-{cond}"),
                           history_path=run_dir / "history" / task.id / f"target-{tgt.robot}-{cond}.json",
                           gate="paired", alpha=cfg.gate_alpha,
                           lessons=store if cond != "none" else None, robot=tgt.robot,
                           lesson_policy=cond if cond != "none" else "none")
            rec["repair"] = {"rounds": [{"round": r.round, "rate": r.report.success_rate, "accepted": r.accepted,
                                         "reason": r.reason} for r in res.rounds],
                             "rounds_to_target": _rounds_to(res, cfg.target_rate), "stopped": res.stopped}
            rec["final"] = _heldout(task, res.best.source, tgt.env, cfg)
            _save_skill(run_dir, task.id, f"{cond}-after_repairs", res.best.source)
            log(f"  after repairs: {rec['final']['rate']:.0%} held-out, rounds to target {rec['repair']['rounds_to_target']}")
        else:
            rec["final"] = one
            rec["repair"] = {"rounds": [], "rounds_to_target": 0 if one["rate"] >= cfg.target_rate else None,
                             "stopped": "one-shot" if cond != "copy" else "no repairs (copy)"}
        out[cond] = rec
    return out


def _too_few(n: int, alpha: float) -> bool:
    """Whether even n wins and no losses on n seeds fail the paired gate (one-sided p = 0.5^n)."""
    return 0.5 ** n >= alpha


def run(cfg: TransferConfig, log=print) -> Path:
    for what, n in (("rollouts", cfg.rollouts), ("verify_seeds", cfg.verify_seeds[1] - cfg.verify_seeds[0] + 1)):
        if n < 12:
            log(f"warning: {what} = {n} seeds: a repair needs about {next(k for k in range(1, 99) if not _too_few(k, cfg.gate_alpha))}+ "
                f"more seeds solved than lost (and none lost) to pass the paired gate at alpha {cfg.gate_alpha:g}; "
                "with few seeds most real gains are rejected. Use 20 or more.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(cfg.out) / f"{cfg.name}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2))
    store = LessonStore(run_dir / "lessons")
    agents = _Agents(cfg, store, run_dir)
    results = []
    for tref in cfg.tasks:
        a = build_library(cfg, tref, store, agents, run_dir, log)
        b = transfer_task(cfg, a, store, agents, run_dir, log)
        results.append({**{k: v for k, v in a.items() if not k.startswith("_")}, "transfer": b})
        _write(run_dir, cfg, store, results)
    log(f"report: {run_dir / 'REPORT.md'}")
    return run_dir


def _write(run_dir: Path, cfg: TransferConfig, store: LessonStore, results: list[dict]) -> None:
    lessons = [{"id": les.id, "task": les.source.task_id, "title": les.title, "status": les.status,
                "scope": les.scope.label() if les.scope else None,
                "agent_scope": les.agent_scope.label() if les.agent_scope else None,
                "structural": les.structural_scope,
                "checks": [{"robot": c.robot, "verdict": c.verdict, "cand_only": c.cand_only, "best_only": c.best_only}
                           for c in les.scope_checks]} for les in store.all()]
    doc = {"config": json.loads(cfg.model_dump_json()), "tasks": results, "lessons": lessons,
           "scope_label_confusion": label_confusion(store.all()), "library_sha": store.sha()}
    (run_dir / "report.json").write_text(json.dumps(doc, indent=2, default=str))
    (run_dir / "REPORT.md").write_text(render_report(doc))


def _pct(d: dict | None) -> str:
    return "-" if not d else f"{d['success']}/{d['n']} ({d['rate']:.0%})"


def render_report(doc: dict) -> str:
    cfg = doc["config"]
    L = [f"# Transfer {cfg['name']}: {cfg['source']['robot']} -> {cfg['target']['robot']}", "",
         f"Agent: **{cfg['improver']}**" + (" (scripted stand-in: tests the pipeline, not an agent)"
                                             if cfg["improver"] == "fake" else ""),
         f"Lessons checked on: {', '.join(a['robot'] for a in cfg['check_on']) or 'none'}; scope method "
         f"`{cfg['scope_method']}`. Gate seeds 0-{cfg['rollouts'] - 1}, held-out "
         f"{cfg['heldout_seeds'][0]}-{cfg['heldout_seeds'][1]}. Measured in sim only.", ""]
    for t in doc["tasks"]:
        L += [f"## {t['task']}", "",
              f"Source ({cfg['source']['robot']}): seed {t['seed']['version']} {t['seed']['gate_rate']:.0%} -> best "
              f"{t['best']['version']} {t['best']['gate_rate']:.0%} on gate seeds; held-out {_pct(t['heldout_source_best'])}.", ""]
        mine = [x for x in doc["lessons"] if x["task"] == t["task"]]
        if mine:
            L += ["| lesson | status | scope | agent said | structural | checks |", "|---|---|---|---|---|---|"]
            for x in mine:
                ch = ", ".join(f"{c['robot']}: {c['verdict']} (+{c['cand_only']}/-{c['best_only']})" for c in x["checks"]) or "-"
                L.append(f"| {x['id']} | {x['status']} | {x['scope'] or '-'} | {x['agent_scope'] or '-'} | "
                         f"{x['structural'] or '-'} | {ch} |")
            L.append("")
        L += [f"Target ({cfg['target']['robot']}):", "",
              "| condition | lessons applied | did not apply | one-shot (held-out) | rounds to target | final (held-out) |",
              "|---|---|---|---|---|---|"]
        for cond, r in t["transfer"].items():
            rt = r["repair"]["rounds_to_target"]
            L.append(f"| {cond} | {', '.join(r['applied']) or '-'} | {', '.join(f[0] for f in r['not_applied']) or '-'} | "
                     f"{_pct(r['one_shot'])} | {'-' if rt is None else rt} | {_pct(r['final'])} |")
        L.append("")
    if doc["scope_label_confusion"]:
        L += ["Scope-label agreement (agent vs checking): " + json.dumps(doc["scope_label_confusion"]), ""]
    L += [f"Library sha `{doc['library_sha']}`. Not run: share-back (negative transfer on the source arm), repeats."]
    return "\n".join(L) + "\n"


def cmd_transfer(args: argparse.Namespace) -> int:
    cfg = TransferConfig.model_validate(json.loads(Path(args.config).read_text()))
    if args.improver:
        cfg.improver = args.improver
    if args.rollouts:
        cfg.rollouts = args.rollouts
    if args.heldout:
        cfg.heldout_seeds = (cfg.heldout_seeds[0], cfg.heldout_seeds[0] + args.heldout - 1)
    if args.verify:
        cfg.verify_seeds = (cfg.verify_seeds[0], cfg.verify_seeds[0] + args.verify - 1)
    if args.tasks:
        keep = set(args.tasks)
        cfg.tasks = [t for t in cfg.tasks if Path(t.task).stem in keep]
    run(cfg, log=lambda s: print(s, flush=True))
    return 0
