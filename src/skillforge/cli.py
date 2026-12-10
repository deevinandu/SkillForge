"""`skillforge` command line. Currently one subcommand:

    skillforge forge tasks/X.json --seed-skill pick_place --rounds 8 --rollouts 100 \\
        --improver claude|claude-code|fake|null [--budget-usd 5] [--gate paired|ci --gate-alpha 0.1]
        [--lessons runs/lessons | --no-lessons] [--no-curate]

Prints one line per round and writes runs/forge/<timestamp>/history.json (schema in
skillforge.agents.loop) plus every evaluated version under runs/library/<task_id>/.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from skillforge.contracts import SkillSource, TaskSpec


def load_seed_skill(ref: str) -> SkillSource:
    """A skill module name in skillforge.skills (e.g. 'pick_place'), or a path to a .py file.

    A path may carry the entrypoint as 'path.py:ClassName'.
    """
    path, _, entry = ref.partition(":")
    p = Path(path)
    if p.suffix == ".py" and p.exists():
        code = p.read_text()
        name = p.stem
    else:
        mod = importlib.import_module(f"skillforge.skills.{path}")
        code = inspect.getsource(mod)
        name = path
    from skillforge.agents.llm_improver import find_entrypoint

    camel = "".join(w.capitalize() for w in name.split("_"))
    entry = entry or find_entrypoint(code, camel)
    version = "0.1.0"
    if p.suffix != ".py":
        cls = getattr(mod, entry, None)
        version = str(getattr(cls, "version", version))
        name = str(getattr(cls, "name", name))
    return SkillSource(name=name, version=version, code=code, entrypoint=entry, rationale="seed skill")


def make_improver(kind: str, args: argparse.Namespace):
    from skillforge.agents import ClaudeImprover, FakeImprover, NullImprover

    if kind == "null":
        return NullImprover()
    if kind == "fake":
        return FakeImprover()
    if kind == "claude-code":
        from skillforge.agents.claude_code import ClaudeCodeImprover

        return ClaudeCodeImprover(
            model=args.model,
            budget_usd=args.budget_usd,
            per_call_budget_usd=args.per_call_budget_usd,
            make_env=args.env,
            dev_seeds=args.dev_seeds,
            workdir=Path(args.out).parent / "claude_code",
            # camera-twin rounds can outlast the 1 h default (a lab-PC round took ~65 min)
            call_timeout_s=float(os.environ.get("SKILLFORGE_AGENT_TIMEOUT", "3600")),
        )
    return ClaudeImprover(model=args.model, budget_usd=args.budget_usd, make_env=args.env)


def _fmt_round(rec) -> str:
    rep = rec.report
    lo, hi = rep.ci95
    top = ", ".join(f"{k}={v}" for k, v in sorted(rep.failure_counts.items(), key=lambda kv: -kv[1])[:3]) or "none"
    mark = "ACCEPT" if rec.accepted else "reject"
    u = rec.usage
    pc = rec.paired
    pair = f"  paired vs {pc['vs_version']} +{pc['cand_only']}/-{pc['best_only']} p={pc['p_value']:.3g}" if pc else ""
    tok = f" tok in/out {int(u['input_tokens'] + u['cache_read_input_tokens'] + u['cache_creation_input_tokens'])}/{int(u['output_tokens'])}" if u.get("calls") else ""
    return (
        f"round {rec.round:>2}  {rec.source.version:<12} {rep.n_success:>4}/{rep.n_rollouts:<4} "
        f"{rep.success_rate:>4.0%} [{lo:.0%}-{hi:.0%}]  {mark:<6} {rec.reason[:60]:<60} "
        f"fails: {top}{pair}{tok}  ${rec.usd_total:.4f}"
    )


SCRATCH_DIRECTIVE = (
    "From-scratch run: the starting skill.py may be a placeholder that only holds still. If it is, "
    "write the whole program yourself: study task.json and CONTEXT.md first, then replace the "
    "placeholder (keep the class name). Use only the files in this directory; do not read or search "
    "any other file on this machine (other skills, the repository, earlier runs)."
)


def cmd_forge(args: argparse.Namespace) -> int:
    from skillforge.agents import MissingCredentials, SkillLibrary, run_loop
    from skillforge.agents.lessons import LessonStore

    task = TaskSpec.model_validate(json.loads(Path(args.task).read_text()))
    scratch_ref = args.resume_from or "blank:Scratch"  # a from-scratch run cut short continues from its best version
    seed = load_seed_skill(scratch_ref if args.from_scratch else args.seed_skill)
    if args.no_lessons:
        args.lessons = None
    try:
        improver = make_improver(args.improver, args)
    except MissingCredentials as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.from_scratch and hasattr(improver, "directive"):
        improver.directive = SCRATCH_DIRECTIVE
    notes_path = os.environ.get("SKILLFORGE_FAILURE_NOTES")  # opt-in; only this run's improver, never the verifier
    if notes_path and hasattr(improver, "failure_notes"):
        improver.failure_notes = Path(notes_path)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) / stamp
    n = 1
    while out.exists():
        out, n = Path(args.out) / f"{stamp}-{n}", n + 1
    meta = {
        "task_file": str(args.task),
        "seed_skill": scratch_ref if args.from_scratch else args.seed_skill,
        "from_scratch": bool(args.from_scratch),
        "improver": args.improver,
        "model": args.model if args.improver in ("claude", "claude-code") else None,
        "rounds": args.rounds,
        "rollouts": args.rollouts,
        "target": args.target,
        "budget_usd": args.budget_usd,
        "timeout_s": args.timeout,
        "env": args.env,
        "gate": args.gate,
        "gate_alpha": args.gate_alpha,
        "per_call_budget_usd": args.per_call_budget_usd if args.improver == "claude-code" else None,
        "lessons": args.lessons,
        "lesson_policy": args.lesson_policy if args.lessons else None,
        "robot": args.robot or task.scene.robot.name,
    }
    print(f"forge {task.id}: seed {seed.name}@{seed.version}, improver {args.improver}, -> {out}/history.json")
    result = run_loop(
        task,
        seed,
        improver,
        args.env,
        rounds=args.rounds,
        rollouts=args.rollouts,
        target=args.target,
        timeout_s=args.timeout,
        library=SkillLibrary(args.library),
        history_path=out / "history.json",
        on_round=lambda rec: print(_fmt_round(rec), flush=True),
        meta=meta,
        gate=args.gate,
        alpha=args.gate_alpha,
        lessons=LessonStore(args.lessons) if args.lessons else None,
        robot=args.robot,
        lesson_policy=args.lesson_policy,
    )
    b = result.best
    print(f"stopped: {result.stopped}; best {b.source.version}: {b.report.summary()}")
    proposed = [r.lesson_proposed for r in result.rounds if r.lesson_proposed]
    if args.lessons and proposed:
        if args.no_curate:
            print(f"lessons proposed, not verified (--no-curate): {', '.join(proposed)}")
        else:
            _curate(proposed, task, args)
    usage = getattr(improver, "usage", None)
    if usage is not None and usage.calls:
        t = usage.totals()
        print(
            f"usage: {int(t['calls'])} calls, in {int(t['input_tokens'])} (+cache write {int(t['cache_creation_input_tokens'])}, "
            f"cache read {int(t['cache_read_input_tokens'])}), out {int(t['output_tokens'])}, est ${t['usd']:.4f}"
        )
    return 0


def _curate(ids: list[str], task: TaskSpec, args: argparse.Namespace) -> None:
    """Verify each lesson this run proposed with a FRESH improver on unseen seeds, then promote it
    (scope decided by `admit`). Without this the lessons stay `proposed` and no one is shown them."""
    from skillforge.agents import SkillLibrary
    from skillforge.agents.curate import admit, verify_lesson
    from skillforge.agents.lessons import LessonStore

    store, lib = LessonStore(args.lessons), SkillLibrary(args.library)
    for lid in ids:
        les = store.get(lid)
        if les.status != "proposed":
            continue
        parent, _ = lib.load(task.id, les.source.parent_version)
        print(f"verifying lesson {lid} with a fresh improver...", flush=True)
        les = verify_lesson(store, lid, task=task, parent=parent, make_env=args.env,
                            improver_factory=lambda: make_improver(args.improver, args),
                            seeds=_seed_range(args.verify_seeds), alpha=args.gate_alpha, timeout_s=args.timeout)
        les = admit(store, lid)
        print(f"  {lid}: {les.status}" + (f", scope {les.scope.label()}" if les.scope else ""))


def _seed_range(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def cmd_lessons(args: argparse.Namespace) -> int:
    from skillforge.agents import SkillLibrary
    from skillforge.agents.curate import Target, admit, check_scope, verify_lesson
    from skillforge.agents.lessons import LessonStore
    from skillforge.agents.scope import label_confusion

    store = LessonStore(args.dir)
    if args.action == "list":
        for les in store.all():
            scope = les.scope.label() if les.scope else "-"
            agent = les.agent_scope.label() if les.agent_scope else "-"
            useful = sum(g.verdict == "useful" for g in les.grades)
            print(f"{les.id:40s} {les.status:9s} scope {scope:22s} agent {agent:22s} "
                  f"struct {les.structural_scope or '-':14s} checks {len(les.scope_checks)} "
                  f"grades +{useful}/-{len(les.bad_grades())}  {les.source.robot}/{les.source.task_id}")
        conf = label_confusion(store.all())
        if conf:
            print("scope-label confusion (agent vs checking):", conf)
        return 0
    if args.action == "show":
        print(store.get(args.id).model_dump_json(indent=2))
        return 0
    if args.action == "admit":
        les = admit(store, args.id, args.method)
        print(f"{les.id}: {les.status}" + (f", scope {les.scope.label()}" if les.scope else ""))
        return 0 if les.status == "promoted" else 1

    def factory(env=None):
        return make_improver(args.improver, args if env is None else argparse.Namespace(**{**vars(args), "env": env}))

    seeds = _seed_range(args.seeds)
    les = store.get(args.id)
    if args.action == "verify":
        task = TaskSpec.model_validate(json.loads(Path(args.task).read_text()))
        if task.id != les.source.task_id:
            print(f"error: lesson came from {les.source.task_id}, task file is {task.id}", file=sys.stderr)
            return 2
        parent, _ = SkillLibrary(args.library).load(task.id, les.source.parent_version)
        les = verify_lesson(store, les.id, task=task, parent=parent, make_env=args.env, improver_factory=factory,
                            seeds=seeds, attempts=args.attempts, alpha=args.gate_alpha, timeout_s=args.timeout)
        print(f"{les.id}: {les.status}")
        return 0
    targets = []
    for t in args.target:
        robot, task_file, skill_ref, *env = t.split("=", 3)
        targets.append(Target(robot, TaskSpec.model_validate(json.loads(Path(task_file).read_text())),
                              load_seed_skill(skill_ref), make_env=env[0] if env else None))
    les = check_scope(store, les.id, targets, make_env=args.env, improver_factory=factory, seeds=seeds,
                      alpha=args.gate_alpha, timeout_s=args.timeout)
    for c in les.scope_checks:
        print(f"{c.robot}/{c.task_id}: {c.verdict} (+{c.cand_only}/-{c.best_only}, p_gain {c.p_gain:.3g}, p_loss {c.p_loss:.3g})")
    return 0


def cmd_campaign(args: argparse.Namespace) -> int:
    from skillforge.agents.campaign import CampaignConfig, TaskEntry, init_campaign, run_campaign
    from skillforge.agents.lessons import LessonStore

    if args.resume:  # the campaign's own task list and settings, as it started
        root = Path(args.resume)
        tasks = [TaskEntry(**t) for t in json.loads((root / "tasks.json").read_text())]
        conf = json.loads((root / "campaign.json").read_text())
        conf.pop("created_at", None)
        cfg = CampaignConfig(**conf)
    else:
        tasks = [TaskEntry(**t) for t in json.loads(Path(args.tasks).read_text())]
        cfg = CampaignConfig(dev_seeds=_seed_range(args.dev_seeds), unseen_seeds=_seed_range(args.unseen_seeds),
                             heldout_seeds=_seed_range(args.heldout_seeds), verify_seeds=_seed_range(args.verify_seeds),
                             per_mode=args.per_mode, total=args.total, timeout_s=args.timeout)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = init_campaign(Path(args.out) / stamp, tasks, cfg)
        latest = Path(args.out) / "LATEST"
        if latest.is_symlink() or not latest.exists():
            latest.unlink(missing_ok=True)
            latest.symlink_to(stamp)
    lib = Path(args.library)
    args.dev_seeds = args.dev_eval_seeds  # make_improver reads these names for claude-code
    args.out = str(root)

    def factory(env: str):
        a = argparse.Namespace(**{**vars(args), "env": env})
        return make_improver(args.improver, a)

    print(f"campaign {root} ({len(tasks)} tasks), library {lib}", flush=True)
    records = run_campaign(root, tasks, factory, LessonStore(lib / "entries"), cfg=cfg, default_env=args.env,
                           load_seed=load_seed_skill, library_md=lib, rerun=not args.no_rerun,
                           say=lambda m: print(m, flush=True))
    print((root / "progress.md").read_text())
    return 0 if records else 1


def cmd_library(args: argparse.Namespace) -> int:
    from skillforge.agents.lessons import LessonStore
    from skillforge.agents.skill_library import lint, write_markdown

    store = LessonStore(Path(args.library) / "entries")
    if args.action == "render":
        print(f"wrote {write_markdown(store, args.library)}")
        return 0
    if args.action == "lint":
        bad = 0
        for les in store.promoted():
            for problem in lint(les):
                bad += 1
                print(f"{les.id}: {problem}")
        print("OK" if not bad else f"{bad} problem(s)")
        return 1 if bad else 0
    for les in store.all():
        print(f"{les.id:44s} {les.status:9s} {les.topic:10s} {les.scope.label() if les.scope else '-'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="skillforge", description="CI/CD for robot behaviors")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forge", help="evaluate a seed skill and let an improver rewrite it")
    f.add_argument("task", help="path to a TaskSpec JSON file")
    f.add_argument("--seed-skill", default="pick_place", help="skillforge.skills module name, or path.py[:Class]")
    f.add_argument("--from-scratch", action="store_true",
                   help="start from the blank skill: the improver writes the first program itself (ASPIRE's v00)")
    f.add_argument("--resume-from", default=None,
                   help="with --from-scratch: continue an interrupted from-scratch run from this path.py:Class")
    f.add_argument("--rounds", type=int, default=8, help="evaluations, seed included")
    f.add_argument("--rollouts", type=int, default=100, help="seeds per evaluation (the same seeds every round)")
    f.add_argument("--target", type=float, default=0.9, help="stop once an accepted version reaches this success rate")
    f.add_argument("--improver", choices=("claude", "claude-code", "fake", "null"), default="claude",
                   help="claude: Anthropic API (needs ANTHROPIC_API_KEY); claude-code: headless Claude Code CLI, no API key")
    f.add_argument("--model", default="claude-opus-5-5")
    f.add_argument("--budget-usd", type=float, default=None, help="hard cap on estimated API spend")
    f.add_argument("--per-call-budget-usd", type=float, default=5.0, help="claude-code: cap per agent session")
    f.add_argument("--dev-seeds", type=int, default=30, help="claude-code: dev seeds the agent may evaluate on (disjoint from gate seeds)")
    f.add_argument("--gate", choices=("paired", "ci"), default="paired",
                   help="paired: more gate seeds solved than the best AND one-sided exact McNemar p < --gate-alpha; "
                        "ci: legacy, accept unless below the best's 95%% CI lower bound")
    f.add_argument("--gate-alpha", type=float, default=0.1, help="significance level of the paired gate")
    f.add_argument("--timeout", type=float, default=600.0, help="sandbox wall-clock limit per evaluation, seconds")
    f.add_argument("--env", default="skillforge.sim:make_env", help="env factory as module:attr")
    f.add_argument("--library", default="runs/library")
    f.add_argument("--out", default="runs/forge")
    f.add_argument("--lessons", default="library/entries", help="the skill library's entries (docs/LESSONS.md)")
    f.add_argument("--no-lessons", action="store_true", help="run without the lesson library (nothing shown, nothing filed)")
    f.add_argument("--no-curate", action="store_true",
                   help="leave this run's proposed lessons unverified (default: verify each with a fresh improver "
                        "on unseen seeds, then promote it if it reproduces)")
    f.add_argument("--verify-seeds", default="1000-1049", help="seeds for verifying a lesson (never gate or held-out seeds)")
    f.add_argument("--lesson-policy", choices=("scoped", "share_all", "none"), default="scoped",
                   help="which promoted lessons the improver sees: general + this robot's, all, or none")
    f.add_argument("--robot", default=None, help="robot name for lesson scope (default: the task's robot.name)")
    f.set_defaults(func=cmd_forge)

    lp = sub.add_parser("lessons", help="curate the scoped lesson library: list, show, verify, check, admit")
    lp.add_argument("--dir", default="runs/lessons", help="lesson library dir")
    ls = lp.add_subparsers(dest="action", required=True)
    ls.add_parser("list", help="every lesson with status, scope and grades")
    sh = ls.add_parser("show", help="one lesson as JSON")
    sh.add_argument("id")
    for name, hlp in (("verify", "blind re-derivation by a fresh improver from the parent version"),
                      ("check", "apply the lesson to other robots' skills, paired score on each")):
        a = ls.add_parser(name, help=hlp)
        a.add_argument("id")
        a.add_argument("--improver", choices=("claude", "claude-code", "fake", "null"), default="claude-code")
        a.add_argument("--model", default="claude-opus-5-5")
        a.add_argument("--budget-usd", type=float, default=None)
        a.add_argument("--per-call-budget-usd", type=float, default=5.0)
        a.add_argument("--dev-seeds", type=int, default=30)
        a.add_argument("--seeds", default="1000-1049", help="seed range a-b, never gate or held-out seeds")
        a.add_argument("--env", default="skillforge.sim:make_env")
        a.add_argument("--timeout", type=float, default=600.0)
        a.add_argument("--gate-alpha", type=float, default=0.1)
        a.add_argument("--out", default="runs/lessons_work/forge", help="claude-code workspaces go next to this")
        if name == "verify":
            a.add_argument("--task", required=True, help="the lesson's source TaskSpec JSON")
            a.add_argument("--library", default="runs/library", help="skill library holding the parent version")
            a.add_argument("--attempts", type=int, default=2)
        else:
            a.add_argument("--target", action="append", required=True, metavar="ROBOT=TASK.json=SKILL[=ENV]",
                           help="another robot's task file and current skill (module or path.py[:Class]), and its "
                                "env factory module:attr if not --env; repeatable")
    ad = ls.add_parser("admit", help="decide the scope of a verified lesson and promote it")
    ad.add_argument("id")
    ad.add_argument("--method", choices=("checking", "structure", "agent"), default="checking")
    lp.set_defaults(func=cmd_lessons)

    c = sub.add_parser("campaign", help="ASPIRE campaign: workers repair tasks, a blind verifier checks, the library grows")
    c.add_argument("tasks", nargs="?", help="JSON list of {task, seed_skill, robot?, env?, why?} (curriculum order)")
    c.add_argument("--resume", help="a campaign root to continue (its tasks.json and campaign.json are used; every "
                                    "finished task is skipped, an interrupted one continues from its attempts.jsonl)")
    c.add_argument("--improver", required=True, choices=("claude", "claude-code", "fake", "null"),
                   help="claude-code runs on your Claude Code login; claude bills the API; fake/null for tests")
    c.add_argument("--out", default="runs/campaigns", help="campaign roots go here, one per run")
    c.add_argument("--library", default="library", help="the skill library: entries/ (JSON) and the rendered .md")
    c.add_argument("--env", default="skillforge.sim:make_env")
    c.add_argument("--dev-seeds", default="0-19")
    c.add_argument("--unseen-seeds", default="200-209")
    c.add_argument("--heldout-seeds", default="300-349")
    c.add_argument("--verify-seeds", default="400-409")
    c.add_argument("--per-mode", type=int, default=3)
    c.add_argument("--total", type=int, default=8, help="versions per task (ASPIRE: 8)")
    c.add_argument("--no-rerun", action="store_true", help="skip the phase-3 rerun sweep")
    c.add_argument("--timeout", type=float, default=1800.0)
    c.add_argument("--model", default="claude-opus-5-5")
    c.add_argument("--budget-usd", type=float, default=None)
    c.add_argument("--per-call-budget-usd", type=float, default=5.0)
    c.add_argument("--dev-eval-seeds", type=int, default=10, help="claude-code: seeds its ./dev_eval runs on")
    c.set_defaults(func=cmd_campaign)

    lib = sub.add_parser("library", help="the skill library: render the Markdown, lint entries, list them")
    lib.add_argument("action", choices=("render", "lint", "list"))
    lib.add_argument("--library", default="library")
    lib.set_defaults(func=cmd_library)

    tp = sub.add_parser("transfer", help="build the lesson library on one arm and transfer it to another (docs/TRANSFER.md)")
    tp.add_argument("config", help="a TransferConfig JSON, e.g. experiments/franka_to_franka/config.json")
    tp.add_argument("--improver", choices=("fake", "claude-code", "claude"), default=None, help="override the config's agent")
    tp.add_argument("--rollouts", type=int, default=None, help="override: gate seeds per round")
    tp.add_argument("--heldout", type=int, default=None, help="override: number of held-out seeds")
    tp.add_argument("--verify", type=int, default=None, help="override: number of seeds to verify and check lessons on")
    tp.add_argument("--tasks", nargs="*", default=None, help="only these task files (by stem)")
    tp.set_defaults(func=_cmd_transfer)
    return p


def _cmd_transfer(args: argparse.Namespace) -> int:
    from skillforge.agents.transfer import cmd_transfer

    return cmd_transfer(args)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
