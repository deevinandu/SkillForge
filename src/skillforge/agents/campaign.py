"""An ASPIRE campaign: workers repair tasks, a blind verifier checks what they propose, a
coordinator grows the skill library, chooses the order, and reruns what an early library failed.

Built on ASPIRE's iterative-debugging protocol (Lu et al. 2026, arXiv:2607.00272; NVlabs/ASPIRE
`.claude/skills/iterative-debugging/`: SKILL.md, subagent-prompt.md, verifier-prompt.md,
main-agent-prompt.md). Their pieces, and ours:

| ASPIRE | here |
|---|---|
| worker: v00 from the scene, then debug by FAILURE MODE on all dev seeds; 3 versions per mode, 8 in all; `blocked/<mode>.md` | `run_worker`: v00 = the task's seed skill; each attempt targets the largest mode and is scored on every dev seed |
| `code/CHANGELOG.md` (one line per version: mode, change, k/N) | the same, plus **`attempts.jsonl`**: per attempt the mode, the change, the diff, every seed's outcome and failure, seeds flipped each way, kept or reverted, cost |
| select the most passes; ONE check on unseen seeds; `findings.md` | the same |
| `skill_report.json`: grades (useful / misleading / wrong / not-applicable), `proposed_new`, `proposed_edits`, library hash | the same, with the proposer's scope label and the attempt each proposal came from |
| coordinator runs Stage 2 on held-out seeds | `stage2` |
| verifier: fresh agent, library + proposals only, never the proposer's code; 2 attempts; pass >= 4/5; per-proposal sound / defective / untested and the gaps | `verify_task`: starts from the task's v00 (not the proposer's program); 2 attempts; pass >= `verify_pass` AND a paired gain over v00 (so an entry v00 did not need is not promoted) |
| coordinator: repair `wrong` before anything else, `misleading` -> limits/precondition, promote only verified | `act_on_grades`, `promote` |
| curriculum agent, `curriculum.md` | `curriculum_entry` (written every round) |
| phase-3 rerun sweep of low scorers under an older library | `rerun_sweep`; a rerun that scores worse marks the entries it newly saw as harmful there |
| (none) | scope per robot (`lessons.Scope`), transfer and negative transfer per entry (`skill_library.transfer`), real-arm provenance (`real/learn.py`) |

Layout under the campaign root (runs/campaigns/<stamp>/):
  campaign.json, tasks.json, curriculum.md, progress.md
  <task_id>/code/v00.py, v01.py ..., CHANGELOG.md
  <task_id>/attempts.jsonl, blocked/<mode>.md, fix_code.py, findings.md, skill_report.json
  <task_id>/validation/report.json         (Stage 2, coordinator)
  verification/<task_id>/verification_report.json, proposed_skills.md
The library itself is the lesson store plus its rendered Markdown (`skill_library.write_markdown`).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skillforge.contracts import EvalReport, SkillImprover, SkillSource, TaskSpec

from .curate import unified_diff
from .lessons import Grade, Lesson, LessonStore, Provenance, Scope, render
from .library import DEFAULT_ALPHA, mcnemar_one_sided, paired_compare
from .sandbox import evaluate_source
from .scope import decide_scope, structural_scope
from .skill_library import write_markdown


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CampaignConfig:
    dev_seeds: list[int] = field(default_factory=lambda: list(range(0, 20)))
    unseen_seeds: list[int] = field(default_factory=lambda: list(range(200, 210)))
    heldout_seeds: list[int] = field(default_factory=lambda: list(range(300, 350)))
    verify_seeds: list[int] = field(default_factory=lambda: list(range(400, 410)))
    per_mode: int = 3  # ASPIRE: 3 versions per failure mode
    total: int = 8  # ASPIRE: 8 versions in all
    verify_attempts: int = 2  # ASPIRE: 2
    verify_pass: float = 0.8  # ASPIRE: >= 4 of 5
    alpha: float = DEFAULT_ALPHA
    rerun_below: float = 0.9  # held-out rate under which a task is a rerun candidate
    scope_method: str = "checking"
    timeout_s: float = 1800.0


@dataclass
class TaskEntry:
    """One campaign task: a TaskSpec file, the seed skill (v00), optionally the robot name for
    scope (default: the task's robot) and an env factory (default: the campaign's)."""

    task: str
    seed_skill: str
    robot: str | None = None
    env: str | None = None
    why: str = ""


Factory = Callable[[str], SkillImprover]  # make_env ref -> a fresh improver


# ---------------------------------------------------------------- evaluation


@dataclass
class Score:
    passes: int
    n: int
    outcomes: dict[int, bool]
    failures: dict[int, tuple[str, str]]  # seed -> (tag, detail)
    report: EvalReport
    error: str = ""

    @property
    def rate(self) -> float:
        return self.passes / self.n if self.n else 0.0

    def modes(self) -> Counter:
        return Counter(tag for tag, _ in self.failures.values())


def score(task: TaskSpec, src: SkillSource, make_env: str, seeds: Sequence[int], timeout_s: float) -> Score:
    seeds = list(seeds)
    res = evaluate_source(task, src, make_env, seeds, timeout_s=timeout_s, max_failures=len(seeds))
    outcomes = res.outcomes or {s: False for s in seeds}
    fails = {f.seed: (f.tag, f.detail) for f in res.report.failures}
    for s, ok in outcomes.items():  # a crashed sandbox has no failure cases: name it
        if not ok and s not in fails:
            fails[s] = ("exception", res.error[-300:] if res.error else "no outcome")
    return Score(sum(outcomes.values()), len(seeds), outcomes, fails, res.report, "" if res.ok else res.error)


# ---------------------------------------------------------------- worker (ASPIRE Stage 0-1)

MODE_DIRECTIVE = """\
ASPIRE fix loop: attempt {label} ({left} attempt(s) left for this task; at most {per_mode} per failure mode).
Fix the LARGEST failure mode: '{mode}' fails {n} of the {N} campaign dev seeds. Other modes: {others}.
Debug by failure mode, not by seed: one change aimed at this mode that keeps the {passing} passing seeds
passing. Examples of this mode:
{examples}
Read LESSONS.md first if it exists: it is the verified skill library. Grade every entry you read in
LESSONS.json. If your fix teaches something another task or robot could reuse, propose it there:
give the trigger, the strategy in words a stranger can follow, the 5-20 lines of code, the numbers
it sets and what they are, and whether it is general or specific to this robot."""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _flips(before: dict[int, bool], after: dict[int, bool]) -> tuple[list[int], list[int]]:
    up = sorted(s for s in after if after[s] and not before.get(s, False))
    down = sorted(s for s in after if not after[s] and before.get(s, False))
    return up, down


@dataclass
class WorkerResult:
    task_id: str
    robot: str
    v00: SkillSource
    best: SkillSource
    v00_dev: str
    best_dev: str
    best_label: str
    unseen: str
    attempts: int
    blocked: list[str]
    library_sha: str
    report_path: str
    proposals: list[dict]
    consulted: list[dict]


def run_worker(
    task: TaskSpec, seed: SkillSource, improver_factory: Factory, store: LessonStore, *,
    task_dir: Path, cfg: CampaignConfig, make_env: str, robot: str, say: Callable[[str], None] = print,
) -> WorkerResult:
    """ASPIRE Stage 0-1 for one task. v00 = `seed`; every version is scored on ALL dev seeds;
    each attempt targets the largest failure mode of the best version so far."""
    shown = store.for_robot(robot, "scoped")
    sha = store.sha(shown)
    for les in shown:  # record exposure, so transfer is measured against everything a worker saw
        key = f"{robot}/{task.id}"
        if key not in les.shown_to:
            les.shown_to.append(key)
            store.save(les)
    lessons_text = render(shown, robot=robot)
    code_dir, log = task_dir / "code", task_dir / "attempts.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    rows = [r for r in rows if r.get("label") != "unseen-check"]  # a resumed worker measures that again
    used: Counter = Counter()
    blocked: list[str] = sorted(p.stem for p in (task_dir / "blocked").glob("*.md")) if rows else []
    proposals: list[dict] = []
    consulted: dict[str, dict] = {}
    start = 1
    if rows:  # resume: rebuild the state from the attempt log (every attempt is written as it ends)
        best_row = rows[0]
        changelog = [f"v00 — seed skill {seed.name}@{seed.version} → {rows[0]['dev'][0]}/{rows[0]['dev'][1]}"]
        for r in rows[1:]:
            used[r["mode"]] += 1
            for c in r.get("consulted", []):
                consulted[c["lesson"]] = c
            dev = r.get("dev")
            if r.get("kept"):
                if r.get("proposal"):
                    proposals.append({**r["proposal"], "attempt": r["label"], "parent": best_row["label"],
                                      "evidence": f"{best_row['label']} -> {r['label']}: dev {best_row['dev'][0]}/{best_row['dev'][1]} "
                                                  f"-> {dev[0]}/{dev[1]} ({r['mode']})"})
                best_row = r
            first = (r.get("change") or "").splitlines()[0][:160] if r.get("change") else "(no rationale)"
            changelog.append(f"{r['label']} — {r['mode']}: " + (f"{first} → {dev[0]}/{dev[1]} " + ("KEPT" if r.get("kept") else "reverted")
                                                                if dev else f"{r.get('reason', '')[:120]} → not run"))
        start = int(rows[-1]["label"][1:]) + 1
        best_label = best_row["label"]
        best_src = seed if best_label == "v00" else seed.model_copy(update={
            "version": best_row["version"], "code": (code_dir / f"{best_label}.py").read_text(), "parent_version": None})
        best = score(task, best_src, make_env, cfg.dev_seeds, cfg.timeout_s)  # re-scored: the same seeds give the same result
        v00 = best if best_label == "v00" else score(task, seed, make_env, cfg.dev_seeds, cfg.timeout_s)
        say(f"  resumed after {rows[-1]['label']}: best {best_label} {best.passes}/{best.n} (logged "
            f"{best_row['dev'][0]}/{best_row['dev'][1]}); used {dict(used)}; blocked {blocked}")
    else:
        _write(code_dir / "v00.py", seed.code)
        v00 = score(task, seed, make_env, cfg.dev_seeds, cfg.timeout_s)
        changelog = [f"v00 — seed skill {seed.name}@{seed.version} → {v00.passes}/{v00.n}"]
        _append_jsonl(log, {"label": "v00", "version": seed.version, "parent": None, "mode": None,
                            "change": f"seed skill {seed.name}@{seed.version}", "dev": [v00.passes, v00.n],
                            "outcomes": v00.outcomes, "failures": {s: t for s, (t, _) in v00.failures.items()},
                            "kept": True, "reason": "seed", "library_sha": sha, "at": _now()})
        say(f"  v00 {seed.name}@{seed.version}: {v00.passes}/{v00.n} dev; modes {dict(v00.modes())}")
        best, best_src, best_label = v00, seed, "v00"
    improver = improver_factory(make_env)
    for i in range(start, cfg.total + 1):
        modes = [(m, n) for m, n in best.modes().most_common() if m not in blocked]
        if not modes:
            break
        mode, n_mode = modes[0]
        label = f"v{i:02d}"
        changelog.insert(len(changelog), "modes: " + " | ".join(
            f"{m} {','.join(str(s) for s, (t, _) in sorted(best.failures.items()) if t == m)} ({n})"
            for m, n in best.modes().most_common()))
        examples = "\n".join(f"- seed {s}: {d[:220]}" for s, (t, d) in sorted(best.failures.items()) if t == mode)
        directive = MODE_DIRECTIVE.format(
            label=label, left=cfg.total - i + 1, per_mode=cfg.per_mode, mode=mode, n=n_mode, N=best.n,
            others=", ".join(f"{m} {n}" for m, n in modes[1:]) or "none", passing=best.passes, examples=examples[:2500])
        if hasattr(improver, "lessons_text"):
            improver.lessons_text = lessons_text
        if hasattr(improver, "directive"):
            improver.directive = directive
        if hasattr(improver, "lesson_report"):
            improver.lesson_report = None
        u0 = _usd(improver)
        say(f"  {label}: targeting '{mode}' ({n_mode} seeds)...")
        rec: dict[str, Any] = {"label": label, "parent": best_label, "mode": mode, "at": _now(), "library_sha": sha}
        try:
            cand = improver.propose(task, best_src, best.report)
        except Exception as e:  # an attempt that produced nothing is still an attempt
            rec.update(version=None, change="", dev=None, kept=False, reason=f"improver error: {type(e).__name__}: {e}"[:600],
                       cost_usd=_usd(improver) - u0)
            _append_jsonl(log, rec)
            changelog.append(f"{label} — {mode}: improver error → not run")
            used[mode] += 1
            if used[mode] >= cfg.per_mode:
                blocked.append(mode)
                _block(task_dir, mode, best, log)
            continue
        _write(code_dir / f"{label}.py", cand.code)
        sc = score(task, cand, make_env, cfg.dev_seeds, cfg.timeout_s)
        up, down = _flips(best.outcomes, sc.outcomes)
        c = paired_compare(best.outcomes, sc.outcomes)
        kept = sc.passes > best.passes  # ASPIRE: more passes than the best so far
        change = (cand.rationale or "").strip()
        rec.update(version=cand.version, change=change, diff=unified_diff(best_src, cand), dev=[sc.passes, sc.n],
                   outcomes=sc.outcomes, failures={s: t for s, (t, _) in sc.failures.items()}, flipped_up=up, flipped_down=down,
                   paired={"cand_only": c.cand_only, "best_only": c.best_only, "p_gain": mcnemar_one_sided(c.best_only, c.cand_only)},
                   kept=kept, reason=("more passes than " + best_label) if kept else
                   (f"not more passes than {best_label} ({best.passes}/{best.n})" + (f"; regressed seeds {down}" if down else "")),
                   error=sc.error[-600:] if sc.error else "", cost_usd=_usd(improver) - u0)
        report = getattr(improver, "lesson_report", None)
        if report is not None:
            for g in report.consulted:
                consulted[g.lesson] = {"lesson": g.lesson, "verdict": g.verdict, "evidence": g.evidence, "attempt": label}
            rec["consulted"] = [c for c in consulted.values() if c["attempt"] == label]
            if report.proposal is not None:
                rec["proposal"] = report.proposal.model_dump()
                if kept:
                    proposals.append({**report.proposal.model_dump(), "attempt": label, "parent": best_label,
                                      "evidence": f"{best_label} -> {label}: dev {best.passes}/{best.n} -> {sc.passes}/{sc.n} "
                                                  f"({mode}; +{len(up)}/-{len(down)} seeds)"})
        _append_jsonl(log, rec)
        first = change.splitlines()[0][:160] if change else "(no rationale)"
        changelog.append(f"{label} — {mode}: {first} → {sc.passes}/{sc.n} " + ("KEPT" if kept else f"reverted to {best_label}")
                         + (f" (regressed {down})" if down else ""))
        say(f"  {label}: {sc.passes}/{sc.n} {'kept' if kept else 'reverted'}" + (f", regressed {down}" if down else ""))
        used[mode] += 1
        if kept:
            best, best_src, best_label = sc, cand, label
        if used[mode] >= cfg.per_mode and mode in best.modes():
            blocked.append(mode)
            _block(task_dir, mode, best, log)
    changelog.append(f"SELECTED: {best_label} — {best.passes}/{best.n} development seeds")
    _write(code_dir / "CHANGELOG.md", "\n".join(changelog) + "\n")
    _write(task_dir / "fix_code.py", best_src.code)
    unseen = score(task, best_src, make_env, cfg.unseen_seeds, cfg.timeout_s)  # ONE measurement, never debugged on
    _append_jsonl(log, {"label": "unseen-check", "version": best_src.version, "selected": best_label,
                        "unseen": [unseen.passes, unseen.n], "outcomes": unseen.outcomes, "at": _now()})
    say(f"  selected {best_label}: dev {best.passes}/{best.n}, unseen {unseen.passes}/{unseen.n}")
    skill_report = {
        "schema_version": 1, "task_id": task.id, "robot": robot, "skill_library_sha": sha,
        "consulted": list(consulted.values()), "proposed_edits": [], "proposed_new": proposals,
    }
    _write(task_dir / "skill_report.json", json.dumps(skill_report, indent=2))
    _write(task_dir / "findings.md", _findings(task, robot, log, v00, best, best_label, unseen, blocked, skill_report))
    return WorkerResult(task.id, robot, seed, best_src, f"{v00.passes}/{v00.n}", f"{best.passes}/{best.n}", best_label,
                        f"{unseen.passes}/{unseen.n}", len(used), blocked, sha, str(task_dir / "skill_report.json"),
                        proposals, list(consulted.values()))


def _usd(improver: Any) -> float:
    u = getattr(improver, "usage", None)
    return float(u.snapshot().get("usd", 0.0)) if u is not None else 0.0


def _block(task_dir: Path, mode: str, best: Score, log: Path) -> None:
    tried = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    tried = [r for r in tried if r.get("mode") == mode]
    seeds = sorted(s for s, (t, _) in best.failures.items() if t == mode)
    _write(task_dir / "blocked" / f"{mode}.md", "\n".join([
        f"# Blocked: {mode}", "", "## Root Cause", "",
        f"Still failing {len(seeds)} dev seeds after {len(tried)} attempts: {seeds}.", "", "## Details", "",
        *[f"- seed {s}: {d[:300]}" for s, (t, d) in sorted(best.failures.items()) if t == mode][:8], "",
        "## What Was Tried", "",
        *[f"- {r['label']}: {(r.get('change') or r.get('reason', ''))[:300]} → "
          f"{(r.get('dev') or ['-', '-'])[0]}/{(r.get('dev') or ['-', '-'])[1]}" for r in tried], ""]))


def _findings(task, robot, log, v00, best, best_label, unseen, blocked, report) -> str:
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    atts = [r for r in rows if r.get("mode")]
    lines = [f"# Findings: {robot}/{task.id}", "", "## Root causes observed", ""]
    for m, n in v00.modes().most_common():
        lines.append(f"- {m}: {n} of {v00.n} dev seeds at v00")
    lines += ["", "## What fixed them", ""]
    for r in atts:
        if r.get("kept"):
            lines.append(f"- {r['label']} ({r['mode']}): {(r.get('change') or '')[:400]} → {r['dev'][0]}/{r['dev'][1]}")
    if not any(r.get("kept") for r in atts):
        lines.append("- nothing beat v00")
    lines += ["", "## Tried and reverted", ""]
    lines += [f"- {r['label']} ({r['mode']}): {(r.get('change') or r.get('reason', ''))[:300]} → "
              f"{(r.get('dev') or ['-', '-'])[0]}/{(r.get('dev') or ['-', '-'])[1]}" for r in atts if not r.get("kept")] or ["- none"]
    gen = "an overfitted program: much worse on unseen seeds" if unseen.rate < best.rate - 0.2 else "holds on unseen seeds"
    lines += ["", "## Development vs unseen", "",
              f"{best.passes}/{best.n} on the development seeds ({best_label}), {unseen.passes}/{unseen.n} on the unseen-check seeds: {gen}.",
              "", "## Generalizable patterns", ""]
    lines += [f"- [{p.get('topic')}] {p['title']} ({p.get('scope') or 'scope?'}): {p['trigger']} → {p['strategy']} "
              f"Evidence: {p['evidence']}" for p in report["proposed_new"]] or ["none"]
    lines += ["", "## Skill report", ""]
    lines += [f"- {c['lesson']}: {c['verdict']} — {c['evidence'][:200]}" for c in report["consulted"]] or ["- consulted nothing"]
    lines += ["", "## Blocked modes", ""] + ([f"- {m}" for m in blocked] or ["none"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Stage 2 (coordinator)


def stage2(task: TaskSpec, src: SkillSource, make_env: str, task_dir: Path, cfg: CampaignConfig) -> Score:
    sc = score(task, src, make_env, cfg.heldout_seeds, cfg.timeout_s)
    _write(task_dir / "validation" / "report.json", json.dumps({
        "version": src.version, "n_success": sc.passes, "n": sc.n, "rate": sc.rate,
        "failure_counts": dict(sc.modes()), "seeds": [cfg.heldout_seeds[0], cfg.heldout_seeds[-1]], "at": _now()}, indent=2))
    return sc


# ---------------------------------------------------------------- coordinator: grades, proposals, verifier


def act_on_grades(store: LessonStore, consulted: list[dict], *, robot: str, task_id: str, sha: str) -> list[str]:
    """ASPIRE 6a: repairs outrank additions. `wrong` -> retired now; `misleading` -> a Limits line
    (the misfit, with its evidence); `useful` -> evidence (and transfer, if from another task)."""
    from .lessons import Grade

    done = []
    known = {x.id: x for x in store.all()}
    for c in consulted:
        les = known.get(c["lesson"])
        if les is None:
            continue
        store.add_grade(les.id, Grade(robot=robot, task_id=task_id, verdict=c["verdict"], evidence=c["evidence"], library_sha=sha))
        if c["verdict"] == "wrong" and les.status == "promoted":
            store.retire(les.id, f"graded wrong on {robot}/{task_id}: {c['evidence'][:300]}")
            done.append(f"retired {les.id} (wrong on {task_id})")
        elif c["verdict"] == "misleading":
            les = store.get(les.id)
            les.limits.append(f"Misled {robot}/{task_id}: {c['evidence'][:300]}")
            store.save(les)
            done.append(f"limits on {les.id} (misleading on {task_id})")
    return done


def file_proposals(store: LessonStore, w: WorkerResult, *, heldout: Score | None) -> list[str]:
    ids = []
    for p in w.proposals:
        agent = None
        try:
            agent = Scope.parse(p.get("scope") or "")
        except ValueError:
            pass
        les = Lesson(
            id=store.new_id(p["title"]), title=p["title"], topic=p.get("topic") or "other",
            failure_signature=p.get("failure_signature") or [], trigger=p["trigger"], precondition=p.get("precondition") or "",
            strategy=p["strategy"], code=p.get("code") or "", params=p.get("params") or {},
            source=Provenance(robot=w.robot, task_id=w.task_id, skill=w.best.name, parent_version=w.v00.version,
                              version=w.best.version, success_before=_frac(w.v00_dev), success_after=_frac(w.best_dev),
                              heldout={"n_success": heldout.passes, "n": heldout.n} if heldout else None,
                              diff=unified_diff(w.v00, w.best)),
            agent_scope=agent, agent_reason=p.get("scope_reason") or "",
            structural_scope=structural_scope(w.v00.code, w.best.code),  # type: ignore[arg-type]
        )
        les.history.append(f"{_now()} evidence: {p['evidence']} (attempt {p['attempt']})")
        store.propose(les)
        ids.append(les.id)
    return ids


def _frac(s: str) -> float:
    a, b = s.split("/")
    return int(a) / int(b) if int(b) else 0.0


VERIFY_DIRECTIVE = """\
You are the VERIFIER for candidate skill-library entries: they are in LESSONS.md under 'Candidates under
test'. Another agent repaired this task and proposed them. You have NOT seen its program and must not
reconstruct it from anything but that text. Start from the skill.py you were given (the task's
starting program) and apply the library and the candidates as literally as they are written,
substituting only this task's names. Do not improve on a candidate: if one is wrong, the
verification must show it. In LESSONS.json grade EVERY candidate (useful = you applied it and it
carried the fix; misleading / wrong = say exactly what broke; not-applicable = you never needed it),
and set "proposal" to null. In RATIONALE.md say what the candidates failed to tell you (the gaps),
or "gaps: none"."""


def verify_task(
    store: LessonStore, candidate_ids: list[str], task: TaskSpec, v00: SkillSource, improver_factory: Factory, *,
    make_env: str, robot: str, cfg: CampaignConfig, out_dir: Path, say: Callable[[str], None] = print,
) -> dict:
    """ASPIRE's verifier: a FRESH improver, the library plus the candidates, starting from v00 (never
    the proposer's program). Verified = >= verify_pass on the verify seeds within the attempts AND a
    paired gain over v00. Then per candidate: sound (graded useful) -> promoted; defective
    (misleading / wrong) -> refuted; untested -> left proposed."""
    cands = [store.get(i) for i in candidate_ids]
    library = store.for_robot(robot, "scoped")
    text = render(library, robot=robot) + "\n# Candidates under test\n\n" + render(cands, robot=robot).split("\n", 4)[-1]
    _write(out_dir / "proposed_skills.md", render(cands, robot=robot))
    base = score(task, v00, make_env, cfg.verify_seeds, cfg.timeout_s)
    improver = improver_factory(make_env)
    current, cur_score = v00, base
    tries, grades = [], {}
    verified = False
    for k in range(cfg.verify_attempts):
        if hasattr(improver, "lessons_text"):
            improver.lessons_text = text
        if hasattr(improver, "directive"):
            improver.directive = VERIFY_DIRECTIVE
        if hasattr(improver, "lesson_report"):
            improver.lesson_report = None
        try:
            cand = improver.propose(task, current, cur_score.report)
        except Exception as e:
            tries.append({"attempt": k + 1, "error": f"{type(e).__name__}: {e}"[:400]})
            continue
        sc = score(task, cand, make_env, cfg.verify_seeds, cfg.timeout_s)
        c = paired_compare(base.outcomes, sc.outcomes)
        p = mcnemar_one_sided(c.best_only, c.cand_only)
        ok = sc.rate >= cfg.verify_pass and c.cand_only > c.best_only and (p < cfg.alpha or base.passes == 0 and sc.passes > 0)
        tries.append({"attempt": k + 1, "version": cand.version, "passes": sc.passes, "trials": sc.n,
                      "paired": {"cand_only": c.cand_only, "best_only": c.best_only, "p_gain": p},
                      "passed": ok, "gaps": (cand.rationale or "")[:1500]})
        report = getattr(improver, "lesson_report", None)
        if report is not None:
            grades.update({g.lesson: g for g in report.consulted})
        say(f"  verifier attempt {k + 1}: {sc.passes}/{sc.n} (v00 {base.passes}/{base.n}) {'PASS' if ok else 'miss'}")
        if ok:
            verified = True
            break
        current, cur_score = cand, sc
    verdict = "verified" if verified else "refuted"
    dispositions = {}
    for les in cands:
        g = grades.get(les.id)
        dispositions[les.id] = ("sound" if g and g.verdict == "useful" else
                                "defective" if g and g.verdict in ("misleading", "wrong") else "untested")
    last = tries[-1] if tries else {}
    rep = {"schema_version": 1, "task_id": task.id, "robot": robot, "seeds": [cfg.verify_seeds[0], cfg.verify_seeds[-1]],
           "base": [base.passes, base.n], "attempts_used": len(tries), "trials": last.get("trials"), "passes": last.get("passes"),
           "verdict": verdict, "attempts": tries,
           "proposals": [{"id": i, "title": store.get(i).title, "disposition": d,
                          "note": (grades[i].evidence if i in grades else "")[:400]} for i, d in dispositions.items()],
           "gaps": [t.get("gaps", "") for t in tries if t.get("gaps")]}
    _write(out_dir / "verification_report.json", json.dumps(rep, indent=2))
    for les in cands:
        d = dispositions[les.id]
        record = {**{k: rep[k] for k in ("verdict", "attempts_used", "passes", "trials", "base", "gaps")}, "disposition": d}
        if verdict == "verified" and d == "sound":
            store.set_verification(les.id, True, record)
            store.set_scope(les.id, decide_scope(store.get(les.id), cfg.scope_method), cfg.scope_method)
            store.promote(les.id)
        elif verdict == "refuted" or d == "defective":
            store.set_verification(les.id, False, record)
        else:  # verified, but this candidate was not what carried it
            les = store.get(les.id)
            les.log(f"untested by the verifier on {task.id} (it reached the fix without it); stays proposed")
            store.save(les)
    return rep


# ---------------------------------------------------------------- coordinator: curriculum, progress, rerun


def curriculum_entry(round_no: int, store: LessonStore, remaining: list[TaskEntry], picked: TaskEntry) -> str:
    cover = Counter(x.topic for x in store.promoted())
    from .lessons import TOPICS

    thin = [t for t in TOPICS if t != "other" and not cover.get(t)]
    return "\n".join([
        f"## Round {round_no} — {_now()}", "",
        f"Library now covers: {', '.join(f'{t} ({n})' for t, n in cover.most_common()) or 'nothing yet'}",
        f"Thin or missing: {', '.join(thin) or 'none'}",
        f"Remaining tasks: {len(remaining)}", "",
        f"Picked: {picked.task} (seed {picked.seed_skill})",
        f"Why: {picked.why or 'next in the requested order'}", "",
    ])


@dataclass
class TaskRecord:
    task_id: str
    robot: str
    status: str = "pending"
    v00_dev: str = ""
    best_dev: str = ""
    selected: str = ""
    unseen: str = ""
    heldout: str = ""
    heldout_rate: float | None = None
    library_sha: str = ""
    proposed: list[str] = field(default_factory=list)
    promoted: list[str] = field(default_factory=list)
    refuted: list[str] = field(default_factory=list)
    rerun: dict | None = None


def write_progress(root: Path, records: list[TaskRecord], store: LessonStore) -> None:
    rows = ["| Task | Robot | Status | v00 dev | best dev (sel.) | unseen | held-out | library | skills p/v/r | rerun |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        rr = f"{r.rerun['heldout']} ({r.rerun['verdict']})" if r.rerun else ""
        rows.append(f"| {r.task_id} | {r.robot} | {r.status} | {r.v00_dev} | {r.best_dev} ({r.selected}) | {r.unseen} | "
                    f"{r.heldout} | `{r.library_sha}` | {len(r.proposed)}/{len(r.promoted)}/{len(r.refuted)} | {rr} |")
    _write(root / "progress.md", f"# Progress\n\nLibrary now `{store.sha()}`, {len(store.promoted())} promoted entries.\n\n"
           + "\n".join(rows) + "\n")
    _write(root / "records.json", json.dumps([asdict(r) for r in records], indent=2))


def init_campaign(root: Path, tasks: list[TaskEntry], cfg: CampaignConfig) -> Path:
    root.mkdir(parents=True, exist_ok=False)
    _write(root / "campaign.json", json.dumps({**asdict(cfg), "created_at": _now()}, indent=2))
    _write(root / "tasks.json", json.dumps([asdict(t) for t in tasks], indent=2))
    _write(root / "curriculum.md", "# Curriculum\n\nWhy the campaign ran in the order it did (one entry per round).\n\n")
    return root


def run_campaign(
    root: Path, tasks: list[TaskEntry], improver_factory: Factory, store: LessonStore, *, cfg: CampaignConfig,
    default_env: str, load_seed: Callable[[str], SkillSource], library_md: Path | None = None,
    say: Callable[[str], None] = print, rerun: bool = True,
) -> list[TaskRecord]:
    """The coordinator. Per task, in order: curriculum entry -> worker -> Stage 2 -> act on the
    worker's grades -> file its proposals -> verifier -> promote -> re-render the library.
    Then the phase-3 rerun sweep."""
    records: list[TaskRecord] = []
    specs: dict[str, tuple[TaskEntry, TaskSpec, SkillSource]] = {}
    prior = {}  # resume: what records.json says each task reached
    if (root / "records.json").exists():
        prior = {(r["task_id"], r["robot"]): TaskRecord(**r) for r in json.loads((root / "records.json").read_text())}
    ids = Counter(TaskSpec.model_validate_json(Path(te.task).read_text()).id for te in tasks)
    for n, te in enumerate(tasks, 1):
        task = TaskSpec.model_validate_json(Path(te.task).read_text())
        seed = load_seed(te.seed_skill)
        robot = te.robot or task.scene.robot.name
        env = te.env or default_env
        specs[(task.id, robot)] = (te, task, seed, root / (task.id if ids[task.id] == 1 else f"{task.id}__{robot}"))
        old = prior.get((task.id, robot))
        tdir = specs[(task.id, robot)][3]  # one folder per (task, robot)
        if old is not None and old.status == "done":  # resume: finished before the interruption
            records.append(old)
            say(f"[{n}/{len(tasks)}] {task.id}: done before (held-out {old.heldout}), skipped")
            continue
        if old is None:
            with (root / "curriculum.md").open("a") as f:
                f.write(curriculum_entry(n, store, tasks[n - 1:], te) + "\n")
        rec = TaskRecord(task.id, robot, status="stage1")
        records.append(rec)
        write_progress(root, records, store)
        say(f"[{n}/{len(tasks)}] {task.id} on {robot} (library {store.sha(store.for_robot(robot))}, "
            f"{len(store.for_robot(robot))} entries shown)")
        w = run_worker(task, seed, improver_factory, store, task_dir=tdir, cfg=cfg, make_env=env, robot=robot, say=say)
        rec.v00_dev, rec.best_dev, rec.selected, rec.unseen, rec.library_sha = w.v00_dev, w.best_dev, w.best_label, w.unseen, w.library_sha
        held = stage2(task, w.best, env, tdir, cfg)
        rec.heldout, rec.heldout_rate, rec.status = f"{held.passes}/{held.n}", held.rate, "done"
        say(f"  held-out {held.passes}/{held.n}")
        for line in act_on_grades(store, w.consulted, robot=robot, task_id=task.id, sha=w.library_sha):
            say(f"  coordinator: {line}")
        rec.proposed = file_proposals(store, w, heldout=held)
        if rec.proposed:
            say(f"  verifying {len(rec.proposed)} proposal(s) blind: {', '.join(rec.proposed)}")
            rep = verify_task(store, rec.proposed, task, w.v00, improver_factory, make_env=env, robot=robot, cfg=cfg,
                              out_dir=root / "verification" / task.id, say=say)
            rec.promoted = [p["id"] for p in rep["proposals"] if store.get(p["id"]).status == "promoted"]
            rec.refuted = [p["id"] for p in rep["proposals"] if store.get(p["id"]).status == "refuted"]
            say(f"  verifier {rep['verdict']}: promoted {rec.promoted or 'none'}, refuted {rec.refuted or 'none'}")
        if library_md is not None:
            write_markdown(store, library_md)
        write_progress(root, records, store)
    if rerun:
        rerun_sweep(root, records, specs, improver_factory, store, cfg=cfg, default_env=default_env, library_md=library_md, say=say)
    write_progress(root, records, store)
    return records


def rerun_sweep(root, records, specs, improver_factory, store, *, cfg, default_env, library_md=None, say=print) -> None:
    """ASPIRE phase 3, once: tasks below `rerun_below` that ran under a library that has since
    changed are rerun from v00 against the final library, into <task>/rerun_02 (never overwriting).
    A rerun that scores WORSE marks the entries it saw that the first run did not as misleading there."""
    for rec in records:
        te, task, seed, tdir = specs[(rec.task_id, rec.robot)]
        now = store.sha(store.for_robot(rec.robot))
        if rec.heldout_rate is None or rec.heldout_rate >= cfg.rerun_below or rec.library_sha == now:
            continue
        say(f"rerun {rec.task_id}: held-out {rec.heldout} under library {rec.library_sha}; library now {now}")
        before = {x.id for x in store.all() if f"{rec.robot}/{rec.task_id}" in x.shown_to}
        env = te.env or default_env
        w = run_worker(task, seed, improver_factory, store, task_dir=tdir / "rerun_02", cfg=cfg,
                       make_env=env, robot=rec.robot, say=say)
        held = stage2(task, w.best, env, tdir / "rerun_02", cfg)
        new = [x.id for x in store.for_robot(rec.robot) if x.id not in before]
        verdict = "better" if held.rate > rec.heldout_rate else "worse" if held.rate < rec.heldout_rate else "same"
        rec.rerun = {"heldout": f"{held.passes}/{held.n}", "verdict": verdict, "library_sha": w.library_sha, "new_entries": new}
        act_on_grades(store, w.consulted, robot=rec.robot, task_id=rec.task_id, sha=w.library_sha)
        if verdict == "worse":
            for lid in new:
                store.add_grade(lid, Grade(robot=rec.robot, task_id=rec.task_id, verdict="misleading",
                                           evidence=f"rerun with it scored worse: held-out {rec.heldout} -> {held.passes}/{held.n}",
                                           library_sha=w.library_sha))
        say(f"  rerun held-out {held.passes}/{held.n} ({verdict})")
        if library_md is not None:
            write_markdown(store, library_md)
