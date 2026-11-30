"""The skill library as ASPIRE keeps it: one Markdown file per topic, written for an agent to read.

ASPIRE (Lu et al. 2026, arXiv:2607.00272; NVlabs/ASPIRE `.claude/skills/iterative-debugging/
skills/`) stores what repairs taught as topic files (`grasp.md`, `transport.md`, ...). An entry is a
subsection: **Trigger** (the symptom or scene condition), **Code** (the working 5-20 line snippet),
**Why it works + evidence**, a **Limits.** line. Entries state what is TRUE NOW; their history lives
in `<topic>-changelog.md`. Nothing enters without a verifier reproducing the fix from the text alone.

Here the source of truth is the lesson store (`lessons.LessonStore`, one JSON per entry, every
status kept) and these files are rendered from it, so they never drift from the record. What this
adds to ASPIRE's format:
- **Scope**: `general` or `robot:<name>`, and the robot the numbers were measured on;
- **Transfer**: the tasks (and robots) beyond the source task where a worker graded the entry
  `useful`, and where it was `misleading`/`wrong` (negative transfer), with evidence; ASPIRE only
  says transfer "accumulates" in later reports;
- **Precondition**: ASPIRE's runnable check for a broad trigger, as its own line;
- `INDEX.json` + `TRANSFER.md`: every entry with status, scope, and a lesson x task matrix.

`lint(lesson)` is ASPIRE's `lint_skills.py` for our entries.
"""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from pathlib import Path

from .lessons import TOPICS, Lesson, LessonStore

TOPIC_DESCRIPTIONS = {
    "perception": "Seeing the scene: which object is which, where it is, when an estimate is stale or blocked.",
    "grasp": "Choosing and closing a grasp: approach, finger axis, grip force, checking the hold.",
    "transport": "Moving a held object: speed and acceleration, carry height, clearance from neighbours.",
    "place": "Putting an object down exactly: alignment, descent, release, settling.",
    "recover": "Noticing that something went wrong and getting back: re-grasp, stand up, rebuild.",
    "control": "Arm and controller behaviour: IK reach, tracking lag, timeouts, step budgets.",
    "other": "Anything that does not fit above.",
}

HOW_ENTRIES_ARRIVE = """\
## How an entry gets here

Nothing is written here by the agent that discovered it. An entry arrives only by this route, and
every step is on disk:

    worker proposes  ->  verifier reproduces the fix  ->  coordinator promotes
    (skill_report.json)  from the proposal ALONE          (lesson JSON -> these files)
                         (verification_report.json)

The verifier gets the library and the proposal, and is denied the proposer's program, findings and
attempts. An entry here means: written down, on its own, this was enough for an agent that had never
seen the solution. It does NOT mean the entry generalizes: that evidence is the **Transfer** line,
filled in as later tasks grade the entry `useful` (or not) in their own reports.
"""


def _code_ok(code: str) -> str | None:
    if not code.strip():
        return None
    try:
        ast.parse(code)
    except SyntaxError as e:
        return f"code does not parse: {e.msg} (line {e.lineno})"
    return None


def lint(les: Lesson) -> list[str]:
    """Problems that keep a verifier (or any reader) from applying the entry as written.
    ASPIRE's rules, as far as they apply to our entries."""
    out = []
    if not les.trigger.strip():
        out.append("no trigger: a reader cannot tell when it applies")
    if len(les.strategy.split()) < 5:
        out.append("strategy too short to follow without the proposer's code")
    if les.code.strip():
        if (e := _code_ok(les.code)) is not None:
            out.append(e)
        if les.code.count("\n") > 40:
            out.append("code sketch over 40 lines: give the 5-20 lines that do it")
    words = len(f"{les.trigger} {les.precondition} {les.strategy}".split())
    if words > 400:
        out.append(f"{words} words: an entry over ~400 words is narrating, not instructing")
    for k in les.params:
        if k not in les.code and k not in les.strategy:
            out.append(f"number '{k}' is set but neither the code nor the strategy says what it is")
    return out


def _task_key(robot: str, task_id: str) -> str:
    return f"{robot}/{task_id}"


def transfer(les: Lesson) -> tuple[list, list]:
    """(useful elsewhere, misleading/wrong elsewhere): grades from tasks other than the source."""
    src = _task_key(les.source.robot, les.source.task_id)
    other = [g for g in les.grades if _task_key(g.robot, g.task_id) != src]
    return [g for g in other if g.verdict == "useful"], [g for g in other if g.verdict in ("misleading", "wrong")]


def render_entry(les: Lesson) -> str:
    s = les.source
    scope = les.scope.label() if les.scope else "undecided"
    out = [f"## {les.title}", "",
           f"`{les.id}` · scope **{scope}** · fixes {', '.join(les.failure_signature) or '-'} · "
           f"from {s.robot}/{s.task_id}", ""]
    out += [f"**Trigger.** {les.trigger}", ""]
    if les.precondition:
        out += [f"**Precondition.** {les.precondition}", ""]
    out += [f"**Do.** {les.strategy}", ""]
    if les.code.strip():
        out += ["```python", les.code.strip("\n"), "```", ""]
    if les.params:
        vals = ", ".join(f"`{k} = {v:g}`" for k, v in sorted(les.params.items()))
        out += [f"**Numbers** (measured on {s.robot}; a property of that arm and scene, re-measure elsewhere): {vals}", ""]
    ev = f"**Why it works + evidence.** {s.task_id}: {s.parent_version} -> {s.version}"
    if s.success_before is not None and s.success_after is not None:
        ev += f", dev {s.success_before:.0%} -> {s.success_after:.0%}"
    if s.gate:
        ev += f" (paired +{s.gate.get('cand_only')}/-{s.gate.get('best_only')}, p={s.gate.get('p_value', 1):.3g})"
    if s.heldout:
        ev += f"; held-out {s.heldout.get('n_success')}/{s.heldout.get('n')}"
    if s.real:
        ev += f"; answers real-arm trial {s.real.get('seed')} ({s.real.get('failure')})"
    v = les.verification or {}
    if v.get("verdict") == "verified":
        ev += f". Verifier reproduced it blind: {v.get('passes', '?')}/{v.get('trials', '?')} on attempt {v.get('attempts_used', '?')}"
    out += [ev + ".", ""]
    useful, bad = transfer(les)
    if useful or bad:
        parts = [f"useful on {g.robot}/{g.task_id} ({g.evidence[:120]})" for g in useful]
        parts += [f"**{g.verdict}** on {g.robot}/{g.task_id} ({g.evidence[:160]})" for g in bad]
        out += ["**Transfer.** " + "; ".join(parts) + ".", ""]
    else:
        out += ["**Transfer.** not yet confirmed beyond its source task.", ""]
    for c in les.scope_checks:
        out += [f"**Checked on {c.robot}/{c.task_id}:** {c.verdict} (+{c.cand_only}/-{c.best_only})", ""]
    lim = list(les.limits) + [f"{g.robot}/{g.task_id}: {g.evidence[:200]}" for g in bad if g.robot == s.robot]
    if lim:
        out += ["**Limits.** " + " ".join(lim), ""]
    return "\n".join(out)


def render_topic(topic: str, lessons: list[Lesson], sha: str) -> str:
    desc = TOPIC_DESCRIPTIONS.get(topic, "")
    out = ["---", f"name: {topic}", f"description: {desc}", "---", "", f"# {topic.capitalize()}", "",
           f"> Library {sha}. Entries are verified repairs; each says when it applies, what to do, the code,",
           "> the evidence, which robots it is for, and where it has (and has not) transferred.", ""]
    if not lessons:
        out.append("_No verified entries yet._")
    for les in sorted(lessons, key=lambda x: x.id):
        out += ["---", "", render_entry(les)]
    return "\n".join(out).rstrip() + "\n"


def render_changelog(topic: str, lessons: list[Lesson]) -> str:
    out = [f"# {topic.capitalize()}: changelog", "",
           "What was proposed and refuted, retired, or repaired, with why. Entries in "
           f"`{topic}.md` say what is true now; their history is here.", ""]
    for les in sorted(lessons, key=lambda x: x.id):
        out.append(f"## {les.id}: {les.title} [{les.status}]")
        out.append("")
        v = les.verification or {}
        if v.get("verdict") in ("refuted",) or v.get("gaps"):
            out.append(f"- verification: {v.get('verdict')}; gaps: {'; '.join(v.get('gaps', [])) or v.get('reason', '-')}")
        out += [f"- {h}" for h in les.history]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def write_markdown(store: LessonStore, out: str | Path) -> Path:
    """Render the library: README.md, <topic>.md (promoted entries), <topic>-changelog.md (all),
    TRANSFER.md (lesson x task matrix), INDEX.json. Returns the directory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    allx = store.all()
    sha = store.sha()
    by_topic: dict[str, list[Lesson]] = defaultdict(list)
    for les in allx:
        by_topic[les.topic if les.topic in TOPICS else "other"].append(les)
    for topic in TOPICS:
        promoted = [x for x in by_topic.get(topic, []) if x.status == "promoted"]
        (out / f"{topic}.md").write_text(render_topic(topic, promoted, sha))
        (out / f"{topic}-changelog.md").write_text(render_changelog(topic, by_topic.get(topic, [])))
    proposed = sorted((x for x in allx if x.status == "proposed"), key=lambda x: x.id)
    (out / "PROPOSED.md").write_text(
        "# Proposed entries (not yet in the library)\n\nEach waits for a blind verifier to reproduce its fix from the "
        "text alone; until then no improver is shown it.\n\n" + "\n---\n\n".join(render_entry(x) for x in proposed) + "\n")
    rows = ["| Entry | Topic | Status | Scope | From | Transfer (useful / bad elsewhere) |", "|---|---|---|---|---|---|"]
    for les in sorted(allx, key=lambda x: x.id):
        u, b = transfer(les)
        rows.append(f"| `{les.id}` {les.title} | {les.topic} | {les.status} | {les.scope.label() if les.scope else '-'} | "
                    f"{les.source.robot}/{les.source.task_id} | {len(u)} / {len(b)} |")
    files = "\n".join(f"| [{t}.md]({t}.md) | {TOPIC_DESCRIPTIONS[t]} |" for t in TOPICS)
    (out / "README.md").write_text(
        f"# SkillForge skill library\n\nLibrary hash `{sha}` (promoted entries only). Built on ASPIRE's skill "
        "library (docs/LESSONS.md); generated from the lesson store, do not edit by hand.\n\n"
        f"| File | Covers |\n|---|---|\n{files}\n\n## Entries\n\n" + "\n".join(rows) + "\n\n" + HOW_ENTRIES_ARRIVE)
    tasks = sorted({_task_key(g.robot, g.task_id) for les in allx for g in les.grades}
                   | {t for les in allx for t in les.shown_to}
                   | {_task_key(les.source.robot, les.source.task_id) for les in allx})
    head = "| Entry | " + " | ".join(tasks) + " |"
    lines = [head, "|---" * (len(tasks) + 1) + "|"]
    for les in sorted((x for x in allx if x.status == "promoted"), key=lambda x: x.id):
        cells = []
        src = _task_key(les.source.robot, les.source.task_id)
        for t in tasks:
            gs = [g.verdict for g in les.grades if _task_key(g.robot, g.task_id) == t]
            mark = "source" if t == src else ("/".join(gs) if gs else ("shown, ungraded" if t in les.shown_to else ""))
            cells.append(mark)
        lines.append(f"| `{les.id}` | " + " | ".join(cells) + " |")
    (out / "TRANSFER.md").write_text(
        "# Transfer: where each promoted entry was used\n\n`source` = the task it was learned on; other cells are the "
        "grades workers gave it there (useful / misleading / wrong / not-applicable).\n\n" + "\n".join(lines) + "\n")
    index = {"sha": sha, "entries": [{
        "id": x.id, "title": x.title, "topic": x.topic, "status": x.status,
        "scope": x.scope.label() if x.scope else None, "source": _task_key(x.source.robot, x.source.task_id),
        "useful_elsewhere": [_task_key(g.robot, g.task_id) for g in transfer(x)[0]],
        "bad_elsewhere": [_task_key(g.robot, g.task_id) for g in transfer(x)[1]],
        "lint": lint(x)} for x in sorted(allx, key=lambda x: x.id)]}
    (out / "INDEX.json").write_text(json.dumps(index, indent=2) + "\n")
    return out
