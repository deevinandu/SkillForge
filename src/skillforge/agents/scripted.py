"""Offline stand-ins for the coding agent, for running the transfer experiment end to end before a
real agent (Claude Code or the API) is configured. Nothing here learns anything.

- `ScriptedLessonImprover`: a FakeImprover that, like ClaudeCodeImprover, takes the lessons text
  and files a lesson report. Its script is a list of steps per (task, robot): each step is a code
  edit plus the lesson the "agent" would write about it, with its own scope label. A step whose
  edit no longer applies (its old text is gone) is skipped.
- `LessonFollower`: an agent that follows one lesson exactly: it applies the lesson's recorded
  diff (`Provenance.diff`) to the skill it is given. Used for `curate.verify_lesson` and
  `curate.check_scope` (whose directives name the lesson), so a lesson's checks measure the
  lesson's code, not an agent's reading of it.

The scripts for the Franka->Franka experiment are in `experiments/franka_to_franka/fake_agent.json`.
Results with these stand-ins test the PIPELINE (library, checks, scope decisions, transfer
conditions, reports) on real simulated physics; they say nothing about how well an agent
discovers or follows lessons.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from skillforge.contracts import EvalReport, SkillSource, TaskSpec

from .budget import UsageMeter
from .lessons import LessonProposal, LessonReport, LessonStore
from .library import bump_version
from .patch import PatchError, apply_diff

_LESSON_ID = re.compile(r"\b(L\d{3}-[a-z0-9\-]+)")


class ScriptStep(BaseModel):
    replace: list[tuple[str, str]] = []  # literal (old, new) pairs, all occurrences; each old must be present
    insert_after: list[tuple[str, str]] = []  # (anchor line text, text to insert after the first line containing it)
    lesson: LessonProposal | None = None
    note: str = ""

    def apply(self, code: str) -> str | None:
        """The edited code, or None if the step does not apply to `code`."""
        for old, new in self.replace:
            if old not in code:
                return None
            code = code.replace(old, new)
        for anchor, text in self.insert_after:
            lines = code.split("\n")
            at = next((i for i, ln in enumerate(lines) if anchor in ln), None)
            if at is None:
                return None
            lines[at + 1:at + 1] = text.split("\n")
            code = "\n".join(lines)
        return code


def load_script(path: str | Path) -> dict[str, dict[str, list[ScriptStep]]]:
    """{task_id: {robot: [steps]}} from a JSON file (keys starting with '_' are comments)."""
    raw = json.loads(Path(path).read_text())
    return {t: {r: [ScriptStep.model_validate(s) for s in steps] for r, steps in robots.items() if not r.startswith("_")}
            for t, robots in raw.items() if not t.startswith("_")}


class ScriptedLessonImprover:
    def __init__(self, steps: list[ScriptStep], name: str = "scripted"):
        self.steps = list(steps)
        self.name = name
        self.calls = 0
        self.usage = UsageMeter()
        self.lessons_text = ""
        self.directive = ""
        self.lesson_report: LessonReport | None = None
        self.seen: list[str] = []

    def propose(self, task: TaskSpec, current: SkillSource, report: EvalReport) -> SkillSource:
        self.calls += 1
        self.seen.append(self.lessons_text)
        self.lesson_report = None
        while self.steps:
            step = self.steps.pop(0)
            code = step.apply(current.code)
            if code is None or code == current.code:
                continue
            if step.lesson is not None:
                self.lesson_report = LessonReport(proposal=step.lesson)
            return SkillSource(name=current.name, version=bump_version(current.version), code=code,
                               entrypoint=current.entrypoint, parent_version=current.version,
                               rationale=f"{self.name}: {step.note or (step.lesson.title if step.lesson else 'edit')}")
        return current  # nothing left that applies


class LessonFollower:
    """Applies the diff of the lesson its directive names. No lesson named, or a diff that does not
    apply: returns the skill unchanged (the loop and the checks treat that as 'not applied')."""

    def __init__(self, store: LessonStore):
        self.store = store
        self.calls = 0
        self.usage = UsageMeter()
        self.lessons_text = ""
        self.directive = ""
        self.lesson_report: LessonReport | None = None
        self.applied: list[str] = []
        self.errors: list[str] = []

    def propose(self, task: TaskSpec, current: SkillSource, report: EvalReport) -> SkillSource:
        self.calls += 1
        m = _LESSON_ID.search(self.directive or "")
        if not m:
            return current
        les = self.store.get(m.group(1))
        try:
            code = apply_diff(current.code, les.source.diff)
        except PatchError as e:
            self.errors.append(f"{les.id}: {e}")
            return current
        self.applied.append(les.id)
        return SkillSource(name=current.name, version=bump_version(current.version), code=code,
                           entrypoint=current.entrypoint, parent_version=current.version,
                           rationale=f"applied lesson {les.id}")
