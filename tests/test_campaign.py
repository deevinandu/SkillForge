"""T3: the ASPIRE campaign (agents/campaign.py) and the rendered skill library (agents/skill_library.py).

On the stub sim with the reach-limited test skill (tests/test_real_learn.py: PICKY refuses cubes
beyond x = LIMIT): task A starts at LIMIT 0.50 (about half the cubes refused), a scripted worker
raises the limit and proposes the lesson, a FRESH scripted verifier reproduces it from v00 and the
text, and the coordinator promotes it. Task B (the same skill on a second robot name) is shown the
entry, grades it useful, and the library records the transfer.
"""

import json
import re

from test_real_learn import PICKY

from skillforge.agents import FakeImprover
from skillforge.agents.campaign import CampaignConfig, TaskEntry, init_campaign, run_campaign
from skillforge.agents.lessons import ConsultedGrade, LessonProposal, LessonReport, LessonStore
from skillforge.agents.skill_library import lint
from skillforge.contracts import SkillSource

TASK = "tasks/stub_pick_cube_to_bin.json"
RAISE = ("LIMIT = 0.50", "LIMIT = 0.75")


class ScriptedAgent(FakeImprover):
    """Worker or verifier: applies RAISE, grades every lesson it was shown `useful`, and (as a
    worker on a task it improves) proposes the lesson."""

    calls: list[dict] = []

    def __init__(self, propose_lesson=True):
        super().__init__([RAISE, RAISE])
        self.propose_lesson = propose_lesson
        self.lessons_text = self.directive = ""
        self.lesson_report = None

    def propose(self, task, current, report):
        ScriptedAgent.calls.append({"task": task.id, "directive": self.directive, "lessons": self.lessons_text,
                                    "code_limit": re.search(r"LIMIT = ([0-9.]+)", current.code).group(1)})
        out = super().propose(task, current, report)
        shown = re.findall(r"### (L\d{3}-[\w-]+)", self.lessons_text)
        verifying = "VERIFIER" in self.directive
        prop = None if verifying or not self.propose_lesson or "LIMIT = 0.50" not in current.code else LessonProposal(
            title="Reach for far objects", topic="grasp", failure_signature=["timeout"],
            trigger="cubes beyond the skill's reach limit are never picked (timeout, arm idle)",
            strategy="raise the reach limit LIMIT so far placements are attempted; it costs nothing on near ones",
            code="LIMIT = 0.75\nif obs.objects['cube'].pos[0] > LIMIT:\n    hold()", params={"LIMIT": 0.75},
            scope="general", scope_reason="reach limits are a property of the skill, not the arm")
        self.lesson_report = LessonReport(
            consulted=[ConsultedGrade(lesson=i, verdict="useful", evidence="applied: far cubes now picked") for i in shown],
            proposal=prop)
        return out.model_copy(update={"rationale": "raised the reach limit 0.50 -> 0.75 so far cubes are attempted"})


def _setup(tmp_path):
    (tmp_path / "picky.py").write_text(PICKY.replace("LIMIT = 0.55", "LIMIT = 0.50"))
    tasks = [TaskEntry(task=TASK, seed_skill=str(tmp_path / "picky.py") + ":Picky", why="learn the reach lesson"),
             TaskEntry(task=TASK, seed_skill=str(tmp_path / "picky.py") + ":Picky", robot="second_arm",
                       why="does it transfer to another arm")]
    cfg = CampaignConfig(dev_seeds=list(range(0, 12)), unseen_seeds=list(range(200, 206)), heldout_seeds=list(range(300, 312)),
                         verify_seeds=list(range(400, 410)), per_mode=2, total=2, scope_method="agent")
    return tasks, cfg


def load_seed(ref):
    path, _, cls = ref.partition(":")
    from pathlib import Path

    return SkillSource(name="picky", version="0.1.0", code=Path(path).read_text(), entrypoint=cls)


def test_a_campaign_learns_verifies_promotes_and_transfers(tmp_path):
    tasks, cfg = _setup(tmp_path)
    root = init_campaign(tmp_path / "camp", tasks, cfg)
    store = LessonStore(tmp_path / "library" / "entries")
    ScriptedAgent.calls = []
    records = run_campaign(root, tasks, lambda env: ScriptedAgent(), store, cfg=cfg, default_env="skillforge.sim:StubEnv",
                           load_seed=load_seed, library_md=tmp_path / "library", say=lambda s: None, rerun=False)
    a, b = records
    # --- worker A: every attempt recorded, the largest mode targeted, the fix kept
    rows = [json.loads(x) for x in (root / "stub_pick_cube_to_bin__point_gripper" / "attempts.jsonl").read_text().splitlines()]
    v00, v01 = rows[0], rows[1]
    assert v00["label"] == "v00" and v00["dev"][0] < 12 and v01["mode"] == "timeout"
    assert v01["kept"] and v01["dev"] == [12, 12] and v01["flipped_up"] and not v01["flipped_down"]
    assert "LIMIT = 0.75" in v01["diff"] and v01["change"].startswith("raised the reach limit")
    changelog = (root / "stub_pick_cube_to_bin__point_gripper" / "code" / "CHANGELOG.md").read_text()
    assert "v01 — timeout: raised the reach limit" in changelog and "KEPT" in changelog and "SELECTED: v01" in changelog
    assert (root / "stub_pick_cube_to_bin__point_gripper" / "code" / "v01.py").exists() and (root / "stub_pick_cube_to_bin__point_gripper" / "fix_code.py").exists()
    assert rows[-1]["label"] == "unseen-check" and rows[-1]["unseen"] == [6, 6]
    report = json.loads((root / "stub_pick_cube_to_bin__point_gripper" / "skill_report.json").read_text())
    assert report["proposed_new"][0]["title"] == "Reach for far objects" and report["proposed_new"][0]["attempt"] == "v01"
    assert "## What fixed them" in (root / "stub_pick_cube_to_bin__point_gripper" / "findings.md").read_text()
    assert json.loads((root / "stub_pick_cube_to_bin__point_gripper" / "validation" / "report.json").read_text())["rate"] == 1.0
    assert "timeout" in next(c for c in ScriptedAgent.calls if c["task"] == "stub_pick_cube_to_bin")["directive"]
    # --- verifier: fresh, from v00 (never the proposer's program), passed, candidate sound -> promoted
    ver = json.loads((root / "verification" / "stub_pick_cube_to_bin" / "verification_report.json").read_text())
    assert ver["verdict"] == "verified" and ver["proposals"][0]["disposition"] == "sound"
    vcall = next(c for c in ScriptedAgent.calls if "VERIFIER" in c["directive"])
    assert vcall["code_limit"] == "0.50" and "Candidates under test" in vcall["lessons"]
    (lid,) = a.promoted
    les = store.get(lid)
    assert les.status == "promoted" and les.scope.label() == "general" and lint(les) == []
    # --- task B, another arm: shown the entry, graded it useful -> transfer recorded
    assert lid in next(c for c in ScriptedAgent.calls if c["task"] == "stub_pick_cube_to_bin" and "second" not in c["lessons"]
                       and lid in c["lessons"])["lessons"]
    assert b.robot == "second_arm" and "second_arm/stub_pick_cube_to_bin" in store.get(lid).shown_to
    assert any(g.robot == "second_arm" and g.verdict == "useful" for g in store.get(lid).grades)
    # --- the library on disk, ASPIRE-style
    md = (tmp_path / "library" / "grasp.md").read_text()
    assert "## Reach for far objects" in md and "**Trigger.**" in md and "```python" in md
    assert "**Transfer.** useful on second_arm/stub_pick_cube_to_bin" in md
    assert "Verifier reproduced it blind" in md
    index = json.loads((tmp_path / "library" / "INDEX.json").read_text())
    assert index["entries"][0]["useful_elsewhere"] == ["second_arm/stub_pick_cube_to_bin"]
    assert "source" in (tmp_path / "library" / "TRANSFER.md").read_text()
    assert "Picked:" in (root / "curriculum.md").read_text() and "| stub_pick_cube_to_bin |" in (root / "progress.md").read_text()


def test_a_wrong_grade_retires_an_entry_and_a_refuted_proposal_stays_out(tmp_path):
    from skillforge.agents.campaign import act_on_grades
    from skillforge.agents.lessons import Lesson, Provenance, Scope

    store = LessonStore(tmp_path / "entries")
    les = store.propose(Lesson(id="L001-x", title="x", trigger="t", strategy="do the thing in five words",
                               source=Provenance(robot="r", task_id="a", skill="s", parent_version="0", version="1")))
    store.set_verification(les.id, True, {})
    store.set_scope(les.id, Scope(kind="general"), "agent")
    store.promote(les.id)
    done = act_on_grades(store, [{"lesson": les.id, "verdict": "wrong", "evidence": "the constant is in degrees, not radians"}],
                         robot="r", task_id="b", sha="abc")
    assert done == ["retired L001-x (wrong on b)"] and store.get(les.id).status == "retired"
    assert store.for_robot("r") == []  # a retired entry is never shown again


def test_cli_campaign_with_null_improver_and_library_commands(tmp_path, monkeypatch, capsys):
    from skillforge.cli import main

    tasks, _ = _setup(tmp_path)
    (tmp_path / "tasks.json").write_text(json.dumps([t.__dict__ for t in tasks[:1]]))
    task_abs = str((__import__("pathlib").Path(TASK)).resolve())
    data = json.loads((tmp_path / "tasks.json").read_text())
    data[0]["task"] = task_abs
    (tmp_path / "tasks.json").write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    rc = main(["campaign", "tasks.json", "--improver", "null", "--env", "skillforge.sim:StubEnv", "--dev-seeds", "0-5",
               "--unseen-seeds", "200-202", "--heldout-seeds", "300-305", "--verify-seeds", "400-404", "--total", "1", "--no-rerun"])
    assert rc == 0 and "| stub_pick_cube_to_bin |" in capsys.readouterr().out
    assert (tmp_path / "runs" / "campaigns" / "LATEST").is_symlink()
    assert main(["library", "render"]) == 0 and (tmp_path / "library" / "README.md").exists()
    assert main(["library", "lint"]) == 0


def test_a_worker_resumes_from_its_attempt_log(tmp_path):
    """An interrupted worker (laptop off) continues after its last recorded attempt: the kept
    version is rebuilt from code/vNN.py and re-scored, the budget used so far is counted."""
    import json as _json

    from skillforge.agents.campaign import run_worker

    tasks, cfg = _setup(tmp_path)
    from skillforge.contracts import TaskSpec

    task = TaskSpec.model_validate_json(open(TASK).read())
    seed = load_seed(tasks[0].seed_skill)
    store = LessonStore(tmp_path / "entries")
    d = tmp_path / "task"
    cfg.total, cfg.per_mode = 1, 3
    w1 = run_worker(task, seed, lambda env: ScriptedAgent(), store, task_dir=d, cfg=cfg,
                    make_env="skillforge.sim:StubEnv", robot="r", say=lambda s: None)
    assert w1.best_label == "v01" and w1.best_dev == "12/12"
    cfg.total = 2
    lines = []
    w2 = run_worker(task, seed, lambda env: ScriptedAgent(), store, task_dir=d, cfg=cfg,
                    make_env="skillforge.sim:StubEnv", robot="r", say=lines.append)
    assert any("resumed after v01: best v01 12/12" in x for x in lines)
    labels = [_json.loads(x)["label"] for x in (d / "attempts.jsonl").read_text().splitlines()]
    assert labels[:2] == ["v00", "v01"] and labels.count("v00") == 1  # nothing redone
    assert w2.best_label == "v01" and w2.proposals and w2.proposals[0]["attempt"] == "v01"
