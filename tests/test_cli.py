import json
from pathlib import Path

from skillforge.cli import load_seed_skill, main

TASK = str(Path(__file__).parent.parent / "tasks" / "stub_pick_cube_to_bin.json")


def test_cli_forge_with_fake_improver(tmp_path, capsys):
    rc = main([
        "forge", TASK, "--seed-skill", "pick_place", "--rounds", "2", "--rollouts", "10",
        "--improver", "fake", "--target", "1.01", "--library", str(tmp_path / "lib"), "--out", str(tmp_path / "forge"),
        "--no-lessons",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("\nround ") == 2 and "stopped: rounds" in out
    (hist,) = (tmp_path / "forge").glob("*/history.json")
    doc = json.loads(hist.read_text())
    assert doc["meta"]["improver"] == "fake" and len(doc["rounds"]) == 2
    assert doc["meta"]["lessons"] is None  # --no-lessons
    assert doc["meta"]["gate"] == "paired" and doc["gate"]["alpha"] == 0.1
    assert "paired vs 0.3.0 +" in out and " p=" in out  # the round line shows the paired counts
    assert (tmp_path / "lib" / "stub_pick_cube_to_bin" / "0.3.0" / "skill.py").exists()


def test_cli_claude_without_key_exits_cleanly(tmp_path, monkeypatch, capsys):
    for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(v, raising=False)
    rc = main(["forge", TASK, "--improver", "claude", "--library", str(tmp_path), "--out", str(tmp_path)])
    assert rc == 2 and "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_seed_skill_resolution(tmp_path):
    s = load_seed_skill("pick_place")
    assert (s.name, s.version, s.entrypoint) == ("pick_place", "0.3.0", "PickPlace")
    s = load_seed_skill("pick_place_v01")
    assert (s.name, s.version, s.entrypoint) == ("pick_place", "0.1.0", "PickPlaceV01")
    f = tmp_path / "my_skill.py"
    f.write_text("class A:\n    def reset(self, t): pass\n    def act(self, o): pass\n")
    assert load_seed_skill(str(f)).entrypoint == "A"


def test_cli_forge_uses_lessons_by_default_and_curates_them(tmp_path, monkeypatch, capsys):
    """Lessons are on by default, and a lesson the run proposes is verified by a fresh improver on
    unseen seeds and promoted, so the next run is shown it (no manual `lessons verify/admit`)."""
    from test_real_learn import PICKY

    import skillforge.cli as cli
    from skillforge.agents import FakeImprover
    from skillforge.agents.lessons import LessonProposal, LessonReport, LessonStore

    class Teaching(FakeImprover):
        def __init__(self):
            super().__init__([("LIMIT = 0.50", "LIMIT = 0.75")])
            self.lessons_text, self.directive, self.lesson_report = "", "", None

        def propose(self, task, current, report):
            out = super().propose(task, current, report)
            self.lesson_report = LessonReport(proposal=LessonProposal(
                title="Reach further", trigger="cubes beyond the reach limit are never picked",
                strategy="raise the reach limit", params={"LIMIT": 0.75}, scope="general"))
            return out

    monkeypatch.chdir(tmp_path)  # the default --lessons library/entries is relative: keep it in tmp
    monkeypatch.setattr(cli, "make_improver", lambda kind, args: Teaching())
    (tmp_path / "picky.py").write_text(PICKY.replace("LIMIT = 0.55", "LIMIT = 0.50"))  # about half the cubes refused
    rc = main(["forge", TASK, "--seed-skill", str(tmp_path / "picky.py") + ":Picky", "--rounds", "2", "--rollouts", "30",
               "--improver", "fake", "--target", "1.01", "--library", "lib", "--out", "forge", "--verify-seeds", "1000-1029",
               "--env", "skillforge.sim:StubEnv"])
    assert rc == 0
    out = capsys.readouterr().out
    store = LessonStore(tmp_path / "library" / "entries")
    (les,) = store.all()
    assert f"verifying lesson {les.id}" in out
    assert les.status == "promoted" and les.verification["verdict"] == "verified"  # curated, not left 'proposed'
    hist = json.loads(next((tmp_path / "forge").glob("*/history.json")).read_text())
    assert hist["meta"]["lessons"] == "library/entries" and hist["rounds"][-1]["lesson_proposed"] == les.id
    assert [x.id for x in store.for_robot("point_gripper")] == [les.id]  # the next run on this robot is shown it


def test_cli_forge_from_scratch_starts_from_the_blank_skill(tmp_path, capsys):
    from skillforge.cli import SCRATCH_DIRECTIVE

    rc = main([
        "forge", TASK, "--from-scratch", "--rounds", "1", "--rollouts", "5", "--improver", "null",
        "--library", str(tmp_path / "lib"), "--out", str(tmp_path / "forge"),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "seed scratch@0.0.0" in out and "0/5" in out  # the blank skill holds still: nothing succeeds
    (hist,) = (tmp_path / "forge").glob("*/history.json")
    meta = json.loads(hist.read_text())["meta"]
    assert meta["from_scratch"] is True and meta["seed_skill"] == "blank:Scratch"
    assert "do not read" in SCRATCH_DIRECTIVE  # ASPIRE: no external baseline code


def test_cli_forge_from_scratch_resumes_from_a_given_version(tmp_path, capsys):
    """An interrupted from-scratch run continues from its best version, still with the scratch directive."""
    f = tmp_path / "mine.py"
    f.write_text((Path(__file__).parents[1] / "src/skillforge/skills/blank.py").read_text()
                 .replace('name = "scratch"', 'name = "mine"'))
    rc = main([
        "forge", TASK, "--from-scratch", "--resume-from", f"{f}:Scratch", "--rounds", "1", "--rollouts", "5",
        "--improver", "null", "--library", str(tmp_path / "lib"), "--out", str(tmp_path / "forge"),
    ])
    assert rc == 0
    assert "seed mine@" in capsys.readouterr().out
    (hist,) = (tmp_path / "forge").glob("*/history.json")
    meta = json.loads(hist.read_text())["meta"]
    assert meta["from_scratch"] is True and meta["seed_skill"] == f"{f}:Scratch"
