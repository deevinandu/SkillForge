"""T7: learning from a real session (skillforge/real/learn.py), on the stub sim.

The skill under test refuses to pick a cube beyond x = LIMIT. A real trial whose cube was MEASURED
at x = 0.60 therefore fails again in sim (reproduced) and a scripted improver repairs it by raising
the limit. A trial measured at the nominal spot passes in sim: a sim-to-real gap, not repaired.
"""

import json

import pytest

from skillforge.agents import FakeImprover, SkillLibrary
from skillforge.agents.lessons import LessonProposal, LessonReport, LessonStore
from skillforge.contracts import SkillSource
from skillforge.eval import evaluate

PICKY = '''
from skillforge.contracts import Action
from skillforge.skills.pick_place import PickPlace

LIMIT = 0.55


class Picky(PickPlace):
    """PickPlace that will not reach for a cube beyond x = LIMIT."""

    name = "picky"
    version = "0.1.0"

    def reset(self, task):
        super().reset(task)
        self.refuse = None  # decided once, from where the cube starts

    def act(self, obs):
        if self.refuse is None:
            self.refuse = bool(obs.objects["cube"].pos[0] > LIMIT)
        if self.refuse:
            return Action(ee_pos=obs.ee_pos, ee_quat=obs.ee_quat, gripper=0.0)
        return super().act(obs)
'''
RAISE_LIMIT = ("LIMIT = 0.55", "LIMIT = 0.75")
INVERT = ("pos[0] > LIMIT", "pos[0] < LIMIT")  # repairs the far cube, refuses every ordinary one


class TeachingImprover(FakeImprover):
    """A scripted improver that also takes lessons and a directive, and files a LESSONS.json."""

    seen_directives: list[str] = []

    def __init__(self, script):
        super().__init__(script)
        self.lessons_text = ""
        self.directive = ""
        self.lesson_report = None

    def propose(self, task, current, report):
        TeachingImprover.seen_directives.append(self.directive)
        out = super().propose(task, current, report)
        self.lesson_report = LessonReport(proposal=LessonProposal(
            title="Reach for far objects", topic="grasp", failure_signature=["timeout"],
            trigger="the object is further out than the skill will reach", strategy="raise the reach limit",
            params={"LIMIT": 0.75}, scope="general", scope_reason="any arm"))
        return out


def write_session(path, task, trials, version="0.1.0"):
    path.mkdir(parents=True)
    (path / "real.json").write_text(json.dumps({
        "mode": "hardware", "task_id": task.id, "skill": "picky", "skill_version": version, "trials": trials}))
    return path


def trial(seed, ok, dx=0.0, failure="timeout", note=""):
    return {"seed": seed, "label_success": ok, "label_failure": None if ok else failure, "note": note,
            "measured": {"cube.placed_dx": dx, "cube.placed_dy": 0.0}}


@pytest.fixture
def setup(stub_task, tmp_path):
    from skillforge.sim import StubEnv

    src = SkillSource(name="picky", version="0.1.0", code=PICKY, entrypoint="Picky")
    lib = SkillLibrary(tmp_path / "library")
    from skillforge.skills import load_skill

    report, _ = evaluate(StubEnv, load_skill(src), stub_task, range(10))
    assert report.n_success == 10  # ordinary placements are all inside the limit
    lib.add(src, report, True, note="deployed")
    TeachingImprover.seen_directives = []
    return lib, tmp_path


def run_learn(stub_task, session, lib, tmp, script, **kw):
    from skillforge.real.learn import learn_from_session

    return learn_from_session(
        session, stub_task, library=lib, make_env="skillforge.sim:StubEnv",
        improver_factory=lambda: TeachingImprover(list(script)),
        tasks_dir=tmp / "pinned" / "tasks", baselines_dir=tmp / "pinned" / "baselines",
        case_seeds=5, nominal_seeds=range(10), rounds=2, verify_seeds=range(1000, 1010), say=lambda s: None, **kw)


def test_a_reproduced_real_failure_is_repaired_kept_and_taught(stub_task, setup):
    lib, tmp = setup
    lessons = LessonStore(tmp / "lessons")
    session = write_session(tmp / "s1", stub_task, [
        trial(0, True), trial(1, False, dx=0.10, note="it never reached for the cube"), trial(2, False, dx=0.0)])
    rep = run_learn(stub_task, session, lib, tmp, [RAISE_LIMIT], lessons=lessons)

    by_seed = {c.seed: c for c in rep.cases}
    assert set(by_seed) == {1, 2}  # only failures are pinned
    gap, fixed = by_seed[2], by_seed[1]
    assert (gap.reproduced, gap.outcome, gap.sim_before) == (False, "gap", "5/5")  # twin does not reproduce it
    assert (fixed.reproduced, fixed.sim_before, fixed.outcome, fixed.sim_after) == (True, "0/5", "repaired", "5/5")
    assert fixed.nominal["verdict"] == "neutral"  # the ordinary task is not worse
    # the improver was told what happened on the arm, operator's words included
    assert any("trial 1" in d and "never reached" in d for d in TeachingImprover.seen_directives)
    # the repair is in the library under the ORDINARY task, accepted, ready for a person to approve
    assert rep.final_version == fixed.repaired_version != "0.1.0"
    assert lib.meta(stub_task.id, rep.final_version)["accepted"]
    assert "LIMIT = 0.75" in lib.load(stub_task.id, rep.final_version)[0].code
    # the lesson says which real trial it answers, was verified by a fresh improver and promoted for this arm
    (lid,) = fixed.lessons
    les = lessons.get(lid)
    assert les.source.real["seed"] == 1 and les.source.real["session"] == "s1"
    assert les.status == "promoted" and rep.lessons_promoted == [lid]
    assert les.scope.label() == "robot:point_gripper_lab"  # checked on no other robot yet: this arm only
    assert [x.id for x in lessons.for_robot("point_gripper_lab")] == [lid]  # the next improver here sees it
    assert lessons.for_robot("point_gripper") == []  # ...the sim robot without the lab's evidence does not
    from skillforge.agents.lessons import render

    text = render(lessons.for_robot("point_gripper_lab"), robot="point_gripper_lab")
    assert 'From the real arm: trial 1 (timeout), operator: "it never reached for the cube"' in text
    side = json.loads((session / "learn.json").read_text())
    assert side["final_version"] == rep.final_version and len(side["cases"]) == 2
    # the pinned cases are kept with the session (out of git until a person adds them)
    assert sorted(p.name for p in (tmp / "pinned" / "tasks").iterdir()) == [
        "stub_pick_cube_to_bin_real_seed1.json", "stub_pick_cube_to_bin_real_seed2.json"]


def test_a_repair_that_breaks_the_ordinary_task_is_not_kept(stub_task, setup):
    lib, tmp = setup
    lessons = LessonStore(tmp / "lessons")
    session = write_session(tmp / "s2", stub_task, [trial(1, False, dx=0.10)])
    rep = run_learn(stub_task, session, lib, tmp, [INVERT], lessons=lessons)
    (c,) = rep.cases
    assert (c.outcome, c.sim_after, c.nominal["verdict"]) == ("worse_on_task", "5/5", "hurts")
    assert rep.final_version == "0.1.0" and lib.versions(stub_task.id) == ["0.1.0"]
    (lid,) = c.lessons
    assert lessons.get(lid).status == "refuted" and lessons.promoted() == []


def test_no_repair_and_rerunning_reuses_the_pinned_cases(stub_task, setup):
    lib, tmp = setup
    session = write_session(tmp / "s3", stub_task, [trial(1, False, dx=0.10)])
    rep = run_learn(stub_task, session, lib, tmp, [], lessons=None)  # an improver with nothing to offer
    assert rep.cases[0].outcome == "not_repaired" and rep.final_version == "0.1.0"
    rep = run_learn(stub_task, session, lib, tmp, [], lessons=None)  # again: the pinned task file is reused
    assert rep.cases[0].task_path.endswith("stub_pick_cube_to_bin_real_seed1.json")


def test_cli_learn_and_run_sh_help(stub_task, setup, capsys):
    import subprocess

    from skillforge.real import cli

    lib, tmp = setup
    session = write_session(tmp / "s4", stub_task, [trial(1, False, dx=0.10)])
    with pytest.raises(SystemExit):  # the improver must be chosen explicitly (it may cost money)
        cli.main(["learn", stub_task.id, str(session)])
    cli.main(["learn", "tasks/stub_pick_cube_to_bin.json", str(session), "--improver", "null", "--library", str(lib.root),
              "--lessons", str(tmp / "lessons"), "--env", "skillforge.sim:StubEnv", "--case-seeds", "3",
              "--task-seeds", "5", "--rounds", "2"])
    out = capsys.readouterr().out
    assert "trial 1 (timeout): sim 0/3; reproduced; no repair passed the gate" in out
    assert (session / "learn.json").exists()
    help_text = subprocess.run(["bash", "run.sh", "help"], capture_output=True, text=True).stdout
    assert "./run.sh learn [SESSION]" in help_text and "Real-arm order" in help_text


def test_register_a_skill_file_scored_on_a_chosen_env(stub_task, tmp_path, capsys):
    """`skillforge.real register --skill-file ... --env ...`: a campaign's selected version (a file,
    not an installed module) goes into the library under a chosen version, scored on the env given."""
    from skillforge.real import cli

    (tmp_path / "picky.py").write_text(PICKY.replace("LIMIT = 0.55", "LIMIT = 0.75"))
    cli.main(["register", "tasks/stub_pick_cube_to_bin.json", "--skill-file", str(tmp_path / "picky.py") + ":Picky",
              "--version", "0.2.2", "--env", "skillforge.sim:StubEnv", "--seeds", "0-9", "--min-lower", "0.5",
              "--library", str(tmp_path / "lib")])
    out = capsys.readouterr().out
    assert "on skillforge.sim:StubEnv; sim 10/10" in out and "accepted into" in out
    lib = SkillLibrary(tmp_path / "lib")
    src, _ = lib.load(stub_task.id, "0.2.2")
    assert "LIMIT = 0.75" in src.code and lib.meta(stub_task.id, "0.2.2")["accepted"]
    assert "--env skillforge.real.camera_twin:make_env" in open("run.sh").read()  # ./run.sh learn repairs on the camera twin
