"""The Franka -> Franka transfer runner (agents/transfer.py) end to end on the stub env with the
scripted agent, plus the pieces: the diff applier, the scripted agents, the arm twins."""

import json
from pathlib import Path

import numpy as np
import pytest
from _skills import PARTIAL

from skillforge.agents.curate import unified_diff
from skillforge.agents.lessons import LessonProposal, LessonStore
from skillforge.agents.patch import PatchError, apply_all, apply_diff
from skillforge.agents.scripted import ScriptedLessonImprover, ScriptStep, load_script
from skillforge.agents.transfer import TransferConfig, run
from skillforge.contracts import Action, SkillSource, TaskSpec
from skillforge.sim.arm_twin import ArmQuirks, ArmTwinEnv, load_quirks

ROOT = Path(__file__).resolve().parents[1]
STUB = ROOT / "tasks" / "stub_pick_cube_to_bin.json"


def _src(code, v="1"):
    return SkillSource(name="t", version=v, code=code, entrypoint="Skill")


# ------------------------------------------------------------------ patch


def test_apply_diff_round_trips_and_tolerates_moved_code():
    a = "\n".join(f"line {i}" for i in range(40))
    b = a.replace("line 5", "LINE five").replace("line 30", "line 30\nextra")
    d = unified_diff(_src(a), _src(b, "2"))
    assert apply_diff(a, d) == b
    assert apply_diff("header\nmore\n" + a, d) == "header\nmore\n" + b  # shifted: still found
    with pytest.raises(PatchError):
        apply_diff(a.replace("line 4", "changed"), d)  # its context is gone
    code, done, failed = apply_all(a, [("L1", d), ("L2", d)])  # the second no longer applies
    assert code == b and done == ["L1"] and failed[0][0] == "L2"


# ------------------------------------------------------------------ scripted agents


def test_scripted_improver_skips_steps_that_do_not_apply_and_files_its_lesson():
    les = LessonProposal(title="never give up", trigger="t", strategy="s", scope="general")
    steps = [ScriptStep(replace=[("not in the code", "x")]), ScriptStep(replace=[("< -0.1", "< -9.9")], lesson=les)]
    imp = ScriptedLessonImprover(steps)
    rep = None  # the scripted agent does not read the report
    cand = imp.propose(None, _src(PARTIAL), rep)
    assert "< -9.9" in cand.code and imp.lesson_report.proposal.title == "never give up"
    assert imp.propose(None, cand, rep).code == cand.code  # script exhausted: unchanged


def test_the_franka_fake_script_parses_and_every_step_applies_to_its_seed_skill():
    """experiments/franka_to_franka: each scripted edit must apply to the skill it is meant for,
    in order (otherwise the fake agent silently does nothing on MuJoCo)."""
    from skillforge.cli import load_seed_skill

    cfg = TransferConfig.model_validate(json.loads((ROOT / "experiments" / "franka_to_franka" / "config.json").read_text()))
    script = load_script(ROOT / cfg.fake_script)
    for tref in cfg.tasks:
        task = TaskSpec.model_validate(json.loads((ROOT / tref.task).read_text()))
        seed = load_seed_skill(tref.seed_skill).code
        for robot in (cfg.source.robot, cfg.target.robot):
            steps = script[task.id][robot]
            assert steps, (task.id, robot)
            code = seed
            for st in steps:
                new = st.apply(code)
                if new is None and robot == cfg.target.robot:
                    continue  # target steps may already be in a transferred skill; skipped there
                assert new is not None and new != code, (task.id, robot, st.note)
                code = new
            compile(code, task.id, "exec")
            for st in steps:
                assert st.lesson is None or st.lesson.scope in ("general", f"robot:{robot}")


# ------------------------------------------------------------------ arm twins


def test_arm_twin_delays_the_gripper_and_hides_the_bias(stub_task):
    q = ArmQuirks(name="x", grip_delay=3, tcp_bias=(0.0, 0.0, 0.01), hide_force=True)
    env = ArmTwinEnv(stub_task, q)
    obs = env.reset(0)
    inner = env.env.reset(0)
    assert np.allclose(obs.ee_pos, inner.ee_pos - [0, 0, 0.01]) and obs.contact_force is None
    env.reset(0)
    widths = []
    for _ in range(6):
        obs, _ = env.step(Action(ee_pos=obs.ee_pos, ee_quat=obs.ee_quat, gripper=1.0))
        widths.append(obs.gripper_width)
    assert widths[0] == widths[2] == widths[0] and widths[-1] <= widths[0]  # nothing for the first steps
    assert load_quirks("franka_lab_1").grip_delay == 10 and not load_quirks("franka_lab_2").measured


# ------------------------------------------------------------------ the runner


def test_transfer_runs_end_to_end_on_the_stub(tmp_path, monkeypatch):
    """PARTIAL gives up on about half the seeds. The source arm's scripted agent removes that
    (a general lesson); it is verified, checked on another arm (helps), admitted general. On the
    target arm: copy and scoped start at 100% (one-shot); none starts at the seed's rate and needs
    its own repair."""
    seed = tmp_path / "partial.py"
    seed.write_text(PARTIAL)
    script = {
        "stub_pick_cube_to_bin": {
            "src": [{"replace": [["pos[1] < -0.1", "pos[1] < -9.9"]], "note": "never give up",
                     "lesson": {"title": "Never give up on a reachable cube", "topic": "grasp", "failure_signature": ["timeout"],
                                "trigger": "cube starts at y < -0.1", "strategy": "attempt every pick", "scope": "general",
                                "scope_reason": "any arm reaches both sides"}}],
            "tgt": [{"replace": [["pos[1] < -0.1", "pos[1] < -9.9"]], "note": "target's own fix"}],
        }
    }
    (tmp_path / "script.json").write_text(json.dumps(script))
    cfg = TransferConfig(
        name="stubtest", tasks=[{"task": str(STUB), "seed_skill": f"{seed}:Skill"}],
        source={"robot": "src", "env": "skillforge.sim:make_env"},
        target={"robot": "tgt", "env": "skillforge.sim.arm_twin:franka_ideal"},
        check_on=[{"robot": "other", "env": "skillforge.sim.arm_twin:franka_ideal"}],
        fake_script=str(tmp_path / "script.json"), source_rounds=2, target_rounds=2, rollouts=20,
        verify_seeds=(1000, 1019), heldout_seeds=(2000, 2019), target_rate=0.9, out=str(tmp_path / "out"),
    )
    run_dir = run(cfg, log=lambda s: None)
    doc = json.loads((run_dir / "report.json").read_text())
    (les,) = doc["lessons"]
    assert les["status"] == "promoted" and les["scope"] == "general" and les["agent_scope"] == "general"
    assert les["checks"][0]["robot"] == "other" and les["checks"][0]["verdict"] == "helps"
    t = doc["tasks"][0]["transfer"]
    assert t["copy"]["one_shot"]["rate"] == 1.0 and t["copy"]["repair"]["rounds"] == []
    assert t["scoped"]["applied"] == [les["id"]] and t["scoped"]["one_shot"]["rate"] == 1.0
    assert t["scoped"]["repair"]["rounds_to_target"] == 0
    assert t["none"]["applied"] == [] and t["none"]["one_shot"]["rate"] < 0.9
    assert t["none"]["repair"]["rounds_to_target"] == 1 and t["none"]["final"]["rate"] == 1.0
    md = (run_dir / "REPORT.md").read_text()
    assert "| scoped |" in md and "scripted stand-in" in md
    assert LessonStore(run_dir / "lessons").get(les["id"]).scope.kind == "general"
