"""ClaudeCodeImprover, offline: a scripted runner stands in for the `claude` CLI."""

import json
import subprocess
from pathlib import Path

import pytest
from eval_helpers import noisy

from skillforge.agents import BudgetExceeded, ImproverError
from skillforge.agents.claude_code import DEV_SEED_BASE, ClaudeCodeImprover, parse_cli_json
from skillforge.agents.loop import run_loop
from skillforge.cli import load_seed_skill
from skillforge.sim.stub_env import StubEnv


def _result(cost=0.25, session="sess-1", subtype="success", turns=7):
    doc = {"type": "result", "subtype": subtype, "is_error": subtype != "success", "session_id": session,
           "total_cost_usd": cost, "num_turns": turns, "duration_ms": 1234, "result": "done",
           "usage": {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 30}}  # fmt: skip
    return json.dumps(doc)


class Script:
    """Each call applies the next edit to skill.py in the workspace and returns a CLI result."""

    def __init__(self, *edits, run_dev_eval=False, cost=0.25):
        self.edits = list(edits)
        self.cmds: list[list[str]] = []
        self.run_dev_eval = run_dev_eval
        self.cost = cost
        self.dev_out = ""

    def __call__(self, cmd, cwd: Path, timeout_s):
        self.cmds.append(cmd)
        edit = self.edits.pop(0) if self.edits else None
        skill = cwd / "skill.py"
        if edit is not None:
            skill.write_text(edit(skill.read_text()))
            (cwd / "RATIONALE.md").write_text(f"edit {len(self.cmds)}")
        if self.run_dev_eval:
            p = subprocess.run(["./dev_eval", "4"], cwd=cwd, capture_output=True, text=True, timeout=300)
            self.dev_out = p.stdout + p.stderr
        return subprocess.CompletedProcess(cmd, 0, stdout=_result(cost=self.cost), stderr="")


def _tighter(code: str) -> str:
    return code.replace("tol = 0.008", "tol = 0.004")


def _broken(code: str) -> str:
    return code + "\nthis is not python\n"


def _imp(runner, tmp_path, **kw):
    return ClaudeCodeImprover(runner=runner, workdir=tmp_path / "ws", make_env="skillforge.sim:make_env", **kw)


def test_parse_cli_json_success_and_error():
    r = parse_cli_json("log line\n" + _result(cost=1.5, session="abc"))
    assert r.ok and r.session_id == "abc" and r.cost_usd == 1.5 and r.num_turns == 7
    bad = parse_cli_json(_result(subtype="error_max_budget_usd"))
    assert not bad.ok and bad.error == "error_max_budget_usd"
    assert not parse_cli_json("not json").ok


def test_parse_cli_json_error_reported_as_success_keeps_the_message():
    # What `claude -p` printed with an expired login: is_error true, subtype "success".
    doc = {"type": "result", "subtype": "success", "is_error": True, "terminal_reason": "api_error",
           "result": "Failed to authenticate: OAuth session expired and could not be refreshed",
           "session_id": "s", "total_cost_usd": 0, "num_turns": 1, "usage": {}}  # fmt: skip
    r = parse_cli_json(json.dumps(doc))
    assert not r.ok
    assert r.error == "api_error: Failed to authenticate: OAuth session expired and could not be refreshed"
    doc.pop("terminal_reason")
    doc.pop("result")
    assert parse_cli_json(json.dumps(doc)).error == "error"


def test_propose_returns_checked_candidate_and_records_cost(tmp_path, stub_task):
    seed = load_seed_skill("pick_place_v01")
    runner = Script(_tighter, run_dev_eval=True, cost=0.4)
    imp = _imp(runner, tmp_path, budget_usd=3.0)
    from skillforge.agents.sandbox import evaluate_source

    rep = evaluate_source(stub_task, seed, "skillforge.sim:make_env", range(4)).report
    cand = imp.propose(stub_task, seed, rep)
    assert cand.version == "0.1.1" and cand.parent_version == "0.1.0"
    assert "tol = 0.004" in cand.code and cand.rationale == "edit 1"
    assert imp.usage.usd == pytest.approx(0.4) and imp.usage.calls[0].cache_read_input_tokens == 30
    cmd = runner.cmds[0]
    assert cmd[:2] == ["claude", "-p"] and "--max-budget-usd" in cmd and "dontAsk" in cmd
    assert cmd[cmd.index("--max-budget-usd") + 1] == "3.00"  # capped by what is left of the run budget
    ws = Path(imp.calls[0]["workspace"])
    assert {"skill.py", "REPORT.md", "CONTEXT.md", "task.json", "dev_eval"} <= {p.name for p in ws.iterdir()}
    # dev_eval ran in the sandbox on DEV seeds, disjoint from the gate seeds 0..n-1
    assert "4/4" in runner.dev_out or "success" in runner.dev_out.lower(), runner.dev_out
    assert json.loads((ws / "dev_eval.json").read_text())["seed_base"] == DEV_SEED_BASE


def test_broken_edit_is_fixed_by_resuming_the_session(tmp_path, stub_task):
    seed = load_seed_skill("pick_place_v01")
    runner = Script(_broken, lambda c: _tighter(c.replace("\nthis is not python\n", "\n")))
    imp = _imp(runner, tmp_path)
    cand = imp.propose(stub_task, seed, _report(stub_task, seed))
    assert "tol = 0.004" in cand.code
    assert "--resume" in runner.cmds[1] and runner.cmds[1][runner.cmds[1].index("--resume") + 1] == "sess-1"
    assert "did not pass validation" in runner.cmds[1][2]


def test_no_change_raises_after_one_retry(tmp_path, stub_task):
    seed = load_seed_skill("pick_place_v01")
    runner = Script(None, None)
    imp = _imp(runner, tmp_path)
    with pytest.raises(ImproverError, match="did not change"):
        imp.propose(stub_task, seed, _report(stub_task, seed))
    assert len(runner.cmds) == 2


def test_budget_refuses_before_calling(tmp_path, stub_task):
    seed = load_seed_skill("pick_place_v01")
    runner = Script(_tighter)
    imp = _imp(runner, tmp_path, budget_usd=0.0)
    with pytest.raises(BudgetExceeded):
        imp.propose(stub_task, seed, _report(stub_task, seed))
    assert runner.cmds == []


def test_loop_with_claude_code_improver(tmp_path, stub_task):
    """End to end on a noisy stub task: sandboxed gate, library, budget accounting."""
    task = noisy(stub_task, 0.012)
    seed = load_seed_skill("pick_place_v01")
    imp = _imp(Script(_tighter, _broken), tmp_path, budget_usd=10.0, max_fix_attempts=0)
    from skillforge.agents import SkillLibrary

    res = run_loop(task, seed, imp, make_env="skillforge.sim:make_env", rounds=3, rollouts=12,
                   library=SkillLibrary(tmp_path / "lib"), history_path=tmp_path / "h.json", target=1.01)  # fmt: skip
    hist = res.rounds
    assert hist[1].source.version == "0.1.1" and hist[1].source.rationale == "edit 1"
    assert len(hist) == 3 and not hist[2].accepted and "claude-code produced no valid skill" in hist[2].reason
    assert (tmp_path / "h.json").exists() and imp.usage.usd == pytest.approx(0.5)


def _report(task, seed):
    from skillforge.eval.harness import evaluate
    from skillforge.skills.pick_place_v01 import PickPlaceV01

    return evaluate(StubEnv, PickPlaceV01(), task, range(3))[0]


def test_lessons_are_shown_and_the_lesson_report_is_read_back(stub_task, tmp_path):
    report = {"consulted": [{"lesson": "L001-x", "verdict": "useful", "evidence": "seed 3"}],
              "proposal": {"title": "tighter tolerance", "trigger": "drops short of the bin",
                           "strategy": "arrive within 4 mm", "params": {"tol": 0.004}, "scope": "robot:stub"}}
    seen: dict[str, str] = {}

    def edit(code: str) -> str:
        return _tighter(code)

    class WithReport(Script):
        def __call__(self, cmd, cwd: Path, timeout_s):
            seen["prompt"] = cmd[cmd.index("-p") + 1]
            seen["lessons"] = (cwd / "LESSONS.md").read_text() if (cwd / "LESSONS.md").exists() else ""
            (cwd / "LESSONS.json").write_text("```json\n" + json.dumps(report) + "\n```")
            return super().__call__(cmd, cwd, timeout_s)

    imp = _imp(WithReport(edit), tmp_path)
    imp.lessons_text = "# Lessons\n### L001-x: something\n"
    imp.directive = "Apply lesson L001-x and nothing else."
    seed = load_seed_skill("pick_place_v01")
    cand = imp.propose(stub_task, seed, _report(stub_task, seed))
    assert cand.code != seed.code
    assert "L001-x" in seen["lessons"] and "LESSONS.md holds lessons" in seen["prompt"]
    assert "Apply lesson L001-x and nothing else." in seen["prompt"] and "LESSONS.json" in seen["prompt"]
    assert imp.lesson_report.consulted[0].verdict == "useful"
    assert imp.lesson_report.proposal.params == {"tol": 0.004}


def _report(task, skill):
    from skillforge.agents.sandbox import evaluate_source

    return evaluate_source(task, skill, "skillforge.sim:make_env", range(4)).report


def test_failure_notes_are_shown_and_appended_with_the_verdict(stub_task, tmp_path):
    from skillforge.agents.claude_code import read_failure_notes

    notes = tmp_path / "notes" / "FAILURE_NOTES.md"
    notes.parent.mkdir()
    notes.write_text("## other_task 0.0.1 (from 0.0.0 at 0%)\nChange: x\nWhy it still fails / next: elbow hits post\nGate: REJECTED (no gain)\n\n")
    seen: dict[str, str] = {}

    class WithNotes(Script):
        def __call__(self, cmd, cwd: Path, timeout_s):
            seen["prompt"] = cmd[cmd.index("-p") + 1]
            f = cwd / "EARLIER_FAILURES.md"
            seen["earlier"] = f.read_text() if f.exists() else ""
            (cwd / "FAILURES.md").write_text("Still drops it short of the bin; tighten further.")
            return super().__call__(cmd, cwd, timeout_s)

    imp = _imp(WithNotes(_tighter), tmp_path)
    imp.failure_notes = notes
    seed = load_seed_skill("pick_place_v01")
    cand = imp.propose(stub_task, seed, _report(stub_task, seed))
    assert "elbow hits post" in seen["earlier"] and "EARLIER_FAILURES.md" in seen["prompt"] and "FAILURES.md" in seen["prompt"]
    assert len(read_failure_notes(notes)) == 1  # the new entry waits for the gate verdict
    imp.record_outcome(cand.version, False, "no significant gain")
    entries = read_failure_notes(notes)
    assert len(entries) == 2 and entries[1].startswith(f"## {stub_task.id} 0.1.1")
    assert "tighten further" in entries[1] and "Gate: REJECTED (no significant gain)" in entries[1]


def test_failure_notes_are_off_by_default(stub_task, tmp_path):
    seen: dict[str, str] = {}

    class Spy(Script):
        def __call__(self, cmd, cwd: Path, timeout_s):
            seen["prompt"] = cmd[cmd.index("-p") + 1]
            return super().__call__(cmd, cwd, timeout_s)

    imp = _imp(Spy(_tighter), tmp_path)
    seed = load_seed_skill("pick_place_v01")
    imp.propose(stub_task, seed, _report(stub_task, seed))
    assert "FAILURES.md" not in seen["prompt"]


def test_instructions_say_which_shell_commands_are_allowed():
    """A refused `sed -i` once made the agent stop testing for the rest of its session."""
    from skillforge.agents.claude_code import INSTRUCTIONS

    assert "./dev_eval" in INSTRUCTIONS and "Edit and Write" in INSTRUCTIONS
    assert "does not mean the shell is gone" in INSTRUCTIONS
