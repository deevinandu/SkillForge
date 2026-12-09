"""T7: a perception lesson library for the domino estimator, through the same loop as the skill library.

The skill library: an agent edits a skill -> it is gated on held-out seeds -> what it learned is filed
as a lesson -> a fresh agent must reproduce the gain from the lesson text alone (blind) before the
lesson is promoted. Here the code is the camera's domino estimator (`real/dominoes.py`) and the
score is perception error against the TRUE sim poses (`domino_score`), not task success.

    python -m skillforge.real.domino_perception_forge build-data          # render the frames once
    python -m skillforge.real.domino_perception_forge score [--estimator F] [--split dev]
    python -m skillforge.real.domino_perception_forge forge --rounds 4    # agent rounds + blind verify
    python -m skillforge.real.domino_perception_forge best                # the best version and its scores

Layout of `--root` (default runs/perception_lab, not in git):
- data/{dev,heldout,verify}/seed_<n>.npz: cached frames (dev seeds 0-29: what the agent tunes on;
  heldout 200-239: the gate; verify 1000-1029: the blind verifier's gate)
- library/<version>/estimator.py + report.json; library/INDEX.json (versions, best)
- lessons/<id>.json: one per lesson, every status kept; scope `perception:d415-lab-wall` (the camera,
  not a robot: the lesson is about this D415 on this wall mount, whatever arm is in front of it)
- work/<time>-<version>/: each agent's workspace; FAILURE_NOTES.md: why attempts failed
- history.jsonl: one line per round

The improver contract (`contracts.SkillImprover`) is for skills and contracts are frozen, so this is a
thin, separate loop that reuses the agent CLI driver (`agents/claude_code.py`) and the
paired-gate idea; see HANDOVER "Contract requests" for an estimator improver contract.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from . import domino_score as ds

SCOPE = "perception:d415-lab-wall"
SPLITS = {"dev": "0-29", "heldout": "200-239", "verify": "1000-1029"}
ESTIMATOR_SRC = Path(__file__).resolve().parent / "dominoes.py"
ALLOWED_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep", "Bash(./dev_eval)", "Bash(./dev_eval:*)")
DEFAULT_MODEL = "claude-sonnet-5-5"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ estimator files


def to_workspace(code: str) -> str:
    """dominoes.py -> a standalone file (its relative imports made absolute)."""
    return code.replace("from .background import", "from skillforge.real.background import").replace(
        "from .cans import", "from skillforge.real.cans import")


def to_package(code: str) -> str:
    """The reverse: an estimator file back into `real/dominoes.py`."""
    return code.replace("from skillforge.real.background import", "from .background import").replace(
        "from skillforge.real.cans import", "from .cans import")


def check_interface(path: Path) -> str:
    """'' if the file loads and keeps the interface the runner, the twin and the tests use, else why not."""
    try:
        cls = ds.load_estimator_class(path)
        mod = sys.modules[cls.__module__]
        for name in ("DominoTablePerception", "BoxDetection", "box_quat", "face_normal", "identical_boxes", "tilt_of"):
            if not hasattr(mod, name):
                return f"{name} is missing (other code imports it from real/dominoes.py)"
        est = cls()
        for m in ("reset", "start_at", "detect", "estimate"):
            if not callable(getattr(est, m, None)):
                return f"DominoEstimator.{m} is missing"
        if int(getattr(est, "min_points", 0)) < 100:
            return "min_points must stay >= 100 (real glare/tape blobs are 17-58 points)"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return ""


UNIT_TESTS = ds.REPO / "tests/test_real_dominoes.py"
# fails on the repo's own estimator too (old upright ToppleChain 0.4.1 on the camera twin; HANDOVER 2026-11-29)
KNOWN_FAILING = "tests/test_real_dominoes.py::test_topple_chain_lab_builds_and_topples_the_row_through_the_lab_camera"

_RUN_TESTS = """
import sys
import pytest
import skillforge.real.dominoes as m
path = sys.argv[1]
exec(compile(open(path).read(), path, "exec"), m.__dict__)  # the candidate, in place of real/dominoes.py
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", sys.argv[2], "--deselect", sys.argv[3]]))
"""


def unit_tests(path: Path, timeout_s: float = 900.0) -> tuple[bool, str]:
    """tests/test_real_dominoes.py with the estimator file in place of real/dominoes.py (in a subprocess)."""
    import os

    env = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    try:
        p = subprocess.run([sys.executable, "-c", _RUN_TESTS, str(Path(path).resolve()), str(UNIT_TESTS), KNOWN_FAILING],
                           cwd=ds.REPO, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, "unit tests timed out"
    lines = (p.stdout + p.stderr).strip().splitlines()
    fails = [ln for ln in lines if ln.startswith(("FAILED", "ERROR"))]
    return p.returncode == 0, "\n".join(fails + lines[-1:]) if fails else "\n".join(lines[-2:])


# ------------------------------------------------------------------ library and lessons


class PerceptionLesson(BaseModel):
    id: str
    title: str
    topic: str = "perception"
    failure_signature: list[str] = Field(default_factory=list)  # e.g. missed, phantom, axis, class, pos
    trigger: str
    precondition: str = ""
    strategy: str
    code: str = ""
    params: dict[str, float] = Field(default_factory=dict)
    scope: str = SCOPE
    scope_reason: str = ""
    source: dict = Field(default_factory=dict)  # parent, version, dev/heldout scores, paired gate, real check
    status: str = "proposed"  # proposed | verified | refuted | promoted | retired
    verification: dict | None = None
    grades: list[dict] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)

    def log(self, what: str) -> None:
        self.history.append(f"{_now()} {what}")


@dataclass
class Library:
    root: Path

    @property
    def lib(self) -> Path:
        return self.root / "library"

    @property
    def lessons_dir(self) -> Path:
        return self.root / "lessons"

    def index(self) -> dict:
        f = self.lib / "INDEX.json"
        return json.loads(f.read_text()) if f.exists() else {"versions": [], "best": None}

    def _write_index(self, idx: dict) -> None:
        self.lib.mkdir(parents=True, exist_ok=True)
        (self.lib / "INDEX.json").write_text(json.dumps(idx, indent=1))

    def path(self, version: str) -> Path:
        return self.lib / version / "estimator.py"

    def report(self, version: str) -> dict:
        return json.loads((self.lib / version / "report.json").read_text())

    def add(self, version: str, code: str, report: dict, *, best: bool) -> None:
        d = self.lib / version
        d.mkdir(parents=True, exist_ok=True)
        (d / "estimator.py").write_text(code)
        (d / "report.json").write_text(json.dumps(report, indent=1))
        idx = self.index()
        idx["versions"].append({"version": version, "parent": report.get("parent"), "accepted": best,
                                "heldout": report.get("heldout", {}).get("score"), "at": _now()})
        if best:
            idx["best"] = version
        self._write_index(idx)

    def best(self) -> str | None:
        return self.index().get("best")

    # lessons
    def save_lesson(self, les: PerceptionLesson) -> None:
        self.lessons_dir.mkdir(parents=True, exist_ok=True)
        (self.lessons_dir / f"{les.id}.json").write_text(les.model_dump_json(indent=2))

    def lessons(self) -> list[PerceptionLesson]:
        if not self.lessons_dir.is_dir():
            return []
        return [PerceptionLesson.model_validate_json(p.read_text()) for p in sorted(self.lessons_dir.glob("*.json"))]

    def new_lesson_id(self, title: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "lesson"
        return f"P{len(self.lessons()) + 1:03d}-{slug}"


def render_lessons(lessons: list[PerceptionLesson]) -> str:
    if not lessons:
        return ""
    out = ["# Perception lessons (verified: a fresh agent reproduced each gain from the text alone)", ""]
    for les in lessons:
        out.append(f"## {les.id}: {les.title}  [{les.scope}]")
        if les.failure_signature:
            out.append(f"- Fixes: {', '.join(les.failure_signature)}")
        out.append(f"- When: {les.trigger}")
        if les.precondition:
            out.append(f"- First check: {les.precondition}")
        out.append(f"- Do: {les.strategy}")
        if les.params:
            out.append("- Numbers: " + ", ".join(f"{k} = {v:g}" for k, v in sorted(les.params.items())))
        g = les.source.get("gate", {})
        out.append(f"- Evidence: {les.source.get('parent')} -> {les.source.get('version')}, held-out score "
                   f"{les.source.get('heldout_before')} -> {les.source.get('heldout_after')} "
                   f"(paired +{g.get('cand_only')}/-{g.get('parent_only')} dominoes, p={g.get('p_value')})")
        if les.code.strip():
            out += ["", "```python", les.code.strip("\n"), "```"]
        out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ the agent's workspace

DEV_EVAL = '''#!{python}
"""Score ./estimator.py on the DEV frames. Usage:
  ./dev_eval                 summary + the worst dominoes (all dev seeds)
  ./dev_eval seeds 0-9       only these dev seeds
  ./dev_eval inspect S STEP  one frame: every domino's truth vs estimate, and every detection
  ./dev_eval real            the real D415 frame of 4 lying-flat dominoes vs the arm probe
  ./dev_eval tests           the estimator's unit tests (tests/test_real_dominoes.py) on estimator.py
"""
import sys
from skillforge.real.domino_perception_forge import dev_eval_main

if __name__ == "__main__":
    sys.exit(dev_eval_main(sys.argv[1:], {root!r}))
'''

INSTRUCTIONS = """\
You are improving the camera's domino estimator for SkillForge's lab arm. Work only inside this directory.

The lab: a RealSense D415 on a wall mount (1280x720) looks at a table where four dominoes
(50.87 x 25.6 x 16.2 mm) lie flat (on the big face) or on their narrow side, or stand, lean, or sit in
the robot's hand. A skill reads the estimator's poses to grasp them; a pose 5 mm or 10 deg off makes it
miss. The frames come from the calibrated camera twin (MuJoCo render + modelled depth noise); the true
poses come from the simulator.

Files:
- estimator.py: the current estimator, version {version} (a copy of real/dominoes.py). Edit THIS file.
- REPORT.md: its score on the DEV frames and the worst dominoes.
- ./dev_eval: scores estimator.py on the dev frames (see `./dev_eval` usage at the top of the script:
  `seeds A-B`, `inspect SEED STEP`, `real`, `tests`). Takes ~10-60 s. Use it after every change.
{lessons}{notes}
Score (higher is better) = fraction of visible dominoes that are "good" (found under the right name,
x/y within 5 mm, table axis within 10 deg, and within 0.07 rad = 4 deg for a STANDING domino (the
perception re-books a standing domino read further off than that as turned), right class: standing /
leaning / flat / side) minus 0.02 x phantom detections per frame. The start poses and records the
caller gives are a few mm and degrees off on purpose, as on the real arm: measure, do not echo them.
You are gated on DIFFERENT seeds (held-out), domino by domino, on the real frame (it must still find
all 4 real dominoes with no more phantoms), and on the estimator's unit tests (`./dev_eval tests`
must pass), so fix causes, not seeds.

Rules:
- Keep the interface: DominoEstimator (fields may change; reset, start_at, detect, estimate keep their
  signatures and meaning), BoxDetection, DominoTablePerception, box_quat, face_normal, identical_boxes,
  tilt_of must stay importable. `min_points` stays >= 100 (real glare and tape blobs are 17-58 points).
- Deterministic, numpy + the standard library + skillforge only; no files, network or subprocesses;
  no use of segmentation masks (the real camera has none) or of anything but the depth frame, the task
  and the refs/start poses the caller gives. Keep detect() under ~1 s per frame.
- Do not special-case seeds or positions of this dataset.

When done, write:
- RATIONALE.md: at most five sentences: what you changed, which failure it targets, dev score before/after.
- FAILURES.md: at most six sentences on why the remaining failures happen and what to try next.
- LESSONS.json (read by a program; keep to this shape):
{{
  "consulted": [{{"lesson": "<id>", "verdict": "useful|misleading|wrong|not-applicable", "evidence": "<frames, numbers>"}}],
  "proposal": {{
    "title": "<short name>", "failure_signature": ["missed|phantom|pos|axis|class|crash"],
    "trigger": "<the symptom in the frames that calls for it>",
    "precondition": "<a check to run first, or empty>",
    "strategy": "<what to do, so someone who never saw your code could do it>",
    "code": "<the 5-20 lines from estimator.py that do it>",
    "params": {{"<name>": <number it sets>}},
    "scope_reason": "<why it holds for this camera and mount (scope {scope})>"
  }}
}}
Grade every lesson you were shown. Set "proposal" to null if your change teaches nothing reusable.
Then stop.
"""

VERIFY_DIRECTIVE = """
BLIND VERIFICATION: LESSON.md holds ONE lesson written by another agent. Apply exactly that lesson
to estimator.py, nothing else, using only its text; check with ./dev_eval that it helps. Write
RATIONALE.md as above (FAILURES.md and LESSONS.json are not needed).
"""


def dev_eval_main(argv: list[str], root: str) -> int:
    ws = Path.cwd()
    est = ws / "estimator.py"
    why = check_interface(est)
    if why:
        print(f"estimator.py does not load or breaks the interface: {why}")
        return 1
    data = Path(root) / "data"
    if argv[:1] == ["real"]:
        print(json.dumps(ds.real_check(est), indent=1))
        return 0
    if argv[:1] == ["tests"]:
        ok, out = unit_tests(est)
        print(out)
        return 0 if ok else 1
    if argv[:1] == ["inspect"] and len(argv) >= 3:
        return _inspect(est, data, int(argv[1]), int(argv[2]))
    seeds = ds.parse_seeds(argv[1]) if argv[:1] == ["seeds"] and len(argv) > 1 else None
    t0 = time.monotonic()
    frames = ds.score_split(est, data, "dev", seeds=seeds)
    print(ds.report_text(ds.summarize(frames), frames, 20))
    print(f"({time.monotonic() - t0:.0f} s)")
    return 0


def _inspect(est: Path, data: Path, seed: int, step: int) -> int:
    import numpy as np

    f = data / "dev" / f"seed_{seed}.npz"
    if not f.exists():
        print(f"no dev seed {seed}")
        return 1
    ss = [s for s in ds.load_samples(f) if s.step == step]
    if not ss:
        print(f"seed {seed} has frames at steps {[s.step for s in ds.load_samples(f)]}")
        return 1
    s = ss[0]
    cls = ds.load_estimator_class(est)
    task = ds.load_task()
    e = ds.prepare(cls, task, s)  # the start poses and records as the scorer gives them (a few mm off)
    out = e.estimate([s.frame()])
    print(f"seed {seed} step {step} ({s.kind}); hand at {np.round(s.ee, 3).tolist()}; scored: {s.scored()}")
    print(f"table plane (c0, cx, cy): {getattr(e, 'last_table', None)}")
    for n, (p, q) in s.truth.items():
        o = out.get(n)
        line = (f"{n}: TRUE xyz {np.round(p, 4).tolist()} class {ds.pose_class(q)} axis "
                f"{np.round(ds.table_axis(q), 3).tolist() if ds.table_axis(q) is not None else None} "
                f"visible_px {s.visible.get(n)} | ")
        if o is not None and o.found:
            line += (f"EST xyz {np.round(o.pos, 4).tolist()} class {ds.pose_class(o.quat)} axis "
                     f"{np.round(ds.table_axis(o.quat), 3).tolist() if ds.table_axis(o.quat) is not None else None}"
                     f" err {np.linalg.norm(o.pos[:2] - p[:2]) * 1000:.1f} mm {np.degrees(ds.axis_error(q, o.quat)):.1f} deg")
        else:
            line += "EST not found"
        print(line)
    for d in e.last_detections:
        print(f"detection name={d.name} xy {np.round(d.xy, 4).tolist()} z {d.z:.4f} tilt {d.tilt:.2f} "
              f"n_points {d.n_points} class {ds.pose_class(d.quat)}")
    return 0


@dataclass
class Agent:
    model: str = DEFAULT_MODEL
    max_turns: int = 80
    timeout_s: float = 3600.0
    per_call_usd: float = 8.0
    claude_bin: str = "claude"

    def run(self, ws: Path, prompt: str) -> dict:
        from skillforge.agents.claude_code import _default_runner, parse_cli_json

        cmd = [self.claude_bin, "-p", prompt, "--output-format", "json", "--model", self.model,
               "--max-turns", str(self.max_turns), "--max-budget-usd", f"{self.per_call_usd:.2f}",
               "--permission-mode", "dontAsk", "--allowedTools", *ALLOWED_TOOLS, "--strict-mcp-config"]
        t0 = time.monotonic()
        try:
            proc = _default_runner(cmd, ws, self.timeout_s)
            res = parse_cli_json(proc.stdout or "")
            return {"ok": res.ok, "usd": res.cost_usd, "turns": res.num_turns, "error": res.error,
                    "duration_s": round(time.monotonic() - t0)}
        except subprocess.TimeoutExpired:
            return {"ok": False, "usd": 0.0, "turns": 0, "error": "timeout", "duration_s": round(time.monotonic() - t0)}


def _workspace(root: Path, version: str, tag: str) -> Path:
    ws = root / "work" / f"{time.strftime('%Y%m%dT%H%M%S')}-{tag}-{version}"
    ws.mkdir(parents=True, exist_ok=False)
    return ws


def _write_ws(ws: Path, root: Path, code: str, version: str, dev_report: str, lessons_md: str, notes: str,
              directive: str = "") -> str:
    (ws / "estimator.py").write_text(code)
    (ws / "REPORT.md").write_text(f"# Dev score of estimator {version}\n\n{dev_report}\n")
    script = ws / "dev_eval"
    script.write_text(DEV_EVAL.format(python=sys.executable, root=str(root.resolve())))
    script.chmod(0o755)
    les = ""
    if lessons_md:
        (ws / "LESSONS.md").write_text(lessons_md)
        les = "- LESSONS.md: verified lessons about this camera; read it before changing anything.\n"
    nt = ""
    if notes:
        (ws / "EARLIER_FAILURES.md").write_text(notes)
        nt = "- EARLIER_FAILURES.md: what earlier attempts changed and why they failed; do not repeat them.\n"
    return INSTRUCTIONS.format(version=version, lessons=les, notes=nt, scope=SCOPE) + directive


def _bump(v: str) -> str:
    a, b, c = (int(x) for x in v.split("."))
    return f"{a}.{b}.{c + 1}"


def _scores(root: Path, est: Path | None, split: str) -> tuple[dict, list]:
    frames = ds.score_split(est, root / "data", split)
    return ds.summarize(frames), frames


def _accept(gate: dict, real_parent: dict, real_cand: dict, cand_sum: dict, alpha: float) -> tuple[bool, str]:
    if cand_sum.get("crashes"):
        return False, f"{cand_sum['crashes']} frames crashed"
    if not (gate["cand_only"] > gate["parent_only"] and gate["p_value"] < alpha):
        return False, f"held-out paired +{gate['cand_only']}/-{gate['parent_only']} p={gate['p_value']} (needs p<{alpha})"
    if gate["phantoms_cand"] > gate["phantoms_parent"] * 1.1 + 2:
        return False, f"phantoms {gate['phantoms_parent']} -> {gate['phantoms_cand']}"
    if real_cand.get("found", 0) < real_parent.get("found", 0) or real_cand.get("phantoms", 99) > real_parent.get("phantoms", 0):
        return False, f"real frame worse: {real_parent.get('found')}->{real_cand.get('found')} found, " \
                      f"{real_parent.get('phantoms')}->{real_cand.get('phantoms')} phantoms"
    return True, f"held-out paired +{gate['cand_only']}/-{gate['parent_only']} p={gate['p_value']}"


def _cache(root: Path, version: str, split: str, lib: Library):
    """Score of a library version on a split, cached in the version's folder."""
    import pickle

    f = lib.lib / version / f"frames_{split}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = _scores(root, lib.path(version), split)
    f.write_bytes(pickle.dumps(out))
    return out


def seed_library(root: Path, seed: Path | None = None) -> Library:
    """Version 0.0.0 of a new library: real/dominoes.py, or `seed` (an estimator file, e.g. an earlier
    library's best)."""
    lib = Library(root)
    if lib.best():
        return lib
    code = Path(seed).read_text() if seed else to_workspace(ESTIMATOR_SRC.read_text())
    tmp = root / "library" / "0.0.0"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "estimator.py").write_text(code)
    dev, _ = _cache(root, "0.0.0", "dev", lib)
    held, _ = _cache(root, "0.0.0", "heldout", lib)
    tok, tout = unit_tests(tmp / "estimator.py")
    src = str(seed) if seed else "real/dominoes.py"
    rep = {"version": "0.0.0", "parent": None, "source": src, "dev": dev, "heldout": held,
           "real": ds.real_check(lib.path("0.0.0")), "unit_tests": tout}
    lib.add("0.0.0", code, rep, best=True)
    print(f"seed 0.0.0 ({src}): dev {dev['score']}, held-out {held['score']}, unit tests "
          f"{'pass' if tok else 'FAIL: ' + tout}", flush=True)
    return lib


def forge(root: Path, rounds: int, agent: Agent, *, alpha: float = 0.05, verify_alpha: float = 0.1,
          seed: Path | None = None) -> None:
    root = Path(root)
    lib = seed_library(root, seed)
    notes_f = root / "FAILURE_NOTES.md"
    hist = root / "history.jsonl"
    for rnd in range(1, rounds + 1):
        parent = lib.best()
        pcode = lib.path(parent).read_text()
        pdev, pdev_frames = _cache(root, parent, "dev", lib)
        phold, phold_frames = _cache(root, parent, "heldout", lib)
        preal = lib.report(parent).get("real") or ds.real_check(lib.path(parent))
        version = _bump(max((v["version"] for v in lib.index()["versions"]), key=lambda s: tuple(map(int, s.split(".")))))
        promoted = [x for x in lib.lessons() if x.status == "promoted"]
        notes = notes_f.read_text() if notes_f.exists() else ""
        ws = _workspace(root, parent, "round")
        prompt = _write_ws(ws, root, pcode, parent, ds.report_text(pdev, pdev_frames, 25), render_lessons(promoted), notes)
        print(f"round {rnd}: agent on {parent} (dev {pdev['score']}, held-out {phold['score']}) in {ws}", flush=True)
        call = agent.run(ws, prompt)
        rec = {"round": rnd, "parent": parent, "version": version, "workspace": str(ws), "call": call, "at": _now()}
        cand = ws / "estimator.py"
        why = check_interface(cand) if cand.read_text() != pcode else "the agent did not change estimator.py"
        rationale = (ws / "RATIONALE.md").read_text().strip()[:2000] if (ws / "RATIONALE.md").exists() else ""
        failures = (ws / "FAILURES.md").read_text().strip()[:1500] if (ws / "FAILURES.md").exists() else ""
        if why:
            rec.update(accepted=False, reason=why)
        else:
            cdev, _ = _scores(root, cand, "dev")
            chold, chold_frames = _scores(root, cand, "heldout")
            creal = ds.real_check(cand)
            gate = ds.paired(phold_frames, chold_frames)
            ok, reason = _accept(gate, preal, creal, chold, alpha)
            if ok:  # the estimator's own unit tests (the interface other code relies on, standing-yaw precision)
                tok, tout = unit_tests(cand)
                rec["unit_tests"] = tout
                if not tok:
                    ok, reason = False, f"{reason}, but the unit tests fail: {tout[-600:]}"
            rec.update(accepted=ok, reason=reason, dev=cdev["score"], heldout=chold["score"], gate=gate, real=creal)
            rep = {"version": version, "parent": parent, "dev": cdev, "heldout": chold, "real": creal, "gate": gate,
                   "rationale": rationale, "workspace": str(ws), "accepted": ok, "reason": reason}
            lib.add(version, cand.read_text(), rep, best=ok)
            if ok:
                _file_lesson(lib, ws, parent, version, phold, chold, gate, creal, root, agent, verify_alpha)
        with notes_f.open("a") as f:
            f.write(f"## {version} from {parent} ({'ACCEPTED' if rec.get('accepted') else 'REJECTED'}: {rec['reason']})\n"
                    f"Change: {rationale[:800]}\nWhy it still fails / next: {failures}\n\n")
        with hist.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"round {rnd}: {version} {'ACCEPTED' if rec.get('accepted') else 'REJECTED'}: {rec['reason']} "
              f"(dev {rec.get('dev')}, held-out {rec.get('heldout')}, ${call.get('usd', 0):.2f}, {call.get('duration_s')} s)",
              flush=True)


def _file_lesson(lib: Library, ws: Path, parent: str, version: str, phold: dict, chold: dict, gate: dict, creal: dict,
                 root: Path, agent: Agent, verify_alpha: float) -> None:
    f = ws / "LESSONS.json"
    try:
        doc = json.loads(re.search(r"\{.*\}", f.read_text(), re.S).group(0))
    except Exception:
        print("  no readable LESSONS.json: no lesson filed", flush=True)
        return
    for g in doc.get("consulted") or []:  # grades for the lessons this agent was shown
        for les in lib.lessons():
            if les.id == g.get("lesson"):
                les.grades.append({"by": version, **g})
                lib.save_lesson(les)
    prop = doc.get("proposal")
    if not prop:
        print("  the agent proposed no lesson", flush=True)
        return
    les = PerceptionLesson(
        id=lib.new_lesson_id(prop.get("title", "lesson")), title=prop.get("title", "lesson"),
        failure_signature=list(prop.get("failure_signature") or []), trigger=prop.get("trigger", ""),
        precondition=prop.get("precondition", ""), strategy=prop.get("strategy", ""), code=prop.get("code", ""),
        params={k: float(v) for k, v in (prop.get("params") or {}).items() if isinstance(v, (int, float))},
        scope_reason=prop.get("scope_reason", ""),
        source={"parent": parent, "version": version, "heldout_before": phold["score"], "heldout_after": chold["score"],
                "gate": gate, "real": {k: creal.get(k) for k in ("found", "flat", "xy_mm_mean", "phantoms")}})
    les.log(f"proposed from {parent} -> {version}")
    lib.save_lesson(les)
    print(f"  lesson {les.id} proposed; blind verification...", flush=True)
    verify_lesson(lib, les.id, root, agent, verify_alpha)


def verify_lesson(lib: Library, lesson_id: str, root: Path, agent: Agent, alpha: float = 0.1) -> PerceptionLesson:
    """A fresh agent applies the lesson to its PARENT estimator from the text alone; the result is gated
    on the verify seeds (never seen by either agent). Reproduced -> verified -> promoted (scope fixed)."""
    les = next(x for x in lib.lessons() if x.id == lesson_id)
    parent = les.source["parent"]
    pcode = lib.path(parent).read_text()
    pdev, pdev_frames = _cache(root, parent, "dev", lib)
    _pver, pver_frames = _cache(root, parent, "verify", lib)
    ws = _workspace(root, parent, f"verify-{les.id[:4]}")
    (ws / "LESSON.md").write_text(render_lessons([les]).replace("verified: a fresh agent reproduced each gain from the "
                                                                "text alone", "PROPOSED, not yet verified"))
    prompt = _write_ws(ws, root, pcode, parent, ds.report_text(pdev, pdev_frames, 25), "", "", VERIFY_DIRECTIVE)
    call = agent.run(ws, prompt)
    cand = ws / "estimator.py"
    why = check_interface(cand) if cand.read_text() != pcode else "the verifier did not change estimator.py"
    rec: dict = {"workspace": str(ws), "call": call, "at": _now()}
    if why:
        rec.update(reproduced=False, reason=why)
    else:
        cver, cver_frames = _scores(root, cand, "verify")
        gate = ds.paired(pver_frames, cver_frames)
        ok = gate["cand_only"] > gate["parent_only"] and gate["p_value"] < alpha and not cver.get("crashes")
        rec.update(reproduced=ok, gate=gate, verify_score=cver["score"], parent_verify_score=_pver["score"],
                   reason=f"verify seeds paired +{gate['cand_only']}/-{gate['parent_only']} p={gate['p_value']}")
    les.verification = rec
    les.status = "verified" if rec["reproduced"] else "refuted"
    les.log(f"{les.status}: {rec['reason']}")
    if les.status == "verified":
        les.status = "promoted"
        les.log(f"promoted, scope {les.scope}")
    lib.save_lesson(les)
    print(f"  lesson {les.id}: {les.status} ({rec['reason']})", flush=True)
    return les


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m skillforge.real.domino_perception_forge")
    ap.add_argument("--root", default="runs/perception_lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data", help="render the dev / held-out / verify frames once")
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--dev", default=SPLITS["dev"])
    b.add_argument("--heldout", default=SPLITS["heldout"])
    b.add_argument("--verify", default=SPLITS["verify"])
    s = sub.add_parser("score", help="score an estimator file (default: real/dominoes.py)")
    s.add_argument("--estimator", default=None)
    s.add_argument("--split", default="heldout")
    f = sub.add_parser("forge", help="agent rounds, held-out gate, lessons verified blind")
    f.add_argument("--rounds", type=int, default=4)
    f.add_argument("--model", default=DEFAULT_MODEL)
    f.add_argument("--alpha", type=float, default=0.05)
    f.add_argument("--seed-estimator", default=None, help="start a new library from this estimator file")
    sub.add_parser("best", help="the best version, its scores, and the lessons")
    i = sub.add_parser("install", help="copy a library version into real/dominoes.py (then run the tests)")
    i.add_argument("--version", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == "build-data":
        for split in ("dev", "heldout", "verify"):
            ds.build_split(root / "data", split, ds.parse_seeds(getattr(a, split)), workers=a.workers)
        return 0
    if a.cmd == "score":
        frames = ds.score_split(a.estimator, root / "data", a.split)
        print(ds.report_text(ds.summarize(frames), frames, 20))
        print(json.dumps(ds.real_check(a.estimator), indent=1))
        return 0
    if a.cmd == "forge":
        forge(root, a.rounds, Agent(model=a.model), alpha=a.alpha,
              seed=Path(a.seed_estimator) if a.seed_estimator else None)
        return 0
    lib = Library(root)
    if a.cmd == "best":
        v = lib.best()
        print(json.dumps({"best": v, "index": lib.index()["versions"]}, indent=1))
        if v:
            r = lib.report(v)
            print(json.dumps({k: r.get(k) for k in ("dev", "heldout", "real", "gate")}, indent=1))
        for les in lib.lessons():
            print(f"{les.id} [{les.status}] {les.title}")
        return 0
    if a.cmd == "install":
        v = a.version or lib.best()
        shutil.copy(ESTIMATOR_SRC, ESTIMATOR_SRC.with_suffix(".py.bak"))
        ESTIMATOR_SRC.write_text(to_package(lib.path(v).read_text()))
        print(f"real/dominoes.py <- {v} (backup real/dominoes.py.bak); now run .venv/bin/pytest -q tests/test_real_dominoes.py")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
