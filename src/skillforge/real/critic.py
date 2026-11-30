"""T7: an online critic over a trial on the arm. The code skill acts; the critic steps in on failure.

The skill (fast, 20 Hz code) stays the actor. A `Supervisor` watches every step's events and the
skill's own status, and on a failure signal:

1. **holds the arm** (the last commanded grip kept, so a held can stays held) and starts the critic
   in a background thread: an LLM call takes seconds and the arm's watchdog wants a command every
   step, so the control loop keeps running on hold commands meanwhile;
2. **applies the critic's decision**, one of a FIXED menu (it never runs code it wrote):
   - `continue`: the skill carries on (its own recovery, if any);
   - `remeasure`: the camera measures the table again (TablePerception), then continue;
   - `restart`: the current skill re-plans from what is seen now (`reset`);
   - `recover`: hand the rest of the trial to the recovery skill (default `StackWithRecovery`,
     which stands knocked cans up and rebuilds from the observed state);
   - `stop`: stop the arm and leave it to the operator;
3. **logs** the intervention (signal, context, decision, reason, the critic's lesson suggestion) in
   `self.log`, which `run_trial` puts in the trial's record (`real.json`), so the learn step and the
   library see what the critic tried and whether the trial then succeeded.

Signals: `perception:slip` (the fingers collapsed on a held can), `perception:tipped` /
`perception:moved` (a can fell or was knocked: the lab camera saw it), and the skill's current
sub-step failing (`skill:failed`). A force stop (`safety:force`) has already stopped the arm: it is
logged, not handled. At most `max_interventions` per trial; then the rule `stop`.

Critics: `RuleCritic` (deterministic, free: the tests and the fallback when the LLM is slow or
fails) and `ClaudeCritic` (`claude -p` on the user's Claude Code login; sees the camera frame, the
recent events, the scene estimate, the menu and the library's recover/grasp entries; answers JSON).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skillforge.contracts import Action, Observation, StepInfo, TaskSpec

MENU = ("continue", "remeasure", "restart", "recover", "stop")
SIGNALS = ("perception:slip", "perception:tipped", "perception:moved", "skill:failed")
VISIBLE = ("perception:", "safety:", "skill:", "critic:")  # event kinds the real arm produces


@dataclass
class Situation:
    """What the critic is shown."""

    task_id: str
    step: int
    signal: str
    recent_events: list[str]
    objects: dict[str, list[float]]  # name -> estimated pos (+ 'lying' flag as 4th value)
    ee_pos: list[float]
    gripper_width: float
    interventions: list[dict]  # earlier ones this trial
    frame_png: str | None = None  # path to the camera frame at the signal, if any


@dataclass
class Decision:
    action: str
    reason: str = ""
    lesson: str = ""  # a suggested library entry, in words (goes to the learn step, never straight in)
    source: str = "rule"


def _kind(signal: str) -> str:
    return ":".join(signal.split(":")[:2])


class RuleCritic:
    """Deterministic and free. A knocked or fallen can -> recover; a slip -> remeasure (then the skill's
    own re-grasp); a failed sub-step -> restart once, then recover; the same signal three times -> stop."""

    def decide(self, s: Situation) -> Decision:
        kind = _kind(s.signal)  # 'perception:slip:cyl_1' -> 'perception:slip'
        same = sum(1 for i in s.interventions if _kind(i["signal"]) == kind)
        if same >= 2:
            return Decision("stop", f"{kind} a third time this trial: leave it to the operator")
        if kind in ("perception:tipped", "perception:moved"):
            return Decision("recover", "a can fell or was knocked: the recovery skill stands it up and rebuilds")
        if kind == "perception:slip":
            return Decision("remeasure", "the can slipped: measure where it ended up before re-grasping")
        if kind == "skill:failed":
            if same == 0:
                return Decision("restart", "the sub-step failed: re-plan from what the camera sees now")
            return Decision("recover", "failed again after a re-plan: hand over to the recovery skill")
        return Decision("continue", "no rule for this signal")


CLAUDE_PROMPT = """\
You are the online critic for a Franka arm building a pyramid of cans in a lab. The arm is HOLDING STILL
while you decide; answer fast. Task: {task}. Step {step}. Failure signal: {signal}.
Recent events: {events}
Scene estimate (camera; x, y, z in metres, lying=1 means on its side): {objects}
Hand at {ee}; gripper opening {width:.3f} m. Earlier interventions this trial: {earlier}
{frame}
Library entries that may apply:
{library}
Choose ONE action: continue (the skill carries on), remeasure (look again, then continue), restart (the
current skill re-plans from the current scene), recover (hand over to the recovery skill that stands
knocked cans up and rebuilds), stop (stop the arm, ask the operator). Prefer the least drastic action
that fixes it; choose stop if anything looks unsafe or unclear.
Reply with ONLY a JSON object: {{"action": "...", "reason": "<one sentence>", "lesson": "<a reusable rule
this situation suggests, or empty>"}}"""


class ClaudeCritic:
    """`claude -p` on the user's Claude Code login (no API key). Runs in the supervisor's thread."""

    def __init__(self, model: str = "claude-sonnet-5-5", timeout_s: float = 45.0, library_dir: str | Path = "library",
                 claude_bin: str = "claude", runner: Callable | None = None):
        self.model, self.timeout_s, self.claude_bin = model, timeout_s, claude_bin
        self.library_dir = Path(library_dir)
        self.runner = runner or self._run

    def _library(self) -> str:
        parts = []
        for topic in ("recover", "grasp", "place"):
            p = self.library_dir / f"{topic}.md"
            if p.exists():
                parts.append(p.read_text()[:2500])
        return "\n".join(parts) or "(none)"

    def _run(self, prompt: str, cwd: Path) -> str:
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        r = subprocess.run([self.claude_bin, "-p", prompt, "--output-format", "json", "--model", self.model,
                            "--allowedTools", "Read"], cwd=cwd, env=env, capture_output=True, text=True,
                           timeout=self.timeout_s, stdin=subprocess.DEVNULL)
        return json.loads(r.stdout.strip().splitlines()[-1]).get("result", "")

    def decide(self, s: Situation) -> Decision:
        with tempfile.TemporaryDirectory(prefix="critic_") as d:
            frame = ""
            if s.frame_png:
                dst = Path(d) / "frame.png"
                dst.write_bytes(Path(s.frame_png).read_bytes())
                frame = "The camera frame at the signal is ./frame.png (read it)."
            prompt = CLAUDE_PROMPT.format(task=s.task_id, step=s.step, signal=s.signal, events=s.recent_events[-12:],
                                          objects=json.dumps({k: [round(v, 3) for v in p] for k, p in s.objects.items()}),
                                          ee=[round(v, 3) for v in s.ee_pos], width=s.gripper_width,
                                          earlier=[(i["signal"], i["decision"]) for i in s.interventions] or "none",
                                          frame=frame, library=self._library())
            text = self.runner(prompt, Path(d))
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start:end + 1])
        action = data.get("action", "")
        if action not in MENU:
            raise ValueError(f"critic chose {action!r}, not one of {MENU}")
        return Decision(action, str(data.get("reason", ""))[:400], str(data.get("lesson", ""))[:600], source="claude")


def _quat_lying(q) -> bool:
    w, x, y, z = (float(v) for v in q)
    return abs(1 - 2 * (x * x + y * y)) < 0.5


class Supervisor:
    """Wraps an env and a skill for one session: `env = sup.wrap_env(env)`, `skill = sup.wrap_skill(skill)`."""

    def __init__(self, critic, *, recovery: Callable[[], object] | None = None, fallback=None,
                 decide_timeout_s: float = 60.0, max_interventions: int = 3, step_s: float | None = None,
                 frames_dir: str | Path | None = None, signals: tuple[str, ...] = SIGNALS, blocking: bool = False):
        self.critic, self.fallback = critic, fallback or RuleCritic()
        self.recovery = recovery or _default_recovery
        self.decide_timeout_s, self.max_interventions = decide_timeout_s, max_interventions
        self.step_s = step_s  # sim time per control step, to time the wait in steps (None: wall clock)
        self.frames_dir = Path(frames_dir) if frames_dir else None
        self.signals = signals
        self.blocking = blocking  # sim only: decide inline (sim steps far outrun an LLM; there is no watchdog)
        self.env = None
        self.log: list[dict] = []

    # -- wrappers ----------------------------------------------------------------------------

    def wrap_env(self, env):
        self.env = env
        return _Env(env, self)

    def wrap_skill(self, skill):
        return _Skill(skill, self)

    # -- state for one trial -----------------------------------------------------------------

    def reset(self, task: TaskSpec) -> None:
        self.task, self.step, self.log = task, 0, []
        self.events: deque = deque(maxlen=40)
        self.signal: str | None = None
        self.pending: dict | None = None  # {"thread", "result", "started", "situation"}
        self.last_obs: Observation | None = None

    def observe(self, obs: Observation, info: StepInfo) -> None:
        self.step += 1
        self.last_obs = obs
        # Only what the arm itself reports: the sim's true events (grasp, release, collision,
        # knockdown) do not exist on the real arm, and a critic shown them in the twin would look
        # better than it can be (it did: it cited a 'knockdown' event, 2026-11-29).
        self.events.extend(e for e in info.events if e.startswith(VISIBLE))
        if self.pending is None and self.signal is None:
            hit = next((e for e in info.events if any(e.startswith(s) for s in self.signals)), None)
            if hit is not None:
                self.signal = hit

    def _situation(self, signal: str, obs: Observation) -> Situation:
        objs = {n: [*map(float, s.pos), 1.0 if _quat_lying(s.quat) else 0.0] for n, s in obs.objects.items()}
        frame = None
        if self.frames_dir is not None and self.env is not None and hasattr(self.env, "frames") and self.env.frames is not None:
            try:
                cams = getattr(self.env, "cameras", None) or ("fixed",)
                f = self.env.frames.capture(cams[0])
                if f is not None:
                    import imageio.v3 as iio

                    self.frames_dir.mkdir(parents=True, exist_ok=True)
                    frame = str(self.frames_dir / f"{self.task.id}_step{self.step}.png")
                    iio.imwrite(frame, np.asarray(f.rgb[..., :3], dtype=np.uint8))
            except Exception:
                frame = None
        return Situation(self.task.id, self.step, signal, list(self.events), objs, [*map(float, obs.ee_pos)],
                         float(obs.gripper_width), list(self.log), frame)

    def start(self, signal: str, obs: Observation) -> None:
        s = self._situation(signal, obs)
        box: dict = {"situation": s, "result": None, "started": time.monotonic(), "step": self.step}
        if len(self.log) >= self.max_interventions:
            box["result"] = Decision("stop", f"{self.max_interventions} interventions this trial already", source="limit")
        else:
            def run():
                try:
                    box["result"] = self.critic.decide(s)
                except Exception as e:  # a failed critic must never leave the arm waiting
                    d = self.fallback.decide(s)
                    box["result"] = Decision(d.action, f"{d.reason} (critic failed: {type(e).__name__}: {str(e)[:150]})",
                                             source="fallback")
            if self.blocking:
                run()
            else:
                box["thread"] = threading.Thread(target=run, daemon=True)
                box["thread"].start()
        self.pending = box

    def ready(self) -> Decision | None:
        box = self.pending
        if box is None:
            return None
        if box["result"] is not None:
            return box["result"]
        waited = (self.step - box["step"]) * self.step_s if self.step_s else time.monotonic() - box["started"]
        if waited > self.decide_timeout_s:
            d = self.fallback.decide(box["situation"])
            return Decision(d.action, f"{d.reason} (critic too slow)", source="fallback")
        return None


def _default_recovery():
    from skillforge.skills import StackWithRecovery

    return StackWithRecovery()


class _Env:
    def __init__(self, env, sup: Supervisor):
        self._env, self._sup = env, sup

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, seed: int) -> Observation:
        return self._env.reset(seed)

    def step(self, action: Action):
        obs, info = self._env.step(action)
        self._sup.observe(obs, info)
        return obs, info


class _Skill:
    def __init__(self, skill, sup: Supervisor):
        self._skill, self._sup = skill, sup
        self.actor = skill
        self.name, self.version = skill.name, skill.version
        self._last: Action | None = None
        self._remeasure_until = None

    def reset(self, task: TaskSpec) -> None:
        self.task = task
        self.actor = self._skill
        self.actor.reset(task)
        self._sup.reset(task)
        self._last = None
        self._remeasure_until = None

    def _hold(self, obs: Observation) -> Action:
        grip = self._last.gripper if self._last is not None else 0.0
        quat = self._last.ee_quat if self._last is not None and self._last.ee_quat is not None else obs.ee_quat
        return Action(ee_pos=np.asarray(obs.ee_pos, float).copy(), ee_quat=quat, gripper=grip)

    def _apply(self, d: Decision, obs: Observation) -> None:
        sup = self._sup
        box = sup.pending
        sup.log.append({"step": box["step"], "signal": box["situation"].signal, "decision": d.action, "reason": d.reason,
                        "lesson": d.lesson, "source": d.source, "frame": box["situation"].frame_png,
                        "decided_after_steps": sup.step - box["step"]})
        sup.pending, sup.signal = None, None
        if d.action == "remeasure":
            for name in ("estimator", "table"):  # RealEnv's TablePerception; the camera twin's
                est = getattr(sup.env, name, None)
                if est is not None and hasattr(est, "due"):
                    est.due = True  # measure as soon as the view is clear
                    break
        elif d.action == "restart":
            self.actor.reset(self.task)
        elif d.action == "recover":
            self.actor = sup.recovery()
            self.actor.reset(self.task)
        elif d.action == "stop" and sup.env is not None and hasattr(sup.env, "stop"):
            sup.env.stop("critic:stop")

    def _failed(self) -> bool:
        sk = self.actor
        for s in ([sk.skills[sk.i]] if hasattr(sk, "skills") and hasattr(sk, "i") else []) + [sk]:
            r = getattr(s, "runner", None)
            if r is not None and getattr(r.status, "failed", False):
                return True
        return False

    def act(self, obs: Observation) -> Action:
        sup = self._sup
        if sup.pending is None and sup.signal is None and self._failed() and not any(
                i["signal"] == "skill:failed" and i["step"] >= sup.step - 1 for i in sup.log):
            sup.signal = "skill:failed"
        if sup.pending is None and sup.signal is not None:
            sup.start(sup.signal, obs)
        if sup.pending is not None:
            d = sup.ready()
            if d is None:
                return self._hold(obs)  # the arm waits, grip unchanged, while the critic decides
            self._apply(d, obs)
            if d.action == "stop":
                return self._hold(obs)
        self._last = self.actor.act(obs)
        return self._last
