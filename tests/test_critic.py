"""T7: the online critic (real/critic.py): the code skill acts, the critic steps in on a failure signal."""

import json

import numpy as np
import pytest

from skillforge.contracts import Action, Observation, StepInfo, TaskSpec
from skillforge.real.critic import ClaudeCritic, Decision, RuleCritic, Situation, Supervisor

TASK = "tasks/stub_pick_cube_to_bin.json"


def _task():
    return TaskSpec.model_validate_json(open(TASK).read())


def _obs(width=0.05):
    from skillforge.contracts import ObjectState

    return Observation(t=0.0, qpos=np.zeros(7), qvel=np.zeros(7), ee_pos=np.array([0.5, 0.0, 0.3]),
                       ee_quat=np.array([0.0, 1.0, 0.0, 0.0]), gripper_width=width,
                       objects={"cube": ObjectState(np.array([0.5, 0.0, 0.02]), np.array([1.0, 0, 0, 0]))})


class Actor:
    name, version = "actor", "0"

    def __init__(self):
        self.resets = 0

    def reset(self, task):
        self.resets += 1

    def act(self, obs):
        return Action(ee_pos=obs.ee_pos + [0.0, 0.0, 0.001], ee_quat=obs.ee_quat, gripper=1.0)


class FakeEnv:
    def __init__(self, script):
        self.script, self.i, self.stopped_why = script, 0, None

    def reset(self, seed):
        return _obs()

    def step(self, action):
        ev = self.script.get(self.i, [])
        self.i += 1
        return _obs(), StepInfo(success=False, terminated=False, events=ev)

    def stop(self, why):
        self.stopped_why = why


def _run(sup, env, actor, n):
    env, skill = sup.wrap_env(env), sup.wrap_skill(actor)
    skill.reset(_task())
    obs, acts = env.reset(0), []
    for _ in range(n):
        a = skill.act(obs)
        acts.append(a)
        obs, _ = env.step(a)
    return skill, acts


def test_rule_critic_menu():
    r = RuleCritic()
    s = lambda sig, earlier=(): Situation("t", 1, sig, [], {}, [0, 0, 0], 0.0, list(earlier))
    assert r.decide(s("perception:tipped")).action == "recover"
    assert r.decide(s("perception:slip")).action == "remeasure"
    assert r.decide(s("skill:failed")).action == "restart"
    assert r.decide(s("skill:failed", [{"signal": "skill:failed"}])).action == "recover"
    assert r.decide(s("perception:slip:cyl_1", [{"signal": "perception:slip:cyl_4"}] * 2)).action == "stop"
    assert r.decide(s("perception:tipped:cyl_2")).action == "recover"  # the can's name does not matter


class Slow:
    """A critic that answers only when released: the arm must hold meanwhile, grip unchanged."""

    def __init__(self, decision):
        import threading

        self.go, self.decision = threading.Event(), decision

    def decide(self, s):
        self.go.wait(5)
        return self.decision


def test_the_arm_holds_while_the_critic_thinks_then_the_decision_applies():
    slow = Slow(Decision("recover", "knocked", source="claude"))
    rec = Actor()
    sup = Supervisor(slow, recovery=lambda: rec, step_s=0.05)
    env = FakeEnv({3: ["perception:tipped:cyl_2"]})
    skill, acts = _run(sup, env, Actor(), 8)
    held = acts[4:8]  # the signal arrived on step 4: from then on, holds
    assert all(np.allclose(a.ee_pos, [0.5, 0.0, 0.3]) and a.gripper == 1.0 for a in held)  # grip kept closed
    slow.go.set()
    import time

    time.sleep(0.1)
    obs = _obs()
    skill.act(obs)  # the decision has arrived: applied, and the recovery skill now acts
    assert skill.actor is rec and rec.resets == 1
    (i,) = sup.log
    assert i["signal"] == "perception:tipped:cyl_2" and i["decision"] == "recover" and i["source"] == "claude"


def test_a_failing_critic_falls_back_to_the_rule_and_the_limit_stops_the_arm():
    import time

    class Broken:
        def decide(self, s):
            raise RuntimeError("no login")

    env = FakeEnv({1: ["perception:slip:cyl_1"], 6: ["perception:moved:cyl_3"]})
    sup = Supervisor(Broken(), step_s=0.05, max_interventions=1)
    w_env, w_skill = sup.wrap_env(env), sup.wrap_skill(Actor())
    w_skill.reset(_task())
    obs = w_env.reset(0)
    for _ in range(12):
        obs, _ = w_env.step(w_skill.act(obs))
        time.sleep(0.01)
    assert (sup.log[0]["source"], sup.log[0]["decision"]) == ("fallback", "remeasure")  # 'perception:slip:<can>'
    assert (sup.log[1]["source"], sup.log[1]["decision"]) == ("limit", "stop") and env.stopped_why == "critic:stop"


def test_claude_critic_parses_a_menu_choice_and_refuses_anything_else(tmp_path):
    s = Situation("lab", 10, "perception:tipped:cyl_2", ["grasp"], {"cyl_2": [0.5, 0.1, 0.025, 1.0]}, [0.5, 0, 0.3], 0.08, [])
    ok = ClaudeCritic(runner=lambda prompt, cwd: 'Sure: {"action": "recover", "reason": "it fell", "lesson": "x"}',
                      library_dir=tmp_path)
    d = ok.decide(s)
    assert (d.action, d.source, d.lesson) == ("recover", "claude", "x")
    bad = ClaudeCritic(runner=lambda prompt, cwd: json.dumps({"action": "rewrite_the_skill"}), library_dir=tmp_path)
    with pytest.raises(ValueError):
        bad.decide(s)


def test_the_critic_sees_only_what_the_arm_reports():
    sup = Supervisor(RuleCritic(), step_s=0.05, recovery=Actor)
    env = FakeEnv({0: ["grasp:cyl_1", "knockdown:cyl_2", "collision:hand-cyl_3", "safety:joint_speed"],
                   2: ["perception:tipped:cyl_2"]})
    _run(sup, env, Actor(), 4)
    assert list(sup.events) == ["safety:joint_speed", "perception:tipped:cyl_2"]  # no sim-only truth
