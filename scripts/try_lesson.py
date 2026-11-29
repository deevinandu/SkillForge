"""Score a skill against an edited copy of it, paired on the same seeds, on any arm twin.

    # does a longer wait after closing help the lab Franka's twin on the lab can pyramid?
    python scripts/try_lesson.py --task tasks/franka_stack_can_pyramid_lab.json --skill place_in_order \
        --env skillforge.real.lab_twin:make_env --insert-after "    tol = 0.002" "    settle_steps = 24" --seeds 20

    python scripts/try_lesson.py --task tasks/franka_hang_mug.json --skill hang_mug \
        --env skillforge.sim.arm_twin:franka_lab_2 --replace "grasp_depth = 0.018" "grasp_depth = 0.022"

Evaluates both in the sandbox (as forge does) and prints each success rate and the paired count
(seeds only the edit solves / only the original solves) with the one-sided McNemar p.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from skillforge.agents.library import paired_compare
from skillforge.agents.sandbox import evaluate_source
from skillforge.agents.scripted import ScriptStep
from skillforge.cli import load_seed_skill
from skillforge.contracts import TaskSpec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--skill", required=True, help="skillforge.skills module or path.py[:Class]")
    ap.add_argument("--env", default="skillforge.sim:make_env", help="module:attr, e.g. skillforge.sim.arm_twin:franka_lab_1")
    ap.add_argument("--replace", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    ap.add_argument("--insert-after", nargs=2, action="append", default=[], metavar=("ANCHOR", "TEXT"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()
    task = TaskSpec.model_validate(json.loads(Path(a.task).read_text()))
    base = load_seed_skill(a.skill)
    code = ScriptStep(replace=a.replace, insert_after=a.insert_after).apply(base.code)
    if code is None or code == base.code:
        raise SystemExit("the edit does not apply to this skill (old text / anchor not found)")
    cand = base.model_copy(update={"code": code, "version": base.version + "+edit"})
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    out = {}
    for name, src in (("original", base), ("edited", cand)):
        res = evaluate_source(task, src, a.env, seeds, timeout_s=a.timeout, max_failures=len(seeds))
        if res.error:
            print(f"{name}: sandbox {res.stage}: {res.error[-800:]}")
        r = res.report
        print(f"{name:8s} {r.n_success}/{r.n_rollouts} ({r.success_rate:.0%})  failures {r.failure_counts}", flush=True)
        out[name] = res.outcomes or {}
    cmp = paired_compare(out["original"], out["edited"])
    print(f"paired: edit solves {cmp.cand_only} seeds the original fails, loses {cmp.best_only}; p_gain = {cmp.p_value:.3g}")


if __name__ == "__main__":
    main()
