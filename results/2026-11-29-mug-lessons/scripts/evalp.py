"""python runs/mug/evalp.py <task> <skill module or path> <lo> <hi> [attr=val ...]"""
import sys, json, collections
from skillforge.cli import load_seed_skill
from skillforge.contracts import TaskSpec
from skillforge.eval.parallel import evaluate_parallel
from skillforge.sim import make_env
if __name__ == "__main__":
    tid, ref, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    task = TaskSpec.model_validate_json(open(f"tasks/{tid}.json").read())
    src = load_seed_skill(ref)
    for kv in sys.argv[5:]:  # quick parameter overrides by appending class attrs
        k, v = kv.split("=")
        src = src.model_copy(update={"code": src.code + f"\n{src.entrypoint}.{k} = {v}\n"})
    rep, eps = evaluate_parallel(make_env, src, task, range(lo, hi), workers=int(__import__("os").environ.get("WORKERS", "4")))
    print(rep.summary())
    fails = [(e.seed, e.failure, e.failure_detail) for e in eps if not e.success]
    print("failed seeds:", fails[:30])
