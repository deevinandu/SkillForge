#!/usr/bin/env bash
# Dominoes through the scoped lesson library, in sim (MuJoCo), agent = Claude Code CLI on Sonnet.
# Task franka_rebuild_fallen_dominoes_free: four fallen dominoes; stand them up, line them on their
# spots, topple the row. The shelves are in the scene but not marked as a ledge, so using them is
# the agent's own idea. The Franka writes the program FROM SCRATCH (ASPIRE's v00): it starts from a
# skill that holds still and sees only its own workspace. Each lesson it proposes is then re-derived
# blind by a fresh agent on seeds 1000-1029 and promoted only if that works.
#
#   scripts/domino_lessons.sh run NAME      new run, or continue NAME (e.g. one unpacked from a teammate)
#                                           from its best version with the agent rounds it has left
#   scripts/domino_lessons.sh build NAME TASK LIBDIR [scoped|share_all|none]
#                                           from scratch on TASK (a tasks/*.json stem), shown LIBDIR's lessons
#   scripts/domino_lessons.sh pack NAME     -> NAME.tgz to send back;  unpack FILE.tgz
#
# Waits while the Claude CLI does not answer (usage limit) and continues from the best version
# afterwards, so nothing is lost. Env: OUT, PY (default .venv/bin/python), CLAUDE, MODEL,
# TASK (default franka_rebuild_fallen_dominoes_free), FORGE_ENV (env factory module:attr, e.g. the lab twin), AGENT_ROUNDS (default 5), SKILLFORGE_SANDBOX_WORKERS (default half the cores, max 12). Needs `claude -p ok` to answer and the repo's .venv.
set -u
# version with the rounds it has left, and a lesson whose blind verification died on the limit is verified again.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd); R=${OUT:-$HOME/sf_runs_dom}; PY=${PY:-$WT/.venv/bin/python}; CLAUDE=${CLAUDE:-claude}
M=${MODEL:-claude-sonnet-5-5}; ROUNDS=$(( ${AGENT_ROUNDS:-5} + 1 ))
[ "$(uname)" = Linux ] && export MUJOCO_GL=${MUJOCO_GL:-egl}; unset PYTHONPATH; cd $WT
mkdir -p "$R"
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
export SKILLFORGE_SANDBOX_WORKERS=${SKILLFORGE_SANDBOX_WORKERS:-$(( NCPU / 2 > 12 ? 12 : (NCPU / 2 < 1 ? 1 : NCPU / 2) ))}  # evaluations split over this many sandboxes
log() { echo "$(date '+%F %T') $*" | tee -a $R/queue.log; }
cc_ok() { timeout 180 $CLAUDE -p ok --model $M --output-format json 2>/dev/null | $PY -c 'import sys,json; d=json.load(sys.stdin); sys.exit(1 if d.get("is_error") else 0)' 2>/dev/null; }
wait_for_claude() { until cc_ok; do log "Claude CLI not answering (usage limit?); waiting 10 min"; sleep 600; done; }

state() {  # run_dir task -> "used_rounds limit_rounds best_rate best_ref"
  $PY - "$1" "$2" <<'PYEOF'
import glob, json, sys
from skillforge.agents import SkillLibrary
d, task = sys.argv[1], sys.argv[2]
used = lim = 0
for f in sorted(glob.glob(d + "/forge*/*/history.json")):
    for r in json.load(open(f))["rounds"][1:]:  # round 0 is the seed's evaluation
        if "improver error" in (r.get("reason") or "") and not (r.get("usage") or {}).get("output_tokens"):
            lim += 1
        else:
            used += 1
lib = SkillLibrary(d + "/library")
try:
    src, rep = lib.best(task)
    rate = rep.success_rate if hasattr(rep, "success_rate") else 0.0
    ref = f"{lib._dir(task, src.version)}/skill.py:{src.entrypoint}"
except Exception:
    rate, ref = 0.0, "-"
print(used, lim, rate, ref)
PYEOF
}
reverify() {  # run_dir task: lessons whose verification died on a usage limit (no attempt produced code)
  for id in $($PY - "$1/lib" <<'PYEOF'
import sys
from skillforge.agents.lessons import LessonStore
for les in LessonStore(sys.argv[1]).all():
    v = les.verification or {}
    att = v.get("attempts") or []
    if les.status == "proposed" or (les.status == "refuted" and att and all(not a.get("version") for a in att)):
        print(les.id)
PYEOF
  ); do
    wait_for_claude; log "verify again $id ($1)"
    $PY -m skillforge.cli lessons --dir $1/lib verify $id --improver claude-code --model $M --task tasks/$2.json ${FORGE_ENV:+--env $FORGE_ENV} \
      --library $1/library --out $1/verify_$id 2>&1 | tail -1 | tee -a $R/queue.log
    $PY -m skillforge.cli lessons --dir $1/lib admit $id --method checking 2>&1 | tail -1 | tee -a $R/queue.log
  done
}
forge_run() {  # name task policy lessons_src(or -) [continue]: from scratch, resumed after limits
  local name=$1 task=$2 pol=$3 src=$4 d=$R/$1 k=0
  if [ "${5:-}" != continue ] && [ "${5:-}" != resume ]; then
    rm -rf $d; mkdir -p $d; if [ "$src" = - ]; then mkdir -p $d/lib; else cp -r $src $d/lib; fi
  fi
  while :; do
    read used lim rate ref < <(state $d $task)
    log "$name: rounds used $used, lost to limit $lim, best $rate ($ref)"
    if [ -n "${started:-}" ] || [ "${5:-}" = continue ] || [ "${5:-}" = resume ]; then
      awk "BEGIN{exit !($rate >= 0.9)}" && break
      [ "$used" -ge $((ROUNDS-1)) ] && break
      [ "$lim" -eq 0 ] && [ "${5:-}" != resume -o -n "${started:-}" ] && break  # stopped for another reason: don't burn more rounds
      [ $k -ge 4 ] && break
    fi
    started=1; k=$((k+1)); wait_for_claude
    local left=$((ROUNDS-1-used)) resume=""
    [ "$ref" != - ] && [ "$used" -gt 0 -o "$lim" -gt 0 ] && resume="--resume-from $ref"
    log "start $name part $k (task $task, lessons shown: $pol, $left agent rounds left) $resume"
    $PY -m skillforge.cli forge tasks/$task.json ${FORGE_ENV:+--env $FORGE_ENV} --from-scratch $resume --improver claude-code --model $M \
      --rounds $((left+1)) --rollouts 50 --target 0.9 --timeout 2400 --dev-seeds 30 \
      --lessons $d/lib --lesson-policy $pol --verify-seeds 1000-1029 --library $d/library --out $d/forge_p$k >> $d/forge.log 2>&1
    log "done $name part $k: $(grep -h '^stopped' $d/forge.log | tail -1)"
    # a part that died on the limit is resumed; a 'state' with lim unchanged ends the loop above
    read u2 l2 r2 f2 < <(state $d $task); [ "$l2" -eq "$lim" ] && { unset started; log "$name: best $r2"; break; }
  done
  unset started
  reverify $d $task
  $PY -m skillforge.cli lessons --dir $d/lib list 2>&1 | tee -a $R/queue.log
}

T=${TASK:-franka_rebuild_fallen_dominoes_free}  # TASK=<tasks/*.json stem> for another task
case "${1:-} ${2:-}" in
  "run "?*)  # from scratch on the Franka; a second call (or a usage limit) continues from the best version
    d=$R/$2; mkdir -p $R
    if [ -d $d/library ]; then forge_run $2 $T none - resume; else forge_run $2 $T none -; fi
    log "$2 done: pack it with  $0 pack $2" ;;
  "build "?*)  # build NAME TASK LIBDIR [POLICY]: from scratch on TASK, shown the promoted lessons in LIBDIR
    # (default policy scoped: general + this robot's; share_all: every one; none: the control)
    [ -d "${4:-}" ] || { echo "usage: $0 build NAME TASK LIBDIR [scoped|share_all|none]"; exit 2; }
    forge_run $2 $3 ${5:-scoped} $4
    log "$2 done: pack it with  $0 pack $2" ;;
  "pack "?*) cd $R && tar czf $R/$2.tgz --exclude=claude_code $2 queue.log && echo "wrote $R/$2.tgz" ;;
  "unpack "?*) tar xzf "$2" -C $R --exclude=queue.log && echo "unpacked into $R" ;;
  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
