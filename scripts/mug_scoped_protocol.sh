#!/usr/bin/env bash
# The scoped-library protocol on the far-reach mug task, split across two laptops so each runs on
# its owner's own Claude account. Robot A = Franka Panda ("franka"), robot C = the locked-joint
# Franka ("locked", a weak stand-in for a different arm type). All simulation.
#
#   phase1 franka   G : Franka writes the far-task program from scratch (no lessons shown),
#                       then its lessons are verified blind and admitted
#   phase1 locked   H1: the same for the locked robot
#   pack <name>         write <name>.tgz of the outputs the other laptop needs; unpack <file.tgz>
#   phase2 franka   check G's lessons on the locked robot's program (needs H1 unpacked) -> scope
#   phase2 locked   check H1's lessons on the Franka's program (needs G unpacked): negative transfer
#   phase3 locked   H2 share everything, H3 scoped only, with G's scoped lessons (needs phase2
#                   franka's G unpacked)
#   all             every phase above in order on ONE laptop (no archives to swap)
#
# Usage:  scripts/mug_scoped_protocol.sh phase1 locked      (from the repo root, venv in .venv)
# Outputs go to $OUT (default ~/sf_runs). Before every agent step it waits until the Claude Code
# CLI answers, so a usage limit pauses it instead of wasting repair rounds; a forge that still hit
# a limit is rerun once.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HOME/sf_runs}
PY=${PY:-$REPO/.venv/bin/python}
CLAUDE=${CLAUDE:-claude}
MODEL=${MODEL:-claude-sonnet-5-5}
ROUNDS=${ROUNDS:-5}
LIB0=$REPO/results/2026-11-29-mug-lessons/lib   # lesson L001 (single peg), promoted, scope general
[ "$(uname)" = Linux ] && export MUJOCO_GL=${MUJOCO_GL:-egl}
unset PYTHONPATH
mkdir -p "$OUT/work"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/protocol.log"; }

cc_ok() { timeout 180 "$CLAUDE" -p ok --output-format json 2>/dev/null | "$PY" -c 'import sys,json; d=json.load(sys.stdin); sys.exit(1 if d.get("is_error") else 0)' 2>/dev/null; }
wait_for_claude() { until cc_ok; do log "Claude CLI not answering (usage limit?); waiting 10 min"; sleep 600; done; }
limit_errors() {  # rounds whose improver call failed instantly with no tokens (a usage limit)
  "$PY" - "$1" <<'EOF'
import glob, json, sys
n = 0
for f in glob.glob(sys.argv[1] + "/forge/*/history.json"):
    for r in json.load(open(f))["rounds"]:
        if "improver error" in (r.get("reason") or "") and not (r.get("usage") or {}).get("output_tokens"):
            n += 1
print(n)
EOF
}

forge() {  # name task policy lessons_dir
  local name=$1 task=$2 pol=$3 src=$4 d=$OUT/$1 try
  for try in 1 2; do
    wait_for_claude
    rm -rf "$d"; mkdir -p "$d"; cp -r "$src" "$d/lib"
    log "start $name (task $task, lessons shown: $pol, try $try)"
    "$PY" -m skillforge.cli forge "$REPO/tasks/$task.json" --from-scratch --improver claude-code \
      --model "$MODEL" --rounds "$ROUNDS" --rollouts 100 --target 0.9 \
      --lessons "$d/lib" --lesson-policy "$pol" --library "$d/library" --out "$d/forge" > "$d/forge.log" 2>&1
    log "done $name: $(grep -h '^stopped' "$d/forge.log" | head -1)"
    if [ "$(limit_errors "$d")" -gt 0 ] && [ "$try" = 1 ]; then log "$name lost rounds to a usage limit; rerunning"; mv "$d" "$d.limited"; else return 0; fi
  done
}
proposed() {  # lib task -> proposed lesson ids from that task
  "$PY" - "$1" "$2" <<'EOF'
import sys
from skillforge.agents.lessons import LessonStore
for les in LessonStore(sys.argv[1]).all():
    if les.source.task_id == sys.argv[2] and les.status == "proposed":
        print(les.id)
EOF
}
own_promoted() {  # lib task -> promoted lesson ids from that task
  "$PY" - "$1" "$2" <<'EOF'
import sys
from skillforge.agents.lessons import LessonStore
for les in LessonStore(sys.argv[1]).all():
    if les.source.task_id == sys.argv[2] and les.status == "promoted":
        print(les.id)
EOF
}
best_skill() {  # library task -> path.py:Class
  "$PY" - "$1" "$2" <<'EOF'
import sys
from skillforge.agents import SkillLibrary
lib = SkillLibrary(sys.argv[1]); src, _ = lib.best(sys.argv[2])
print(f"{lib._dir(sys.argv[2], src.version)}/skill.py:{src.entrypoint}")
EOF
}
verify_admit() {  # lib id task library
  wait_for_claude; log "verify $2"
  "$PY" -m skillforge.cli lessons --dir "$1" verify "$2" --improver claude-code --model "$MODEL" \
    --task "$REPO/tasks/$3.json" --library "$4" --out "$OUT/work/verify_$2" 2>&1 | tail -1 | tee -a "$OUT/protocol.log"
  "$PY" -m skillforge.cli lessons --dir "$1" admit "$2" --method checking 2>&1 | tail -1 | tee -a "$OUT/protocol.log"
}
check() {  # lib id robot task skillref
  wait_for_claude; log "check $2 on $3"
  "$PY" -m skillforge.cli lessons --dir "$1" check "$2" --improver claude-code --model "$MODEL" \
    --target "$3=$REPO/tasks/$4.json=$5" --out "$OUT/work/check_$2_$3" 2>&1 | tail -1 | tee -a "$OUT/protocol.log"
}
rescope() {  # lib: decide each promoted lesson's scope from its checks
  "$PY" - "$1" <<'EOF' 2>&1 | tee -a "$OUT/protocol.log"
import sys
from skillforge.agents.lessons import LessonStore
from skillforge.agents.scope import decide_scope
s = LessonStore(sys.argv[1])
for les in s.all():
    if les.status == "promoted":
        sc = decide_scope(les, "checking"); s.set_scope(les.id, sc, "checking"); print("scope", les.id, sc.label())
EOF
}
need() { [ -d "$OUT/$1/library" ] || { echo "missing $OUT/$1: unpack the other laptop's archive first"; exit 2; }; }

G=G_franka_far; H1=H1_locked_far
case "${1:-} ${2:-}" in
  "phase1 franka")
    forge $G franka_hang_mug_far none "$LIB0"
    ids=$(proposed "$OUT/$G/lib" franka_hang_mug_far)
    [ -z "$ids" ] && log "WARNING: G proposed no lessons (an agent cut off before writing LESSONS.json?); later checks will have nothing to test"
    for id in $ids; do verify_admit "$OUT/$G/lib" "$id" franka_hang_mug_far "$OUT/$G/library"; done
    log "phase1 franka done: now run  $0 pack G  and send G.tgz" ;;
  "phase1 locked")
    forge $H1 panda_locked_hang_mug_far none "$LIB0"
    ids=$(proposed "$OUT/$H1/lib" panda_locked_hang_mug_far)
    [ -z "$ids" ] && log "WARNING: H1 proposed no lessons (an agent cut off before writing LESSONS.json?); later checks will have nothing to test"
    for id in $ids; do verify_admit "$OUT/$H1/lib" "$id" panda_locked_hang_mug_far "$OUT/$H1/library"; done
    log "phase1 locked done: now run  $0 pack H1  and send H1.tgz" ;;
  "phase2 franka")
    need $H1; HS=$(best_skill "$OUT/$H1/library" panda_locked_hang_mug_far)
    for id in $(own_promoted "$OUT/$G/lib" franka_hang_mug_far); do check "$OUT/$G/lib" "$id" franka_panda_locked panda_locked_hang_mug_far "$HS"; done
    rescope "$OUT/$G/lib"
    log "phase2 franka done: now run  $0 pack G  and send G.tgz again (it carries the scopes)" ;;
  "phase2 locked")
    need $G; GS=$(best_skill "$OUT/$G/library" franka_hang_mug_far)
    for id in $(own_promoted "$OUT/$H1/lib" panda_locked_hang_mug_far); do check "$OUT/$H1/lib" "$id" franka_panda franka_hang_mug_far "$GS"; done
    rescope "$OUT/$H1/lib"
    log "phase2 locked done (negative transfer measured): run  $0 pack H1  and send H1.tgz" ;;
  "phase3 locked")
    need $G
    forge H2_locked_far_shareall panda_locked_hang_mug_far share_all "$OUT/$G/lib"
    forge H3_locked_far_scoped panda_locked_hang_mug_far scoped "$OUT/$G/lib"
    log "phase3 done: run  $0 pack H  and send H.tgz" ;;
  "all ")
    "$0" phase1 franka && "$0" phase1 locked && "$0" phase2 franka && "$0" phase2 locked && "$0" phase3 locked
    log "all phases done: send $OUT/protocol.log and  $0 pack G ; $0 pack H  (G.tgz, H.tgz)" ;;
  "pack "*)
    cd "$OUT" && tar czf "$OUT/$2.tgz" --exclude='claude_code' --exclude='*.limited' $(ls -d "$2"* 2>/dev/null) protocol.log
    echo "wrote $OUT/$2.tgz" ;;
  "unpack "*)
    tar xzf "$2" -C "$OUT" --exclude=protocol.log && echo "unpacked into $OUT" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
