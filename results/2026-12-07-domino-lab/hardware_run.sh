#!/bin/bash
# One real lying-domino trial on the new lab arm (control PC iam-bashful), end to end:
#
#   results/2026-12-07-domino-lab/hardware_run.sh "<your name>" [SKILL_FILE.py:Class] [SEED]
#
# Before: control box on, arm unlocked and BLUE (Desk), control PC on, someone at the e-stop.
# Skill: the laptop's forge result in results/2026-12-07-domino-lab/skills/ (see README A0); without a path
# it falls back to the best version in runs/forge_lab_cell/library, if this machine ran the forge. SEED (default 0) picks the start layout; the runner tells you
# where to lay each domino and checks it with the camera.
#
# Steps (each stops the script if it fails):
#   1. franka-interface ready? (if not: it starts the control-PC stack; type the control PC password)
#   2. register the skill on the lab-cell twin (50 seeds; refused below the bar MIN_LOWER, default 0.25)
#   3. approve that exact version for hardware under your name
#   4. dry run of the approved version (sim behind the arm's safety layer), seeds 0-2
#   5. home the arm, start the frankapy bridge, run ONE real trial at SPEED (default 0.05 m/s)
# Ctrl-C the script BEFORE pressing the e-stop or the grey buttons (mid-skill it crashes franka_interface).
set -euo pipefail
NAME=${1:?usage: $0 "<your name>" [SKILL_FILE.py:Class] [SEED]}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
# TASK=tasks/franka_stack_can_pyramid_bashful.json PLACEMENT=--free-placement for the can pyramid (README)
TASK=${TASK:-tasks/franka_rebuild_fallen_dominoes_lab.json}
TASK_ID=$(basename "$TASK" .json)
PLACEMENT=${PLACEMENT:-}
EXTRINSICS=results/2026-12-07-domino-lab/lab_camera/T_world_cam.json  # new mount, table-height corrected
FRANKAPY=$HOME/Documents/frankapy
SEED=${3:-0}; SPEED=${SPEED:-0.05}; MIN_LOWER=${MIN_LOWER:-0.25}; PORT=8765
PY=$REPO/.venv/bin/python
export MUJOCO_GL=${MUJOCO_GL:-egl}

ros() { set +u; source /opt/ros/noetic/setup.bash; source "$FRANKAPY/catkin_ws/devel/setup.bash"; set -u; }
ready() { ros; timeout 8 rostopic echo -n 1 /franka_interface_status_publisher_node_1/franka_interface_status 2>/dev/null | grep -q "is_ready: True"; }

echo "== 1. control PC"
if ready; then echo "franka-interface is ready"; else
    echo "starting the control-PC stack on iam-bashful (it opens terminals; type the password if asked)"
    bash "$FRANKAPY/bash_scripts/start_control_pc.sh" -u student -i iam-bashful
    for _ in $(seq 60); do ready && break; sleep 2; done
    ready || { echo "franka-interface not ready after 2 min: check the arm is blue and the terminals for errors" >&2; exit 1; }
fi

echo "== 2. skill"
SKILL=${2:-}
if [[ -z $SKILL ]]; then
    SKILL=$("$PY" - "$TASK_ID" <<'PY'
import sys
from skillforge.agents import SkillLibrary
lib = SkillLibrary("runs/forge_lab_cell/library")
try:
    src, rep = lib.best(sys.argv[1])
    print(f"{lib._dir(sys.argv[1], src.version)}/skill.py:{src.entrypoint}")
except Exception:
    print("")
PY
)
    [[ -n $SKILL ]] || { echo "no overnight forge result in runs/forge_lab_cell/library: give a skill file" >&2; exit 1; }
fi
# The library version: VERSION=..., else the skill class's own `version = "x.y.z"` (the loader labels
# every skill FILE 0.1.0, so two different files collided on 0.1.0: 2026-12-09)
VERSION=${VERSION:-$("$PY" - "$SKILL" <<'PY'
import re, sys
path, _, cls = sys.argv[1].partition(":")
code = open(path).read()
i = code.find(f"class {cls or 'Scratch'}")
m = re.search(r'^\s+version\s*=\s*["\']([^"\']+)["\']', code[i:] if i >= 0 else code, re.M)
print(m.group(1) if m else "")
PY
)}
[[ -n $VERSION ]] || { echo "no version in $SKILL: give VERSION=x.y.z" >&2; exit 1; }
echo "skill $SKILL (version $VERSION)"
if [[ -d runs/library/$TASK_ID/$VERSION ]]; then
    # the stored code must be this file's, or the arm would run another skill under this version
    "$PY" - "$SKILL" "runs/library/$TASK_ID/$VERSION" <<'PY' || exit 1
import sys, pathlib
f = pathlib.Path(sys.argv[1].partition(":")[0]).read_text()
lib = pathlib.Path(sys.argv[2])
stored = next((p.read_text() for p in lib.glob("*.py")), None)
if stored is not None and stored.strip() != f.strip():
    sys.exit(f"runs/library already holds a DIFFERENT skill as this version ({lib}): give VERSION=<new>")
PY
    echo "version $VERSION is already registered for $TASK_ID"
else
    echo "== registering on the lab-cell twin (50 seeds, a few minutes; bar $MIN_LOWER)"
    "$PY" -m skillforge.real register "$TASK" --skill-file "$SKILL" --version "$VERSION" \
        --env skillforge.real.lab_twin:make_env_bashful --seeds 0-49 --min-lower "$MIN_LOWER"
fi

echo "== 3. approval"
read -r -p "Approve $TASK_ID@$VERSION for the real arm as '$NAME'? [y/N] " ok
[[ $ok == [yY] ]] || { echo "not approved; stopping"; exit 1; }
"$PY" -m skillforge.real approve "$TASK" "$VERSION" --by "$NAME"

if [[ ${DRY_RUN:-1} == 1 ]]; then
    echo "== 4. dry run (sim, the arm's safety layer), seeds 0-2"
    "$PY" -m skillforge.real run "$TASK" --skill "$VERSION" --dry-run --seeds 0-2
else
    echo "== 4. dry run SKIPPED (DRY_RUN=0)"
fi

echo "== 5. real trial, seed $SEED, speed $SPEED m/s"
read -r -p "REAL ARM. Arm blue, table clear except the task's objects, someone at the e-stop? [y/N] " ok
[[ $ok == [yY] ]] || { echo "aborted"; exit 1; }
pgrep -f frankapy_bridge_server.py >/dev/null && { echo "a bridge is already running: stop it first" >&2; exit 1; }
./reset.sh  # home the arm, open the gripper
ros
log=runs/real/bridge_server_$(date +%H%M%S).out
PYTHONPATH=$FRANKAPY:${PYTHONPATH:-} /usr/bin/python3 scripts/frankapy_bridge_server.py --port "$PORT" \
    --log runs/real/bridge.jsonl >"$log" 2>&1 &
bridge=$!
trap 'echo "stopping bridge ($bridge)"; kill -INT $bridge 2>/dev/null; wait $bridge 2>/dev/null || true' EXIT
for _ in $(seq 120); do
    grep -q "bridge listening" "$log" && break
    kill -0 "$bridge" 2>/dev/null || { echo "bridge died:" >&2; tail -20 "$log" >&2; exit 1; }
    sleep 1
done
grep -q "bridge listening" "$log" || { echo "bridge not up after 120 s" >&2; tail -20 "$log" >&2; exit 1; }
"$PY" -m skillforge.real run "$TASK" --skill "$VERSION" --seeds "$SEED-$SEED" \
    --extrinsics "$EXTRINSICS" --port "$PORT" --speed "$SPEED" --critic none ${PLACEMENT:+"$PLACEMENT"}
