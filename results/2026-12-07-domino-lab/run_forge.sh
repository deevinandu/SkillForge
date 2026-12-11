#!/bin/bash
# Forge the lying-domino skill from four_dominoes_v0.0.3 with failure notes, as the domino library was built.
#   results/2026-12-07-domino-lab/run_forge.sh            lab twin of the new arm: the lab cell's shelves
#                                                          (tasks/franka_rebuild_fallen_dominoes_lab.json), its
#                                                          measured gripper, the 20 N stop
#   ENV=camera SEED=<best skill.py:Class> results/2026-12-07-domino-lab/run_forge.sh
#                                                          camera twin: + the calibrated D415 at 1280x720 and the
#                                                          real domino estimator
# Output goes to $L (default runs/forge_lab_cell or runs/forge_camera_cell). The notes file starts as a copy
# of FAILURE_NOTES_seed.md (sim history + what the real arm showed) and each round appends to it.
# TASK=<tasks/*.json stem> for another task; ENV=lab_old / camera_old for the original twins.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
TASK=${TASK:-franka_rebuild_fallen_dominoes_lab}
case ${ENV:-lab} in
  lab) FACTORY=skillforge.real.lab_twin:make_env_bashful; L=${L:-$REPO/runs/forge_lab_cell} ;;
  camera) FACTORY=skillforge.real.camera_twin:make_env_bashful; L=${L:-$REPO/runs/forge_camera_cell} ;;
  lab_old) FACTORY=skillforge.real.lab_twin:make_env; L=${L:-$REPO/runs/lab_forge} ;;
  camera_old) FACTORY=skillforge.real.camera_twin:make_env; L=${L:-$REPO/runs/camera_forge} ;;
  *) echo "ENV is lab, camera, lab_old or camera_old" >&2; exit 2 ;;
esac
SEED=${SEED:-results/2026-12-01-domino-lessons/hardware/skills/four_dominoes_v0.0.3.py:Scratch}
mkdir -p "$L/lib"
# NOTES / LESSONS: where a NEW run's notes and lessons come from. To carry on from the last run (its agent
# notes, real-trial entries and lessons), use the snapshot: NOTES=results/2026-12-07-domino-lab/forge_state/FAILURE_NOTES.md
# LESSONS=results/2026-12-07-domino-lab/forge_state/lessons
NOTES=${NOTES:-results/2026-12-07-domino-lab/FAILURE_NOTES_seed.md}
LESSONS=${LESSONS:-results/2026-12-01-domino-lessons/hardware/lessons}
[ -f "$L/FAILURE_NOTES.md" ] || cp "$NOTES" "$L/FAILURE_NOTES.md"
[ -n "$(ls "$L/lib" 2>/dev/null)" ] || cp "$LESSONS"/*.json "$L/lib/"
export MUJOCO_GL=${MUJOCO_GL:-egl} SKILLFORGE_FAILURE_NOTES=$L/FAILURE_NOTES.md
# the camera twin renders with EGL inside the sandbox: the default memory cap breaks it
export SKILLFORGE_SANDBOX_MAX_MEMORY_GB=${SKILLFORGE_SANDBOX_MAX_MEMORY_GB:-64}
export SKILLFORGE_SANDBOX_WORKERS=${SKILLFORGE_SANDBOX_WORKERS:-8}
# one agent call may take this long (s): camera-twin rounds hit the 1 h default on 2026-12-10
export SKILLFORGE_AGENT_TIMEOUT=${SKILLFORGE_AGENT_TIMEOUT:-7200}
unset PYTHONPATH
exec .venv/bin/python -m skillforge.cli forge "tasks/$TASK.json" \
  --env "$FACTORY" --seed-skill "$SEED" \
  --improver claude-code --model "${MODEL:-claude-sonnet-5-5}" \
  --rounds "${ROUNDS:-6}" --rollouts "${ROLLOUTS:-50}" --target "${TARGET:-0.9}" --dev-seeds "${DEV_SEEDS:-30}" --timeout "${TIMEOUT:-2400}" \
  --lessons "$L/lib" --lesson-policy scoped --verify-seeds 1000-1029 \
  --library "$L/library" --out "$L/forge"
