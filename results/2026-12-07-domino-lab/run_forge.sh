#!/bin/bash
# Forge the lying-domino skill from four_dominoes_v0.0.3 with failure notes, as the domino library was built.
#   results/2026-12-07-domino-lab/run_forge.sh            lab twin (slow gripper, 20 N stop)
#   ENV=camera SEED=<best skill.py:Class> results/2026-12-07-domino-lab/run_forge.sh
#                                                          camera twin (rendered camera + real estimator)
# Output goes to $L (default runs/lab_forge or runs/camera_forge). The notes file starts as a copy of
# FAILURE_NOTES_seed.md (sim history + what the real arm showed) and each round appends to it.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
case ${ENV:-lab} in
  lab) FACTORY=skillforge.real.lab_twin:make_env; L=${L:-$REPO/runs/lab_forge} ;;
  camera) FACTORY=skillforge.real.camera_twin:make_env; L=${L:-$REPO/runs/camera_forge} ;;
  *) echo "ENV is lab or camera" >&2; exit 2 ;;
esac
SEED=${SEED:-results/2026-12-01-domino-lessons/hardware/skills/four_dominoes_v0.0.3.py:Scratch}
mkdir -p "$L/lib"
[ -f "$L/FAILURE_NOTES.md" ] || cp results/2026-12-07-domino-lab/FAILURE_NOTES_seed.md "$L/FAILURE_NOTES.md"
[ -n "$(ls "$L/lib" 2>/dev/null)" ] || cp results/2026-12-01-domino-lessons/hardware/lessons/*.json "$L/lib/"
export MUJOCO_GL=${MUJOCO_GL:-egl} SKILLFORGE_FAILURE_NOTES=$L/FAILURE_NOTES.md
export SKILLFORGE_SANDBOX_WORKERS=${SKILLFORGE_SANDBOX_WORKERS:-8}
unset PYTHONPATH
exec .venv/bin/python -m skillforge.cli forge tasks/franka_rebuild_fallen_dominoes_free.json \
  --env "$FACTORY" --seed-skill "$SEED" \
  --improver claude-code --model "${MODEL:-claude-sonnet-5-5}" \
  --rounds "${ROUNDS:-6}" --rollouts 50 --target 0.9 --dev-seeds 30 --timeout "${TIMEOUT:-2400}" \
  --lessons "$L/lib" --lesson-policy scoped --verify-seeds 1000-1029 \
  --library "$L/library" --out "$L/forge"
