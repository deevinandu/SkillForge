#!/bin/bash
# The perception lesson library for the domino estimator (README section A): render the frames once,
# then agent rounds on the estimator, gated on held-out frames and the real probe frame, each accepted
# change filed as a lesson and verified blind by a fresh agent.
#   results/2026-12-07-domino-lab/run_perception_forge.sh                  4 rounds, output runs/perception_lab
#   ROUNDS=6 ROOT=runs/perception_lab2 results/2026-12-07-domino-lab/run_perception_forge.sh
#   SEED_EST=<an estimator.py> ROOT=<new root> ...   start a new library from that file instead of real/dominoes.py
#   (a new ROOT renders its own frames unless you link data/ from an earlier root)
# Progress: grep '^round\|lesson' runs/perception_lab.log ; results: .venv/bin/python -m
# skillforge.real.domino_perception_forge best
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
ROOT=${ROOT:-runs/perception_lab}
export MUJOCO_GL=${MUJOCO_GL:-egl}
unset PYTHONPATH
.venv/bin/python -m skillforge.real.domino_perception_forge --root "$ROOT" build-data --workers "${WORKERS:-6}"
exec .venv/bin/python -m skillforge.real.domino_perception_forge --root "$ROOT" forge \
  --rounds "${ROUNDS:-4}" --model "${MODEL:-claude-sonnet-5-5}" ${SEED_EST:+--seed-estimator "$SEED_EST"}
