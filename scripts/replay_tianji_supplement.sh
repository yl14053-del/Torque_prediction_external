#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec conda run --no-capture-output -n "${TORQUE_CONDA_ENV:-mujoco}" python -u scripts/replay_tianji_supplement.py "$@"
