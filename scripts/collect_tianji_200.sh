#!/usr/bin/env bash
# Run from the repository root. Pass --run RUN_DIR to resume a previous collection.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
args=(
  --gain-profile low-heavy
  --context three_speed_28s
  --layout horizontal
  --workers 8
)
new_run=(
  --configs 200
  --episodes-per-config 100
  --empty-episodes-per-config 10
  --seed 42
  --output sim_data/tianji_torque_dataset
)
for arg in "$@"; do
  case "$arg" in
    --run|--run=*) new_run=() ;;
  esac
done
exec conda run --no-capture-output -n mujoco python -u -m tianji_collection \
  "${args[@]}" "${new_run[@]}" "$@"
