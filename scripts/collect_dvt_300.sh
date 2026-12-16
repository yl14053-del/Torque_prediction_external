#!/usr/bin/env bash
# Collect randomized DVT continuous-transfer tasks. Use --run RUN_DIR to resume.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

new_run=(
  --configs 300
  --episodes-per-config 150
  --empty-episodes-per-config 10
  --gain-spread 0.25
  --min-payload-kg 1.5
  --layout randomized
  --motion mixed
  --outcome normal
  --robots-per-scene 1
  --blend-transfer
  --seed 0
  --output sim_data/dvt_suction_dataset
)
for arg in "$@"; do
  case "$arg" in
    --run|--run=*|--replay|--replay=*) new_run=(); break ;;
  esac
done

exec conda run --no-capture-output -n mujoco python -u scripts/collect_dvt_suction_dataset.py \
  --workers 8 "${new_run[@]}" "$@"
