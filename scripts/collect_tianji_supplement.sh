#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source_args=(--source sim_data/tianji/run_20261214_175748_512852)
for arg in "$@"; do
  case "$arg" in
    --source|--source=*|--run|--run=*|--replay|--replay=*) source_args=() ;;
  esac
done
exec conda run --no-capture-output -n mujoco python -u -m tianji_collection.supplement \
  --workers 8 "${source_args[@]}" "$@"
