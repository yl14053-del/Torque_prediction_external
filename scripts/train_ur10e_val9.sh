#!/usr/bin/env bash
# EVT 100 Hz prediction with 100 Hz and 20 Hz histories, config_0009 held out.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

training_args=(
  --data sim_data/evt_dataset_100/run_20261203_213202_124259
  --output runs/torque/evt_dual_rate_100hz_20hz_val9
  --val-configs config_0009
  --fusion concat
  --joint-layers 2
  --history-encoder dual-rate-transformer
  --history-layers 2
  --history-heads 4
  --history-window-batch-size 128
  --history-frames 81
  --include-q
  --q-command-field q_cmd_servo
  --normalize-inputs
  --tool-delta-loss-weight 1.0
# --tool-high-torque-weight 2
  --context-type three_speed_28s
  --reference-context-type three_speed_28s
  --context-encoder dilated_cnn
  --context-window 128
  --context-stride 64
  --full-probability 0.5
  --crop-seconds 4 8
  --epochs 30
  --steps-per-epoch 0
  --batch-size 16
  --chunk 64
  --lr 0.0001
  --min-lr 0.00001
  --lr-schedule cosine
  --loss smooth_l1
  --loss-beta-nm 1.0
  --debug-every 1000
  --seed 42
  --threads "$(nproc)"
  --device cuda
)

exec conda run --no-capture-output -n neural_actuator python -u scripts/train_torque_shared_context.py "${training_args[@]}" "$@"
