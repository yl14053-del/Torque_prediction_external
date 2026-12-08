#!/usr/bin/env bash
# EVT 100x100 comparison with config_0009 held out.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

training_args=(
  --data sim_data/evt_dataset_100/run_20261203_213202_124259
  --output runs/torque/evt_label_val9_his_81_high2_delta05_cnn_servo_q
  --val-configs config_0009
  --fusion concat
  --history-encoder cnn
#  --task-labels runs/torque/evt_dataset_100_task_labels
  --history-frames 81
  --include-q
  --q-command-field q_cmd_servo
  --normalize-inputs
  --tool-delta-loss-weight 0.5
  --tool-high-torque-weight 2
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
