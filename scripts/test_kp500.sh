#!/bin/bash
# Test kp=500 on the 4 previously failed libero_10 tasks
set -e

PYTHON=/home/vsp1323/miniconda3/envs/lerobot/bin/python
LOGDIR=/tmp/kp500_logs
SCRIPTS=/home/vsp1323/alex/LIBERO/scripts

cd "$SCRIPTS"
rm -rf "$LOGDIR"
mkdir -p "$LOGDIR"

COMMON="--suite libero_10 --projector 17 --demo_idx 0 --preprocessor 2 \
  --steps replay eval --replay_mode both \
  --speed_thresh_frac 0.25 --gripper_lead 10 --gripper_lag 5 \
  --blend_deadzone 0.3 --tail_fraction 0.05 --tail_blend_max 0.7 \
  --w_ori 0.0 --approach_ori_boost 8.0 --approach_elbow_damp 0.8 \
  --ori_weight 1.0 --ori_weight_antijerk 0.5 \
  --tag kp500_test"

declare -A TASKS
TASKS[KS4]="KITCHEN_SCENE4_*"
TASKS[KS6]="KITCHEN_SCENE6_*"
TASKS[LR6]="LIVING_ROOM_SCENE6_*"
TASKS[S1]="STUDY_SCENE1_*"

PIDS=()
for key in KS4 KS6 LR6 S1; do
  pattern="${TASKS[$key]}"
  $PYTHON A_projector_check_task.py --task "$pattern" $COMMON \
    > "$LOGDIR/${key}.log" 2>&1 &
  PIDS+=($!)
  echo "[$(date +%H:%M:%S)] Launched $key (PID=$!)"
done

echo "[$(date +%H:%M:%S)] Waiting for ${#PIDS[@]} tasks..."

# Monitor loop — max 120s sleep intervals
while true; do
  alive=0
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null && alive=$((alive+1))
  done
  if [ "$alive" -eq 0 ]; then break; fi
  echo "[$(date +%H:%M:%S)] $alive tasks still running..."
  for key in KS4 KS6 LR6 S1; do
    if [ -f "$LOGDIR/${key}.log" ]; then
      last=$(tail -1 "$LOGDIR/${key}.log" 2>/dev/null)
      echo "  $key: $last"
    fi
  done
  sleep 60
done

wait

echo ""
echo "========== RESULTS =========="
for key in KS4 KS6 LR6 S1; do
  echo "--- $key ---"
  grep -E "Result:|Hum|Success:" "$LOGDIR/${key}.log" | tail -4
  echo ""
done
