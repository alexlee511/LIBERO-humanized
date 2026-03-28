#!/usr/bin/env bash
# Sweep blend_deadzone values across all libero_10 tasks
# Collects UNIFIED and noMJE scores for each deadzone

set -e

PY=/home/vsp1323/miniconda3/envs/lerobot/bin/python
SCRIPT_DIR=/home/vsp1323/alex/LIBERO/scripts
OUT_DIR=/tmp/dz_sweep_results

mkdir -p "$OUT_DIR"
cd "$SCRIPT_DIR"

BEST_PARAMS=(
  --w_ori 0.0
  --approach_ori_boost 8.0
  --approach_elbow_damp 0.8
  --ori_weight 1.0
  --ori_weight_antijerk 0.5
  --tail_fraction 0.05
  --tail_blend_max 0.7
  --speed_thresh_frac 0.25
  --gripper_lead 10
  --gripper_lag 5
)

for DZ in 0.1 0.15 0.2 0.25 0.3; do
  echo ""
  echo "========================================================"
  echo "  DEADZONE = $DZ"
  echo "========================================================"
  
  LOGFILE="$OUT_DIR/dz_${DZ}.log"
  
  $PY A_projector_check_task.py \
    --suite libero_10 \
    --projector 17 \
    --demo_idx 0 \
    --steps preprocess replay eval \
    --replay_mode both \
    "${BEST_PARAMS[@]}" \
    --blend_deadzone "$DZ" \
    --tag "dz_${DZ}" 2>&1 | tee "$LOGFILE"
  
  echo ""
  echo "--- dz=$DZ done ---"
  echo ""
done

echo ""
echo "ALL DONE. Logs in $OUT_DIR/"
echo ""

# Print summary from all logs
echo "========================================================"
echo "  CONSOLIDATED SUMMARY"
echo "========================================================"
for DZ in 0.1 0.15 0.2 0.25 0.3; do
  LOGFILE="$OUT_DIR/dz_${DZ}.log"
  echo ""
  echo "--- dz=$DZ ---"
  # Extract the SUMMARY block
  sed -n '/═.*SUMMARY/,/═.*$/p' "$LOGFILE"
done
