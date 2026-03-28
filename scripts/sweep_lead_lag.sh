#!/usr/bin/env bash
# Sweep gripper_lead/lag on KS4, KS6, LR1
# Compare 3 configs at dz=0.15

set -e
PY=/home/vsp1323/miniconda3/envs/lerobot/bin/python
SCRIPT_DIR=/home/vsp1323/alex/LIBERO/scripts
OUT=/tmp/leadlag_sweep
cd "$SCRIPT_DIR"

TASKS=(
  "KITCHEN_SCENE4_*"
  "KITCHEN_SCENE6_*"
  "LIVING_ROOM_SCENE1_*"
)

COMMON=(
  --suite libero_10
  --projector 17
  --demo_idx 0
  --steps preprocess replay eval
  --replay_mode both
  --w_ori 0.0
  --approach_ori_boost 8.0
  --approach_elbow_damp 0.8
  --ori_weight 1.0
  --ori_weight_antijerk 0.5
  --tail_fraction 0.05
  --tail_blend_max 0.7
  --speed_thresh_frac 0.25
  --blend_deadzone 0.15
)

# Config A: current baseline (lead=10, lag=5)
# Config B: moderate increase (lead=25, lag=20)
# Config C: aggressive increase (lead=40, lag=40)
declare -A LEAD=( [A]=10 [B]=25 [C]=40 )
declare -A LAG=(  [A]=5  [B]=20 [C]=40 )

mkdir -p "$OUT"

for CFG in A B C; do
  LEAD_V=${LEAD[$CFG]}
  LAG_V=${LAG[$CFG]}
  TAG="cfg${CFG}_lead${LEAD_V}_lag${LAG_V}"
  ROOT="${OUT}/${TAG}"
  LOG="${OUT}/${TAG}.log"

  echo ""
  echo "========================================================"
  echo "  CONFIG $CFG: lead=$LEAD_V, lag=$LAG_V"
  echo "========================================================"

  for TASK in "${TASKS[@]}"; do
    echo "--- Task: $TASK ---"
    $PY A_projector_check_task.py \
      "${COMMON[@]}" \
      --gripper_lead "$LEAD_V" \
      --gripper_lag "$LAG_V" \
      --root_dir "$ROOT" \
      --task "$TASK" \
      --tag "$TAG" 2>&1
    echo ""
  done | tee -a "$LOG"

  echo "--- Config $CFG done ---"
  echo ""
done

echo ""
echo "ALL DONE. Results in $OUT/"
