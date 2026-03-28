#!/bin/bash
# Run all libero_10 tasks: replay + eval only (kp=500 fix, humanized NPZs from prior runs)
# Usage: bash A_run_kp500_full.sh

PYTHON=/home/vsp1323/miniconda3/envs/lerobot/bin/python
DIR=/home/vsp1323/alex/LIBERO/scripts
cd "$DIR"

# replay eval only — skip preprocess since humanized NPZs already exist
COMMON="--projector 17 --demo_idx 0 --preprocessor 2 --steps replay eval --replay_mode both \
--w_ori 0.0 --approach_ori_boost 8.0 --approach_elbow_damp 0.8 \
--ori_weight 1.0 --ori_weight_antijerk 0.5 \
--speed_thresh_frac 0.25 --gripper_lead 10 --gripper_lag 5 \
--blend_deadzone 0.3 --tail_fraction 0.05 --tail_blend_max 0.7 \
--tag kp500_full"

LOGDIR=/tmp/kp500_full_logs
rm -rf "$LOGDIR"
mkdir -p "$LOGDIR"

run_task() {
  local suite=$1 task=$2
  local log="$LOGDIR/${suite}__${task}.log"
  $PYTHON A_projector_check_task.py --suite "$suite" --task "$task" $COMMON \
    > "$log" 2>&1
  local res=$(grep "Result:" "$log" 2>/dev/null | tail -1)
  echo "${suite}|${task}|${res}" > "$LOGDIR/${suite}__${task}.done"
}

collect() {
  local suite=$1
  echo ""
  echo "════════════════════════════════════════════════════════════════════════════"
  echo "  RESULTS: $suite  (kp=500)"
  echo "════════════════════════════════════════════════════════════════════════════"
  local pass=0 fail=0 total=0 demo_pass=0
  printf "  %-6s %-6s  %-8s %-8s  %s\n" "Hum" "Demo" "Uni_H" "Uni_D" "Task"
  echo "  ──────────────────────────────────────────────────────────────────────"
  for f in $(ls "$LOGDIR"/${suite}__*.done 2>/dev/null | sort); do
    [ -f "$f" ] || continue
    local line=$(cat "$f")
    local tname=$(echo "$line" | cut -d'|' -f2)
    local res=$(echo "$line" | cut -d'|' -f3)
    total=$((total+1))
    local hum="FAIL" dem="FAIL"
    echo "$res" | grep -q "human=✓" && { hum="PASS"; pass=$((pass+1)); }
    echo "$res" | grep -q "demo=✓" && { dem="PASS"; demo_pass=$((demo_pass+1)); }
    local uni=$(echo "$res" | grep -oP 'unified=\K[0-9.]+' || echo "---")
    local orig=$(echo "$res" | grep -oP '\(orig: \K[0-9.]+' || echo "---")
    printf "  %-6s %-6s  %-8s %-8s  %s\n" "$hum" "d:$dem" "$uni" "$orig" "${tname:0:70}"
  done
  echo "  ──────────────────────────────────────────────────────────────────────"
  echo "  Humanized success: $pass/$total   Demo success: $demo_pass/$total"
  echo "════════════════════════════════════════════════════════════════════════════"
}

# =============== LIBERO_10 ============
LIBERO10=(
  KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it
  KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it
  KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it
  KITCHEN_SCENE8_put_both_moka_pots_on_the_stove
  LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket
  LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket
  LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket
  LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate
  LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate
  STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy
)

echo "=== [$(date +%H:%M:%S)] Launching 10 libero_10 tasks (kp=500 fix) ==="
PIDS=()
for T in "${LIBERO10[@]}"; do
  run_task libero_10 "$T" &
  PIDS+=($!)
  echo "  Launched: $T (PID=$!)"
done

# Monitor with 30s intervals
while true; do
  sleep 30
  done_count=$(ls "$LOGDIR"/libero_10__*.done 2>/dev/null | wc -l)
  echo ""
  echo "┌─── [$(date +%H:%M:%S)] libero_10: $done_count/10 done ───"
  for f in "$LOGDIR"/libero_10__*.log; do
    [ -f "$f" ] || continue
    tname=$(basename "$f" .log | sed "s/^libero_10__//")
    short=${tname:0:50}
    if [ -f "${f%.log}.done" ]; then
      dline=$(cat "${f%.log}.done")
      hum="?"
      echo "$dline" | grep -q "human=✓" && hum="✓"
      echo "$dline" | grep -q "human=✗" && hum="✗"
      printf "│ %-2s %s\n" "$hum" "$short"
    else
      last=$(tail -1 "$f" 2>/dev/null | cut -c1-60)
      printf "│ ⏳ %-52s %s\n" "$short" "$last"
    fi
  done
  echo "└───"
  if [ "$done_count" -ge 10 ]; then break; fi
done

for P in "${PIDS[@]}"; do wait "$P" 2>/dev/null; done
collect libero_10

echo ""
echo "=== ALL DONE $(date +%H:%M:%S) ==="
