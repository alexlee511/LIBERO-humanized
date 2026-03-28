#!/bin/bash
# Run all libero_10 then libero_object tasks with best parameters (parallel)
# Usage: bash A_run_all_best_test.sh

PYTHON=/home/vsp1323/miniconda3/envs/lerobot/bin/python
DIR=/home/vsp1323/alex/LIBERO/scripts
cd "$DIR"

COMMON="--projector 17 --demo_idx 0 --steps preprocess replay eval --replay_mode both \
--w_ori 0.0 --approach_ori_boost 8.0 --approach_elbow_damp 0.8 \
--ori_weight 1.0 --ori_weight_antijerk 0.5 \
--speed_thresh_frac 0.25 --gripper_lead 10 --gripper_lag 5 \
--blend_deadzone 0.3 --tail_fraction 0.05 --tail_blend_max 0.7 \
--tag best_all"

LOGDIR=/tmp/best_all_logs
rm -rf "$LOGDIR"
mkdir -p "$LOGDIR"

# ------------- helper: run one task ----------------
run_task() {
  local suite=$1 task=$2
  local log="$LOGDIR/${suite}__${task}.log"
  $PYTHON A_projector_check_task.py --suite "$suite" --task "$task" $COMMON \
    > "$log" 2>&1
  # write a one-line result file
  local res=$(grep "Result:" "$log" 2>/dev/null | tail -1)
  echo "${suite}|${task}|${res}" > "$LOGDIR/${suite}__${task}.done"
}

# ------------- helper: monitor until all done ------
monitor() {
  local suite=$1 total=$2
  while true; do
    sleep 30
    local done_count=$(ls "$LOGDIR"/${suite}__*.done 2>/dev/null | wc -l)
    echo ""
    echo "┌─── [$(date +%H:%M:%S)] $suite: $done_count/$total done ───"
    # Show EVERY process: done ones show result, running ones show last log line
    for f in "$LOGDIR"/${suite}__*.log; do
      [ -f "$f" ] || continue
      local tname=$(basename "$f" .log | sed "s/^${suite}__//")
      local short=${tname:0:50}
      if [ -f "${f%.log}.done" ]; then
        local dline=$(cat "${f%.log}.done")
        local hum="?"
        echo "$dline" | grep -q "human=✓" && hum="✓"
        echo "$dline" | grep -q "human=✗" && hum="✗"
        local uni=$(echo "$dline" | grep -oP 'unified=\K[0-9.]+' || echo "?")
        local orig=$(echo "$dline" | grep -oP '\(orig: \K[0-9.]+' || echo "?")
        printf "│ %-2s %-52s uni=%-6s (demo=%-6s)\n" "$hum" "$short" "$uni" "$orig"
      else
        local last=$(tail -1 "$f" 2>/dev/null | cut -c1-70)
        printf "│ ⏳ %-52s %s\n" "$short" "$last"
      fi
    done
    echo "└───"
    if [ "$done_count" -ge "$total" ]; then
      break
    fi
  done
}

# ------------- collect results ----------------------
collect() {
  local suite=$1
  echo ""
  echo "════════════════════════════════════════════════════════════════════════════"
  echo "  RESULTS: $suite"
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

# =============== LIBERO_10 (10 parallel) ============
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

echo "=== [$(date +%H:%M:%S)] Launching 10 libero_10 tasks in parallel ==="
PIDS=()
for T in "${LIBERO10[@]}"; do
  run_task libero_10 "$T" &
  PIDS+=($!)
done

monitor libero_10 10 &
MON_PID=$!

for P in "${PIDS[@]}"; do wait "$P" 2>/dev/null; done
kill $MON_PID 2>/dev/null; wait $MON_PID 2>/dev/null
collect libero_10

# =============== LIBERO_OBJECT (10 parallel) ========
OBJECT=(
  pick_up_the_alphabet_soup_and_place_it_in_the_basket
  pick_up_the_bbq_sauce_and_place_it_in_the_basket
  pick_up_the_butter_and_place_it_in_the_basket
  pick_up_the_chocolate_pudding_and_place_it_in_the_basket
  pick_up_the_cream_cheese_and_place_it_in_the_basket
  pick_up_the_ketchup_and_place_it_in_the_basket
  pick_up_the_milk_and_place_it_in_the_basket
  pick_up_the_orange_juice_and_place_it_in_the_basket
  pick_up_the_salad_dressing_and_place_it_in_the_basket
  pick_up_the_tomato_sauce_and_place_it_in_the_basket
)

echo ""
echo "=== [$(date +%H:%M:%S)] Launching 10 libero_object tasks in parallel ==="
PIDS=()
for T in "${OBJECT[@]}"; do
  run_task libero_object "$T" &
  PIDS+=($!)
done

monitor libero_object 10 &
MON_PID=$!

for P in "${PIDS[@]}"; do wait "$P" 2>/dev/null; done
kill $MON_PID 2>/dev/null; wait $MON_PID 2>/dev/null
collect libero_object

echo ""
echo "=== ALL DONE $(date +%H:%M:%S) ==="
