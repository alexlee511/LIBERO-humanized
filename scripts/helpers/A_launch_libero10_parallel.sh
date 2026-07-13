#!/usr/bin/env bash
# Launch all 10 libero_10 tasks in parallel (one per process).
# Each task runs: A_humanized_libero_suite.py --task TASK --steps pipeline
# After all finish, runs: --steps aggregate
#
# Usage:
#   bash A_launch_libero10_parallel.sh        # launch all
#   bash A_launch_libero10_parallel.sh --agg  # run aggregate only

set -e
cd "$(dirname "$0")/.."

PYTHON="/home/vsp1323/miniconda3/envs/lerobot/bin/python"
SUITE="libero_10"
SUITE_ROOT="libero_10_humanized"
LOG_DIR="${SUITE_ROOT}/task_logs"
mkdir -p "$LOG_DIR"

TASKS=(
  "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it"
  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it"
  "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove"
  "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket"
  "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"
  "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket"
  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate"
  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"
  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy"
)

SHORT_NAMES=(
  "KITCHEN3_stove_moka"
  "KITCHEN4_bowl_drawer"
  "KITCHEN6_mug_microwave"
  "KITCHEN8_both_moka"
  "LIVING1_soup_cheese"
  "LIVING2_soup_tomato"
  "LIVING2_cheese_butter"
  "LIVING5_mugs_plates"
  "LIVING6_mug_choco"
  "STUDY1_book_caddy"
)

if [[ "$1" == "--agg" ]]; then
  echo "Running suite-level aggregate only..."
  $PYTHON A_humanized_libero_suite.py --suite $SUITE --steps aggregate --task all \
    --suite_root "$SUITE_ROOT" 2>&1 | tee "${SUITE_ROOT}/aggregate_log.txt"
  echo "Done. Check ${SUITE_ROOT}/aggregate/"
  exit 0
fi

echo "═══════════════════════════════════════════════════════════"
echo "  Launching ${#TASKS[@]} libero_10 tasks in parallel"
echo "  Suite root: $SUITE_ROOT"
echo "  Log dir:    $LOG_DIR"
echo "═══════════════════════════════════════════════════════════"

PIDS=()
for i in "${!TASKS[@]}"; do
  TASK="${TASKS[$i]}"
  SHORT="${SHORT_NAMES[$i]}"
  LOG="${LOG_DIR}/${SHORT}.log"
  echo "[$(( i + 1 ))/${#TASKS[@]}] Launching: $SHORT → $LOG"

  $PYTHON A_humanized_libero_suite.py \
    --suite $SUITE \
    --task "$TASK" \
    --steps pipeline \
    --batch_steps pipeline aggregate \
    --pipeline_steps preprocess replay sim_view eval \
    --suite_root "$SUITE_ROOT" \
    > "$LOG" 2>&1 &
  PIDS+=($!)
done

echo ""
echo "All ${#TASKS[@]} tasks launched. PIDs: ${PIDS[*]}"
echo "Waiting for all to finish..."
echo ""

FAIL_COUNT=0
for i in "${!PIDS[@]}"; do
  PID="${PIDS[$i]}"
  SHORT="${SHORT_NAMES[$i]}"
  if wait "$PID"; then
    echo "[OK]   $SHORT (PID $PID)"
  else
    echo "[FAIL] $SHORT (PID $PID, exit=$?)"
    FAIL_COUNT=$(( FAIL_COUNT + 1 ))
  fi
done

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  All tasks complete. Failures: $FAIL_COUNT/${#TASKS[@]}"
echo "═══════════════════════════════════════════════════════════"

echo ""
echo "Running suite-level aggregate..."
$PYTHON A_humanized_libero_suite.py --suite $SUITE --steps aggregate --task all \
  --suite_root "$SUITE_ROOT" 2>&1 | tee "${SUITE_ROOT}/aggregate_log.txt"

echo ""
echo "Done! Results in: $SUITE_ROOT/aggregate/"
