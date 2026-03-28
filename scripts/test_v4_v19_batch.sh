#!/bin/bash
# Batch test v4+v19 on selected STUDY_SCENE1 demos
# Tests: 4 failing demos (01,07,09,14) + 2 passing demos (02,05) for regression check
set -e
PYTHON=/home/vsp1323/miniconda3/envs/lerobot/bin/python
HDF5="../libero/datasets/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_demo.hdf5"
BASE="test_v4_v19/STUDY1"

DEMOS=(1 7 9 14 2 5)

for IDX in "${DEMOS[@]}"; do
    TAG=$(printf "demo_%02d" $IDX)
    echo ""
    echo "================================================================"
    echo "  Processing $TAG (demo_idx=$IDX)"
    echo "================================================================"
    
    HDIR="$BASE/humanized_demo/$TAG"
    EDIR="$BASE/eval/$TAG"
    mkdir -p "$HDIR" "$EDIR"
    
    # Step 1: Preprocess
    echo "[1/3] Preprocessing..."
    $PYTHON A_preprocess_human_demo_4.py \
        --hdf5 "$HDF5" --suite libero_10 --demo_idx $IDX --projector 19 \
        --out_dir "$HDIR" --out_name humanized 2>&1 | grep -E "\[(Phase|Smooth|OK|Info)\]|TCP|Ori err|expanded" | tail -10
    
    # Step 2: Replay
    echo "[2/3] Replaying..."
    $PYTHON A_libero_joint_replay.py \
        --hdf5 "$HDF5" --suite libero_10 --demo_idx $IDX \
        --control_freq 20 --speed 1.0 \
        --humanized_npz "$HDIR/humanized.npz" \
        --out_video "$BASE/video/${TAG}_replay.mp4" \
        --out_success_dir "$HDIR" \
        --collect_obs --no_save_views 2>&1 | grep -E "Success|FAIL|TASK|saved" | head -5
    
    # Step 3: Evaluate
    echo "[3/3] Evaluating..."
    $PYTHON A_human_likeness_evaluate.py \
        --npz "$HDIR/humanized.npz" \
        --sim_npz "$HDIR/humanized_sim.npz" \
        --suite libero_10 --control_freq 20 \
        --out_dir "$EDIR" 2>&1 | grep -E "UNIFIED|noMJE|TASK SUCCESS|TASK FAIL" | head -5
    
    echo "  Done: $TAG"
done

# Summary
echo ""
echo "================================================================"
echo "  SUMMARY"
echo "================================================================"
for IDX in "${DEMOS[@]}"; do
    TAG=$(printf "demo_%02d" $IDX)
    HDIR="$BASE/humanized_demo/$TAG"
    EDIR="$BASE/eval/$TAG"
    
    # Get success
    SUCC_FILE="$HDIR/success_demo_$IDX.txt"
    SUCC="?"
    if [ -f "$SUCC_FILE" ]; then
        SUCC=$(grep "^task_success=" "$SUCC_FILE" | head -1 | cut -d= -f2)
    fi
    
    # Get unified score from sim comparison
    COMP_FILE="$EDIR/compare_sim/comparison_summary.txt"
    UNIFIED="?"
    NOMJE="?"
    if [ -f "$COMP_FILE" ]; then
        UNIFIED=$(grep "UNIFIED" "$COMP_FILE" | head -1 | awk '{for(i=1;i<=NF;i++) if($i ~ /^0\./) {print $i; exit}}')
        NOMJE=$(grep "noMJE" "$COMP_FILE" | head -1 | awk '{for(i=1;i<=NF;i++) if($i ~ /^0\./) {print $i; exit}}')
    fi
    
    printf "  %s: success=%-5s  UNIFIED_sim=%-7s  noMJE_sim=%-7s\n" "$TAG" "$SUCC" "$UNIFIED" "$NOMJE"
done
echo ""
