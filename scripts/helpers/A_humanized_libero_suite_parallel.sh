#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
#  A_humanized_libero_suite_parallel.sh
# ═══════════════════════════════════════════════════════════════
#  Run A_run_batch_demo.py for every task in a LIBERO suite
#  in parallel (up to MAX_PARALLEL at a time), then aggregate
#  with A_humanized_libero_suite.py --steps aggregate.
#
#  For libero_10 / libero_spatial / libero_goal / libero_object
#  there are 10 tasks → 10 parallel jobs (one per task).
#
#  For libero_90 there are 90 tasks → 10 parallel slots running
#  9 rounds (each slot picks the next available task).
#
#  Usage:
#    bash A_humanized_libero_suite_parallel.sh \
#        --suite libero_object \
#        --datasets_dir /path/to/datasets/libero_object \
#        --suite_root /path/to/output/libero_object_humanized \
#        [--projector 27] \
#        [--preprocessor_version 19] \
#        [--pipeline_steps preprocess replay eval] \
#        [--batch_steps pipeline aggregate] \
#        [--replay_mode both] \
#        [--num_demos 50] \
#        [--max_parallel 10] \
#        [--max_replay_retries 3] \
#        [--max_reprocess_cycles 3] \
#        [--preprocess_args "..."] \
#        [--no_save_views] \
#        [--save_views agentview eye_in_hand] \
#        [--no_collect_obs] \
#        [--start N] [--end N]
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

# ── Defaults ──
SUITE=""
DATASETS_DIR=""
SUITE_ROOT=""
PROJECTOR="27"
PREPROCESSOR_VERSION="19"
PIPELINE_STEPS="preprocess replay eval"
BATCH_STEPS="pipeline aggregate"
REPLAY_MODE="both"
NUM_DEMOS="50"
MAX_PARALLEL="10"
MAX_REPLAY_RETRIES="3"
MAX_REPROCESS_CYCLES="3"
PREPROCESS_ARGS=""
SAVE_VIEWS="agentview eye_in_hand"
NO_SAVE_VIEWS=""
NO_COLLECT_OBS=""
DEMO_START=""
DEMO_END=""
MAX_SLEEP=120

# ── Parse arguments ──
while [[ $# -gt 0 ]]; do
    case "$1" in
        --suite)            SUITE="$2"; shift 2 ;;
        --datasets_dir)     DATASETS_DIR="$2"; shift 2 ;;
        --suite_root)       SUITE_ROOT="$2"; shift 2 ;;
        --projector)        PROJECTOR="$2"; shift 2 ;;
        --preprocessor_version) PREPROCESSOR_VERSION="$2"; shift 2 ;;
        --pipeline_steps)
            shift; PIPELINE_STEPS=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                PIPELINE_STEPS="${PIPELINE_STEPS:+$PIPELINE_STEPS }$1"; shift
            done ;;
        --batch_steps)
            shift; BATCH_STEPS=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                BATCH_STEPS="${BATCH_STEPS:+$BATCH_STEPS }$1"; shift
            done ;;
        --replay_mode)      REPLAY_MODE="$2"; shift 2 ;;
        --num_demos)        NUM_DEMOS="$2"; shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2"; shift 2 ;;
        --max_replay_retries)  MAX_REPLAY_RETRIES="$2"; shift 2 ;;
        --max_reprocess_cycles) MAX_REPROCESS_CYCLES="$2"; shift 2 ;;
        --preprocess_args)  PREPROCESS_ARGS="$2"; shift 2 ;;
        --save_views)
            shift; SAVE_VIEWS=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                SAVE_VIEWS="${SAVE_VIEWS:+$SAVE_VIEWS }$1"; shift
            done ;;
        --no_save_views)    NO_SAVE_VIEWS="1"; shift ;;
        --no_collect_obs)   NO_COLLECT_OBS="1"; shift ;;
        --start)            DEMO_START="$2"; shift 2 ;;
        --end)              DEMO_END="$2"; shift 2 ;;
        *) echo "[ERROR] Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Validate required args ──
if [[ -z "$SUITE" ]]; then
    echo "[ERROR] --suite is required (e.g. libero_10, libero_object, libero_90)"
    exit 1
fi
if [[ -z "$DATASETS_DIR" ]]; then
    echo "[ERROR] --datasets_dir is required (path to HDF5 folder)"
    exit 1
fi
if [[ -z "$SUITE_ROOT" ]]; then
    echo "[ERROR] --suite_root is required (output directory)"
    exit 1
fi

SCRIPTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"

# datasets_dir for the shell = direct path to HDF5s (e.g. .../libero_object)
# A_humanized_libero_suite.py expects the *parent* (e.g. .../datasets/)
# because it does os.path.join(datasets_dir, suite).
DATASETS_PARENT_DIR="$(dirname "$DATASETS_DIR")"

mkdir -p "$SUITE_ROOT"

# ═══════════════════════════════════════════════════════════════
#  Discover task HDF5 files
# ═══════════════════════════════════════════════════════════════
mapfile -t HDF5_LIST < <(ls -1 "$DATASETS_DIR"/*_demo.hdf5 2>/dev/null | sort)
N_TASKS=${#HDF5_LIST[@]}

if [[ $N_TASKS -eq 0 ]]; then
    echo "[ERROR] No *_demo.hdf5 files found in $DATASETS_DIR"
    exit 1
fi

echo "═══════════════════════════════════════════════════════════"
echo "  Parallel Suite Processing"
echo "  Suite        : $SUITE"
echo "  Datasets dir : $DATASETS_DIR"
echo "  Suite root   : $SUITE_ROOT"
echo "  Tasks        : $N_TASKS"
echo "  Max parallel : $MAX_PARALLEL"
echo "  Projector    : ${PROJECTOR:-default}"
echo "  Preprocessor : v${PREPROCESSOR_VERSION}"
echo "  Pipeline     : $PIPELINE_STEPS"
echo "  Batch steps  : $BATCH_STEPS"
echo "  Num demos    : $NUM_DEMOS"
echo "═══════════════════════════════════════════════════════════"
for i in "${!HDF5_LIST[@]}"; do
    BASENAME="$(basename "${HDF5_LIST[$i]}" _demo.hdf5)"
    printf "  [%2d] %s\n" "$((i+1))" "$BASENAME"
done
echo ""

# ═══════════════════════════════════════════════════════════════
#  Helper: infer task name from HDF5 path
# ═══════════════════════════════════════════════════════════════
infer_task_name() {
    local base
    base="$(basename "$1")"
    base="${base%_demo.hdf5}"
    echo "$base"
}

# ═══════════════════════════════════════════════════════════════
#  Helper: get task root directory
# ═══════════════════════════════════════════════════════════════
get_task_root() {
    local task_name="$1"
    echo "${SUITE_ROOT}/${task_name}_demo"
}

# ═══════════════════════════════════════════════════════════════
#  Run a single task (A_run_batch_demo.py)
#  Args: $1 = HDF5 path, $2 = task index (1-based)
# ═══════════════════════════════════════════════════════════════
run_single_task() {
    local hdf5="$1"
    local task_idx="$2"
    local task_name
    task_name="$(infer_task_name "$hdf5")"
    local task_root
    task_root="$(get_task_root "$task_name")"
    local log_file="${SUITE_ROOT}/${task_name}_parallel.log"

    local cmd=("$PYTHON" "$SCRIPTS_DIR/A_run_batch_demo.py"
        --hdf5 "$hdf5"
        --suite "$SUITE"
        --root_dir "$task_root"
        --num_demos "$NUM_DEMOS"
        --replay_mode "$REPLAY_MODE"
        --steps $BATCH_STEPS
        --pipeline_steps $PIPELINE_STEPS
        --max_replay_retries "$MAX_REPLAY_RETRIES"
        --max_reprocess_cycles "$MAX_REPROCESS_CYCLES"
        --preprocessor_version "$PREPROCESSOR_VERSION"
    )

    if [[ -n "$PROJECTOR" ]]; then
        cmd+=(--projector "$PROJECTOR")
    fi
    if [[ -n "$NO_SAVE_VIEWS" ]]; then
        cmd+=(--no_save_views)
    elif [[ -n "$SAVE_VIEWS" ]]; then
        cmd+=(--save_views $SAVE_VIEWS)
    fi
    if [[ -n "$NO_COLLECT_OBS" ]]; then
        cmd+=(--no_collect_obs)
    fi
    if [[ -n "$DEMO_START" ]]; then
        cmd+=(--start "$DEMO_START")
    fi
    if [[ -n "$DEMO_END" ]]; then
        cmd+=(--end "$DEMO_END")
    fi
    if [[ -n "$PREPROCESS_ARGS" ]]; then
        cmd+=(--preprocess_args "$PREPROCESS_ARGS")
    fi

    echo "[TASK $task_idx/$N_TASKS] START  $task_name  (log: $log_file)"

    local t0
    t0=$(date +%s)

    # Run with unbuffered output, redirect to log
    # Use || to prevent set -e from killing the background subshell on failure
    local rc=0
    PYTHONUNBUFFERED=1 "${cmd[@]}" > "$log_file" 2>&1 || rc=$?

    local t1
    t1=$(date +%s)
    local elapsed=$(( t1 - t0 ))
    local mins=$(( elapsed / 60 ))
    local secs=$(( elapsed % 60 ))

    if [[ $rc -eq 0 ]]; then
        echo "[TASK $task_idx/$N_TASKS] DONE   $task_name  (${mins}m${secs}s)  ✓"
    else
        echo "[TASK $task_idx/$N_TASKS] FAIL   $task_name  (${mins}m${secs}s, exit=$rc)  ✗"
    fi

    return $rc
}

# ═══════════════════════════════════════════════════════════════
#  PHASE 1: Run all tasks in parallel with MAX_PARALLEL slots
# ═══════════════════════════════════════════════════════════════
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  PHASE 1: Running $N_TASKS tasks ($MAX_PARALLEL parallel)"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "═══════════════════════════════════════════════════════════"
echo ""

PHASE1_START=$(date +%s)

# Track background PIDs and their task indices
declare -A PID_TO_TASK   # pid -> "idx:task_name"
declare -a TASK_STATUS   # 0=pending, 1=running, 2=done-ok, 3=done-fail
for ((i=0; i<N_TASKS; i++)); do
    TASK_STATUS[$i]=0
done

RUNNING=0        # count of currently running jobs
NEXT_TASK=0      # index of next task to launch
COMPLETED=0
FAILED=0

# Function: launch a task if slot available and tasks remain
launch_next() {
    while [[ $RUNNING -lt $MAX_PARALLEL && $NEXT_TASK -lt $N_TASKS ]]; do
        local idx=$NEXT_TASK
        NEXT_TASK=$((NEXT_TASK + 1))
        local hdf5="${HDF5_LIST[$idx]}"

        TASK_STATUS[$idx]=1
        run_single_task "$hdf5" "$((idx+1))" &
        local pid=$!
        local tname
        tname="$(infer_task_name "$hdf5")"
        PID_TO_TASK[$pid]="${idx}:${tname}"
        RUNNING=$((RUNNING + 1))
    done
}

# Function: print progress bar
print_progress() {
    local done_ok=0 done_fail=0 running=0 pending=0
    for ((i=0; i<N_TASKS; i++)); do
        case ${TASK_STATUS[$i]} in
            0) pending=$((pending+1)) ;;
            1) running=$((running+1)) ;;
            2) done_ok=$((done_ok+1)) ;;
            3) done_fail=$((done_fail+1)) ;;
        esac
    done
    local total_done=$((done_ok + done_fail))
    local pct=0
    if [[ $N_TASKS -gt 0 ]]; then
        pct=$((total_done * 100 / N_TASKS))
    fi
    echo "────────────────────────────────────────────────────────"
    printf "  Progress: %d/%d (%d%%)  |  ✓ %d  ✗ %d  ⏳ %d  ⏸ %d\n" \
        "$total_done" "$N_TASKS" "$pct" "$done_ok" "$done_fail" "$running" "$pending"
    echo "────────────────────────────────────────────────────────"
}

# Launch initial batch
launch_next

# Wait loop: reap finished jobs, launch new ones
while [[ $RUNNING -gt 0 ]]; do
    # Wait for any child to finish
    wait -n 2>/dev/null || true

    # Check which PIDs are done
    for pid in "${!PID_TO_TASK[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            # Process finished — get exit code (|| prevents set -e from killing us)
            local_rc=0
            wait "$pid" 2>/dev/null || local_rc=$?
            IFS=':' read -r idx tname <<< "${PID_TO_TASK[$pid]}"
            unset "PID_TO_TASK[$pid]"
            RUNNING=$((RUNNING - 1))

            if [[ $local_rc -eq 0 ]]; then
                TASK_STATUS[$idx]=2
                COMPLETED=$((COMPLETED + 1))
            else
                TASK_STATUS[$idx]=3
                FAILED=$((FAILED + 1))
            fi

            print_progress

            # Launch next task(s) to fill the slot
            launch_next
        fi
    done

    # Brief sleep to avoid busy-waiting (well under 120s)
    if [[ $RUNNING -gt 0 ]]; then
        sleep 5
    fi
done

PHASE1_END=$(date +%s)
PHASE1_ELAPSED=$(( PHASE1_END - PHASE1_START ))
PHASE1_MINS=$(( PHASE1_ELAPSED / 60 ))
PHASE1_SECS=$(( PHASE1_ELAPSED % 60 ))

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  PHASE 1 COMPLETE"
echo "  Total: $N_TASKS tasks  |  ✓ $COMPLETED  ✗ $FAILED"
echo "  Time: ${PHASE1_MINS}m${PHASE1_SECS}s"
echo "  Finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "═══════════════════════════════════════════════════════════"

# ═══════════════════════════════════════════════════════════════
#  PHASE 2: Suite-level aggregation
# ═══════════════════════════════════════════════════════════════
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  PHASE 2: Suite-level aggregation"
echo "═══════════════════════════════════════════════════════════"
echo ""

AGG_CMD=("$PYTHON" "$SCRIPTS_DIR/A_humanized_libero_suite.py"
    --suite "$SUITE"
    --datasets_dir "$DATASETS_PARENT_DIR"
    --suite_root "$SUITE_ROOT"
    --num_demos "$NUM_DEMOS"
    --steps aggregate
    --pipeline_steps $PIPELINE_STEPS
    --preprocessor_version "$PREPROCESSOR_VERSION"
)

if [[ -n "$PROJECTOR" ]]; then
    AGG_CMD+=(--projector "$PROJECTOR")
fi

echo "  \$ ${AGG_CMD[*]}"
echo ""

AGG_RC=0
PYTHONUNBUFFERED=1 "${AGG_CMD[@]}" || AGG_RC=$?

if [[ $AGG_RC -eq 0 ]]; then
    echo ""
    echo "[OK] Suite aggregation complete."
else
    echo ""
    echo "[FAIL] Suite aggregation failed (exit=$AGG_RC)."
fi

# ═══════════════════════════════════════════════════════════════
#  Final summary
# ═══════════════════════════════════════════════════════════════
TOTAL_END=$(date +%s)
TOTAL_ELAPSED=$(( TOTAL_END - PHASE1_START ))
TOTAL_MINS=$(( TOTAL_ELAPSED / 60 ))
TOTAL_SECS=$(( TOTAL_ELAPSED % 60 ))

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ALL DONE"
echo "  Suite        : $SUITE"
echo "  Tasks        : $N_TASKS  (✓ $COMPLETED  ✗ $FAILED)"
echo "  Total time   : ${TOTAL_MINS}m${TOTAL_SECS}s"
echo "  Suite root   : $SUITE_ROOT"
echo "  Aggregate    : ${SUITE_ROOT}/aggregate/"
echo "═══════════════════════════════════════════════════════════"

# Per-task status summary
echo ""
echo "  Per-task status:"
for ((i=0; i<N_TASKS; i++)); do
    local_tname="$(infer_task_name "${HDF5_LIST[$i]}")"
    case ${TASK_STATUS[$i]} in
        2) printf "    [%2d] ✓ %s\n" "$((i+1))" "$local_tname" ;;
        3) printf "    [%2d] ✗ %s\n" "$((i+1))" "$local_tname" ;;
        *) printf "    [%2d] ? %s\n" "$((i+1))" "$local_tname" ;;
    esac
done
echo ""

exit $FAILED
