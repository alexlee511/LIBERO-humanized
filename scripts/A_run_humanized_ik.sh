#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
#  A_run_humanized_ik.sh
# ═══════════════════════════════════════════════════════════════
#  Single entry point for all five compared humanization methods
#  and the three TH-IK ablations. Selects --preprocessor_version /
#  --projector (and, for ablations, --phase_detect / --control_smooth)
#  automatically based on --method.
#
#  Methods:
#    original   -> A_original_libero_suite.py (no humanization)
#    pure-ik    -> preprocessor_version=base, projector=23
#    liu-ik     -> preprocessor_version=base, projector=21
#    hrr-ik     -> preprocessor_version=base, projector=22
#    th-ik      -> preprocessor_version=19,   projector=27   (ours)
#    ablation   -> preprocessor_version=20, projector=27 or 28,
#                  plus --phase_detect / --control_smooth depending
#                  on --ablation
#
#  Usage:
#    bash A_run_humanized_ik.sh --method <method> --suite <suite> [options...] [-- extra args]
#
#  Options:
#    --method {original,pure-ik,liu-ik,hrr-ik,th-ik,ablation}   (required)
#    --suite  {libero_10,libero_90,libero_goal,libero_object,libero_spatial}  (required)
#
#  Ablation-only options (require --method ablation):
#    --ablation {critical-signal,controller-tracking,slsqp}     (required for --method ablation)
#    --phase-detect "gripper object articulation"   (subset, only used when --ablation critical-signal;
#                                                     default: all three)
#    --control-smooth "cap smooth"                  (subset, only used when --ablation controller-tracking;
#                                                     default: both; pass "none" to disable both)
#
#  Two levels of pass-through — args given to THIS script really do reach
#  the preprocessor/projector, not just A_humanized_libero_suite.py:
#
#    1. Anything after a literal "--", or any unrecognized flag, is
#       forwarded as-is to A_humanized_libero_suite.py itself (e.g.
#       --parallel, --collect_obs, --max_replay_retries, --replay_mode —
#       suite-level flags, listed in `python A_humanized_libero_suite.py --help`).
#
#    2. --preprocess-args "..." goes one level deeper: the quoted string is
#       forwarded to A_humanized_libero_suite.py's own --preprocess_args,
#       which appends it verbatim to the actual per-frame preprocessor/
#       projector subprocess call (A_preprocess_human_demo_19.py /
#       _20.py, which forwards projector-specific flags to
#       A_elbow_projector_27.py / _28.py). This is how you reach
#       projector/preprocessor-internal parameters that this script has
#       no dedicated flag for — e.g. Soechting/temporal/posture weights,
#       the Hill-function orientation-hardening parameters, jerk-smoothing
#       settings. Run `python A_preprocess_human_demo_19.py --help` (or
#       _20.py) to see everything that can go inside this string.
#       If both --ablation (critical-signal/controller-tracking) and
#       --preprocess-args are given, both are forwarded together — this
#       script's own --phase_detect/--control_smooth injection composes
#       with your extra string rather than overriding it.
#
#  Examples:
#    bash A_run_humanized_ik.sh --method th-ik   --suite libero_10
#    bash A_run_humanized_ik.sh --method pure-ik --suite libero_object -- --parallel 20
#    bash A_run_humanized_ik.sh --method th-ik --suite libero_10 \
#        --preprocess-args "--w_temporal 40 --jerk_sigma 2.0"
#    bash A_run_humanized_ik.sh --method ablation --suite libero_10 \
#        --ablation critical-signal --phase-detect "gripper object"
#    bash A_run_humanized_ik.sh --method ablation --suite libero_10 \
#        --ablation controller-tracking --control-smooth "cap"
#    bash A_run_humanized_ik.sh --method ablation --suite libero_10 --ablation slsqp
#    bash A_run_humanized_ik.sh --method original --suite libero_10
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-/home/vsp1323/miniconda3/envs/lerobot/bin/python}"

METHOD=""
SUITE=""
ABLATION=""
PHASE_DETECT="gripper object articulation"
CONTROL_SMOOTH="cap smooth"
PREPROCESS_ARGS=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --method)           METHOD="$2"; shift 2 ;;
        --suite)            SUITE="$2"; shift 2 ;;
        --ablation)         ABLATION="$2"; shift 2 ;;
        --phase-detect)     PHASE_DETECT="$2"; shift 2 ;;
        --control-smooth)   CONTROL_SMOOTH="$2"; shift 2 ;;
        --preprocess-args)  PREPROCESS_ARGS="$2"; shift 2 ;;
        --)                 shift; EXTRA_ARGS+=("$@"); break ;;
        *)                  EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$METHOD" ]]; then
    echo "[ERROR] --method is required (original|pure-ik|liu-ik|hrr-ik|th-ik|ablation)"
    exit 1
fi
if [[ -z "$SUITE" ]]; then
    echo "[ERROR] --suite is required (libero_10|libero_90|libero_goal|libero_object|libero_spatial)"
    exit 1
fi

# ── original: separate script, no preprocessor/projector ──
if [[ "$METHOD" == "original" ]]; then
    CMD=("$PYTHON" A_original_libero_suite.py --suite "$SUITE" "${EXTRA_ARGS[@]}")
    echo "  \$ ${CMD[*]}"
    echo ""
    exec "${CMD[@]}"
fi

# ── the other four (three baselines + ours) and ablation share A_humanized_libero_suite.py ──
PREPROCESSOR_VERSION=""
PROJECTOR=""
PASSTHROUGH_ARGS=()

case "$METHOD" in
    pure-ik)
        PREPROCESSOR_VERSION="base"; PROJECTOR="23" ;;
    liu-ik)
        PREPROCESSOR_VERSION="base"; PROJECTOR="21" ;;
    hrr-ik)
        PREPROCESSOR_VERSION="base"; PROJECTOR="22" ;;
    th-ik)
        PREPROCESSOR_VERSION="19"; PROJECTOR="27" ;;
    ablation)
        PREPROCESSOR_VERSION="20"
        case "$ABLATION" in
            critical-signal)
                PROJECTOR="27"
                PASSTHROUGH_ARGS+=(--phase_detect $PHASE_DETECT)
                ;;
            controller-tracking)
                PROJECTOR="27"
                if [[ "$CONTROL_SMOOTH" == "none" ]]; then
                    PASSTHROUGH_ARGS+=(--no_control_smooth)
                else
                    PASSTHROUGH_ARGS+=(--control_smooth $CONTROL_SMOOTH)
                fi
                ;;
            slsqp)
                PROJECTOR="28"
                ;;
            *)
                echo "[ERROR] --method ablation requires --ablation {critical-signal,controller-tracking,slsqp}, got: '$ABLATION'"
                exit 1
                ;;
        esac
        ;;
    *)
        echo "[ERROR] Unknown --method '$METHOD' (expected: original|pure-ik|liu-ik|hrr-ik|th-ik|ablation)"
        exit 1
        ;;
esac

if [[ -n "$PREPROCESS_ARGS" ]]; then
    PASSTHROUGH_ARGS+=(--preprocess_args="$PREPROCESS_ARGS")
fi

CMD=(
    "$PYTHON" A_humanized_libero_suite.py
    --suite "$SUITE"
    --preprocessor_version "$PREPROCESSOR_VERSION"
    --projector "$PROJECTOR"
    "${PASSTHROUGH_ARGS[@]}"
    "${EXTRA_ARGS[@]}"
)

echo "  \$ ${CMD[*]}"
echo ""
exec "${CMD[@]}"
