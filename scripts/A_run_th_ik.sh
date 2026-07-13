#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════
#  A_run_th_ik.sh
# ═══════════════════════════════════════════════════════════════
#  Canonical single-suite launcher for the current TH-IK (ours)
#  method: preprocessor_version=19 + projector=27.
#
#  Wraps:
#    python A_humanized_libero_suite.py \
#      --suite <SUITE> \
#      --preprocessor_version 19 \
#      --projector 27 \
#      --replay_mode both \
#      --collect_obs \
#      --no_save_views \
#      --no_original_sim_npz \
#      --max_reprocess_cycles 1 \
#      --max_replay_retries 3 \
#      --parallel 10
#
#  Usage:
#    bash A_run_th_ik.sh [SUITE] [EXTRA ARGS...]
#
#  Examples:
#    bash A_run_th_ik.sh                       # SUITE=libero_10 (default)
#    bash A_run_th_ik.sh libero_object
#    bash A_run_th_ik.sh libero_10 --parallel 20 --max_replay_retries 5
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

SUITE="${1:-libero_10}"
shift || true

PYTHON="${PYTHON:-/home/vsp1323/miniconda3/envs/lerobot/bin/python}"

CMD=(
  "$PYTHON" A_humanized_libero_suite.py
  --suite "$SUITE"
  --preprocessor_version 19
  --projector 27
  --replay_mode both
  --collect_obs
  --no_save_views
  --no_original_sim_npz
  --max_reprocess_cycles 1
  --max_replay_retries 3
  --parallel 10
  "$@"
)

echo "  \$ ${CMD[*]}"
echo ""
"${CMD[@]}"
