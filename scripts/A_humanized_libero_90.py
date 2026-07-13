#!/usr/bin/env python3
"""
A_humanized_libero_90.py
════════════════════════════════════════════════════════════════
Suite-specific pipeline for LIBERO-90 humanized demo processing.

Combines parallel execution with full per-demo pipeline + aggregation
(like A_run_batch_demo.py).

30 parallel workers (demo-level parallelism: all task×demo pairs are
flattened into a single job queue).  For each demo:
  1. Preprocess with A_preprocess_human_demo_{version}.py
  2. Replay with A_libero_joint_replay.py (configurable retries)
  3. Evaluate HL with A_human_likeness_evaluate.py
  4. (Optional) original demo replay

After all tasks:
  5. Generate comparison videos for failures
  6. Suite-level aggregation (CSV, summary, success_record)
  7. Save results JSON

Called by A_humanized_libero_suite.py or standalone.

Results -> {suite_root}/
Logs    -> {suite_root}/logs/

Usage:
    python A_humanized_libero_90.py \\
        --suite_root result/libero_90_humanized \\
        --datasets_dir ../libero/datasets/libero_90 \\
        --preprocessor_version 14 --projector 20

    # Only specific tasks
    python A_humanized_libero_90.py --suite_root ... --task KS10a KS1a

    # Only specific demo range
    python A_humanized_libero_90.py --suite_root ... --start 0 --end 10
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# Human-readable method name for a (preprocessor_version, projector) pair,
# used to build output directory names (e.g. "..._th-ik" instead of
# "..._v19p27"). Returns None for combinations with no named method
# (falls back to the old "v{pv}p{proj}" naming at the call site).
_BASE_PROJECTOR_METHODS = {23: "pure-ik", 21: "liu-ik", 22: "hrr-ik"}
_TH_IK_PROJECTOR_METHODS = {27: "th-ik", 28: "th-ik-jacobian"}


def method_label(pv, proj):
    pv = str(pv)
    if pv == "base":
        return _BASE_PROJECTOR_METHODS.get(proj)
    if pv in ("19", "20"):
        return _TH_IK_PROJECTOR_METHODS.get(proj)
    return None

DATASETS_DIR_DEFAULT = os.path.join(os.path.dirname(SCRIPTS_DIR),
                                    "libero", "datasets", "libero_90")

# ════════════════════════════════════════════════════════════════
#  TASK MAP — 90 tasks with short names
#  Naming convention: {SCENE_PREFIX}{SCENE_NUM}{suffix}
#    KS = KITCHEN_SCENE, LR = LIVING_ROOM_SCENE, SS = STUDY_SCENE
#    Suffix letters (a, b, c, ...) disambiguate tasks within the same scene.
# ════════════════════════════════════════════════════════════════

TASK_MAP = {
    # KITCHEN_SCENE10 (6 tasks)
    'KS10a': 'KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet',
    'KS10b': 'KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it',
    'KS10c': 'KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet',
    'KS10d': 'KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it',
    'KS10e': 'KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it',
    'KS10f': 'KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it',
    # KITCHEN_SCENE1 (5 tasks)
    'KS1a':  'KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet',
    'KS1b':  'KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet',
    'KS1c':  'KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it',
    'KS1d':  'KITCHEN_SCENE1_put_the_black_bowl_on_the_plate',
    'KS1e':  'KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet',
    # KITCHEN_SCENE2 (7 tasks)
    'KS2a':  'KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet',
    'KS2b':  'KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate',
    'KS2c':  'KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate',
    'KS2d':  'KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate',
    'KS2e':  'KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet',
    'KS2f':  'KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle',
    'KS2g':  'KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl',
    # KITCHEN_SCENE3 (4 tasks)
    'KS3a':  'KITCHEN_SCENE3_put_the_frying_pan_on_the_stove',
    'KS3b':  'KITCHEN_SCENE3_put_the_moka_pot_on_the_stove',
    'KS3c':  'KITCHEN_SCENE3_turn_on_the_stove',
    'KS3d':  'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it',
    # KITCHEN_SCENE4 (6 tasks)
    'KS4a':  'KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet',
    'KS4b':  'KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer',
    'KS4c':  'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet',
    'KS4d':  'KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet',
    'KS4e':  'KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet',
    'KS4f':  'KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack',
    # KITCHEN_SCENE5 (5 tasks)
    'KS5a':  'KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet',
    'KS5b':  'KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet',
    'KS5c':  'KITCHEN_SCENE5_put_the_black_bowl_on_the_plate',
    'KS5d':  'KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet',
    'KS5e':  'KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet',
    # KITCHEN_SCENE6 (2 tasks)
    'KS6a':  'KITCHEN_SCENE6_close_the_microwave',
    'KS6b':  'KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug',
    # KITCHEN_SCENE7 (3 tasks)
    'KS7a':  'KITCHEN_SCENE7_open_the_microwave',
    'KS7b':  'KITCHEN_SCENE7_put_the_white_bowl_on_the_plate',
    'KS7c':  'KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate',
    # KITCHEN_SCENE8 (2 tasks)
    'KS8a':  'KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove',
    'KS8b':  'KITCHEN_SCENE8_turn_off_the_stove',
    # KITCHEN_SCENE9 (6 tasks)
    'KS9a':  'KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf',
    'KS9b':  'KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet',
    'KS9c':  'KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf',
    'KS9d':  'KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet',
    'KS9e':  'KITCHEN_SCENE9_turn_on_the_stove',
    'KS9f':  'KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it',
    # LIVING_ROOM_SCENE1 (4 tasks)
    'LR1a':  'LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket',
    'LR1b':  'LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket',
    'LR1c':  'LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket',
    'LR1d':  'LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket',
    # LIVING_ROOM_SCENE2 (5 tasks)
    'LR2a':  'LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket',
    'LR2b':  'LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket',
    'LR2c':  'LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket',
    'LR2d':  'LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket',
    'LR2e':  'LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket',
    # LIVING_ROOM_SCENE3 (5 tasks)
    'LR3a':  'LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray',
    'LR3b':  'LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray',
    'LR3c':  'LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray',
    'LR3d':  'LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray',
    'LR3e':  'LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray',
    # LIVING_ROOM_SCENE4 (5 tasks)
    'LR4a':  'LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray',
    'LR4b':  'LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray',
    'LR4c':  'LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray',
    'LR4d':  'LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray',
    'LR4e':  'LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray',
    # LIVING_ROOM_SCENE5 (4 tasks)
    'LR5a':  'LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate',
    'LR5b':  'LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate',
    'LR5c':  'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate',
    'LR5d':  'LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate',
    # LIVING_ROOM_SCENE6 (4 tasks)
    'LR6a':  'LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate',
    'LR6b':  'LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate',
    'LR6c':  'LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate',
    'LR6d':  'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate',
    # STUDY_SCENE1 (4 tasks)
    'SS1a':  'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy',
    'SS1b':  'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy',
    'SS1c':  'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy',
    'SS1d':  'STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy',
    # STUDY_SCENE2 (4 tasks)
    'SS2a':  'STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy',
    'SS2b':  'STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy',
    'SS2c':  'STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy',
    'SS2d':  'STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy',
    # STUDY_SCENE3 (5 tasks)
    'SS3a':  'STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy',
    'SS3b':  'STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy',
    'SS3c':  'STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy',
    'SS3d':  'STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy',
    'SS3e':  'STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy',
    # STUDY_SCENE4 (4 tasks)
    'SS4a':  'STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf',
    'SS4b':  'STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf',
    'SS4c':  'STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf',
    'SS4d':  'STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf',
}

# Reverse map: full task name -> short name
TASK_MAP_REV = {v: k for k, v in TASK_MAP.items()}

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]
WEIGHTS = {"HJL": 0.16, "MJE": 0.48, "SOAq": 0.12, "SOAx": 0.12, "EEA": 0.12}

# Default replay args for humanized replay (v14-style)
REPLAY_ARGS_DEFAULT = [
    "--kp_overshoot", "3.5",
    "--clip_margin", "200",
    "--inner_kp", "120",
    "--use_feedforward",
    "--per_joint_lead",
    "--init_humanized_pose",
    "--per_joint_kp",
    "--substep_interp", "5",
]

DEFAULT_SAVE_VIEWS = ["agentview", "eye_in_hand", "front_view"]

NUM_TASKS = 90
NUM_DEMOS_DEFAULT = 50
TIMEOUT_MARKERS = (
    "PREPROCESS TIMEOUT",
    "REPLAY TIMEOUT",
    "REPROCESS TIMEOUT",
    "ORIG REPLAY TIMEOUT",
    "EVAL HUMAN TIMEOUT",
    "EVAL SIM TIMEOUT",
)

RETRY_FAILURE_TYPES = ("timeout", "non-timeout", "any")


# ════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════

def hdf5_path(task_short, datasets_dir):
    return os.path.join(datasets_dir, f"{TASK_MAP[task_short]}_demo.hdf5")


def check_success(filepath):
    if not os.path.isfile(filepath):
        return None
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return None


def read_metrics(eval_dir):
    """Read HL metrics from eval_dir/average_metrics.txt + average_unified.txt."""
    metrics = {}
    for subdir in [os.path.join(eval_dir, "eval_sim"), eval_dir]:
        p1 = os.path.join(subdir, "average_metrics.txt")
        p2 = os.path.join(subdir, "average_unified.txt")
        if os.path.isfile(p2):
            if os.path.isfile(p1):
                with open(p1) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("m_"):
                            key = line.split("=")[0].strip()
                            val = float(line.split("=")[1].split("(")[0].strip())
                            metrics[key] = val
            with open(p2) as f:
                for line in f:
                    line = line.strip()
                    if "=" in line and not line.startswith("#"):
                        parts = line.split(",")
                        for part in parts:
                            if "=" in part:
                                k, v = part.strip().split("=", 1)
                                try:
                                    metrics[k.strip()] = float(v.strip())
                                except ValueError:
                                    pass
            break
    return metrics


def _fmt_duration(s):
    if s < 60:
        return f"{s:.0f}s"
    elif s < 3600:
        return f"{s/60:.1f}min"
    return f"{s/3600:.1f}h"


def _sort_results(results):
    return sorted(results, key=lambda r: (r.get("task", ""), r.get("demo", -1)))


def _merge_results(existing_results, updated_results):
    merged = {
        f"{r.get('task')}_d{r.get('demo')}": r
        for r in existing_results
    }
    for r in updated_results:
        merged[f"{r.get('task')}_d{r.get('demo')}"] = r
    return _sort_results(list(merged.values()))


def _read_success_metadata(success_path):
    info = {
        "success": None,
        "orig_success": None,
    }
    if not os.path.isfile(success_path):
        return info
    with open(success_path, errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("task_success="):
                info["success"] = line.split("=", 1)[1].strip() == "True"
            elif line.startswith("demo_replay_success="):
                info["orig_success"] = line.split("=", 1)[1].strip() == "True"
    return info


def _log_has_timeout(log_path):
    if not os.path.isfile(log_path):
        return False
    with open(log_path, errors="ignore") as f:
        for line in f:
            if any(marker in line for marker in TIMEOUT_MARKERS):
                return True
    return False


def discover_failed_jobs(
    suite_root,
    failure_type="any",
    retries_eq=None,
    retries_min=None,
    retries_max=None,
):
    """Return (task_short, demo_idx) jobs whose latest saved result is failed.

    failure_type:
      - timeout: log contains a timeout marker
      - non-timeout: log does not contain a timeout marker
      - any: any failed job

    Optional retries filters are applied to the saved `retries` field.
    """
    results_path = os.path.join(suite_root, "results.json")
    results_map = {}
    if os.path.isfile(results_path):
        with open(results_path) as f:
            for r in json.load(f):
                results_map[f"{r.get('task')}_d{r.get('demo')}"] = r

    jobs = []
    log_dir = os.path.join(suite_root, "logs")
    if not os.path.isdir(log_dir):
        return jobs

    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log") or "_d" not in name:
            continue
        tag = name[:-4]
        task_short, _, demo_str = tag.rpartition("_d")
        try:
            demo_idx = int(demo_str)
        except ValueError:
            continue

        log_path = os.path.join(log_dir, name)
        has_timeout = _log_has_timeout(log_path)
        if failure_type == "timeout" and not has_timeout:
            continue
        if failure_type == "non-timeout" and has_timeout:
            continue

        result = results_map.get(tag)
        if result and result.get("success"):
            continue

        retries = int((result or {}).get("retries", 0) or 0)
        if retries_eq is not None and retries != retries_eq:
            continue
        if retries_min is not None and retries < retries_min:
            continue
        if retries_max is not None and retries > retries_max:
            continue

        if result is None or not result.get("success"):
            jobs.append((task_short, demo_idx))

    return jobs


def discover_timeout_failed_jobs(suite_root):
    """Backward-compatible timeout-only selector."""
    return discover_failed_jobs(suite_root, failure_type="timeout")


# ════════════════════════════════════════════════════════════════
#  Per-demo processing
# ════════════════════════════════════════════════════════════════

def run_single_demo(task_short, demo_idx, suite_root, datasets_dir, args_dict, existing_result=None):
    """Process one demo: preprocess → replay (with retries) → eval.

    Returns a result dict with success, metrics, etc.
    """
    full_task = TASK_MAP[task_short]
    hdf5 = hdf5_path(task_short, datasets_dir)
    demo_tag = f"demo_{demo_idx:02d}"
    tag = f"{task_short}_d{demo_idx}"

    task_dir = os.path.join(suite_root, f"{full_task}_demo")
    hum_dir = os.path.join(task_dir, "humanized_demo", demo_tag)
    eval_dir = os.path.join(task_dir, "eval", demo_tag)
    video_dir = os.path.join(task_dir, "video", "video_humanized")
    os.makedirs(hum_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    humanized_npz = os.path.join(hum_dir, "humanized.npz")
    sim_npz = os.path.join(hum_dir, "humanized_sim.npz")
    success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
    video_path = os.path.join(video_dir, f"{demo_tag}_replay_joint.mp4")

    max_retries = args_dict.get("max_replay_retries", 10)
    max_cycles = args_dict.get("max_reprocess_cycles", 3)
    pp_version = args_dict.get("preprocessor_version", 14)
    projector = args_dict.get("projector", 20)
    preprocess_timeout = args_dict.get("preprocess_timeout", 900)
    replay_timeout = args_dict.get("replay_timeout", 600)
    reprocess_timeout = args_dict.get("reprocess_timeout", preprocess_timeout)
    orig_replay_timeout = args_dict.get("orig_replay_timeout", replay_timeout)
    eval_human_timeout = args_dict.get("eval_human_timeout", 300)
    eval_sim_timeout = args_dict.get("eval_sim_timeout", 300)
    preprocess_args_str = args_dict.get("preprocess_args", "")
    replay_mode = args_dict.get("replay_mode", "both")
    collect_obs = args_dict.get("collect_obs", True)
    save_views = args_dict.get("save_views", DEFAULT_SAVE_VIEWS)
    no_save_views = args_dict.get("no_save_views", False)
    no_original_sim_npz = args_dict.get("no_original_sim_npz", False)
    no_humanized_sim_npz = args_dict.get("no_humanized_sim_npz", False)
    replay_args = args_dict.get("replay_args", REPLAY_ARGS_DEFAULT)

    log_dir = args_dict.get("log_dir", os.path.join(suite_root, "logs"))
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{tag}.log")

    result = dict(existing_result or {})
    result.update({"task": task_short, "demo": demo_idx, "tag": tag,
                   "task_full": full_task})

    do_humanized = replay_mode in ("humanized", "both")
    do_original = replay_mode in ("original", "both")
    stage_preprocess = args_dict.get("stage_preprocess", True)
    stage_replay = args_dict.get("stage_replay", True)
    stage_eval = args_dict.get("stage_eval", True)
    success_meta = _read_success_metadata(success_file)

    with open(log_file_path, "w") as lf:
        # ── Step 1: Preprocess ──
        pp_script = f"A_preprocess_human_demo_{pp_version}.py"
        cmd_pp = [
            PYTHON, pp_script,
            "--hdf5", hdf5,
            "--suite", "libero_90",
            "--demo_idx", str(demo_idx),
            "--projector", str(projector),
            "--out_dir", hum_dir,
            "--out_name", "humanized",
        ]
        if preprocess_args_str:
            import shlex
            cmd_pp += shlex.split(preprocess_args_str)

        if stage_preprocess:
            lf.write(f"=== PREPROCESS (v{pp_version}) ===\n$ {' '.join(cmd_pp)}\n\n")
            lf.flush()
            try:
                ret = subprocess.run(cmd_pp, cwd=SCRIPTS_DIR, stdout=lf,
                                     stderr=subprocess.STDOUT, timeout=preprocess_timeout)
            except subprocess.TimeoutExpired:
                lf.write("PREPROCESS TIMEOUT\n")
                result["preprocess_ok"] = False
                result["success"] = False
                result["retries"] = 0
                return result

            if ret.returncode != 0:
                result["preprocess_ok"] = False
                result["success"] = False
                result["retries"] = 0
                return result
            result["preprocess_ok"] = True
        else:
            result["preprocess_ok"] = os.path.isfile(humanized_npz) or not do_humanized
            if (stage_replay or stage_eval) and do_humanized and not os.path.isfile(humanized_npz):
                lf.write("PREPROCESS SKIPPED but existing humanized.npz is missing\n")
                result["success"] = False
                result["retries"] = int(result.get("retries", 0) or 0)
                return result

        # ── Step 2: Humanized replay with retry + reprocess cycles ──
        hum_success = result.get("success", False)
        if success_meta["success"] is not None:
            hum_success = success_meta["success"]
        total_attempts = int(result.get("retries", 0) or 0)

        if stage_replay and do_humanized and os.path.isfile(humanized_npz):
            hum_success = False
            total_attempts = 0
            for cycle in range(1, max_cycles + 1):
                for attempt in range(1, max_retries + 1):
                    total_attempts += 1
                    lf.write(f"\n=== REPLAY humanized cycle {cycle}/{max_cycles}, "
                             f"attempt {attempt}/{max_retries} ===\n")
                    lf.flush()

                    cmd_replay = [
                        PYTHON, "A_libero_joint_replay.py",
                        "--hdf5", hdf5,
                        "--suite", "libero_90",
                        "--demo_idx", str(demo_idx),
                        "--control_freq", "20",
                        "--humanized_npz", humanized_npz,
                        "--out_video", video_path,
                        "--out_success_dir", hum_dir,
                    ]
                    cmd_replay.append("--no_collect_obs")
                    if no_save_views or not save_views:
                        cmd_replay.append("--no_save_views")
                    elif save_views:
                        cmd_replay += ["--save_views"] + save_views
                    if no_humanized_sim_npz:
                        cmd_replay.append("--no_save_sim_npz")
                    cmd_replay += replay_args

                    lf.write(f"$ {' '.join(cmd_replay)}\n\n")
                    lf.flush()
                    try:
                        ret = subprocess.run(cmd_replay, cwd=SCRIPTS_DIR, stdout=lf,
                                             stderr=subprocess.STDOUT, timeout=replay_timeout)
                    except subprocess.TimeoutExpired:
                        lf.write(f"  REPLAY TIMEOUT attempt {attempt}\n")
                        continue
                    if ret.returncode != 0:
                        lf.write(f"  Replay failed (rc={ret.returncode})\n")
                        continue
                    hum_success = check_success(success_file) or False
                    success_meta = _read_success_metadata(success_file)
                    lf.write(f"  attempt {attempt}: success={hum_success}\n")
                    if hum_success:
                        break

                if hum_success:
                    break

                # Reprocess if more cycles remain
                if cycle < max_cycles:
                    lf.write(f"\n=== REPROCESS cycle {cycle+1} ===\n")
                    lf.flush()
                    try:
                        ret = subprocess.run(cmd_pp, cwd=SCRIPTS_DIR, stdout=lf,
                                             stderr=subprocess.STDOUT, timeout=reprocess_timeout)
                    except subprocess.TimeoutExpired:
                        lf.write("REPROCESS TIMEOUT\n")
                        break
                    if ret.returncode != 0:
                        lf.write("REPROCESS FAILED\n")
                        break
        elif not stage_replay:
            lf.write("=== REPLAY skipped ===\n")

        result["success"] = hum_success
        result["retries"] = total_attempts

        # ── Step 2b: Original demo replay ──
        orig_success = result.get("orig_success", False)
        if success_meta["orig_success"] is not None:
            orig_success = success_meta["orig_success"]
        orig_attempts = int(result.get("orig_retries", 0) or 0)

        if stage_replay and do_original:
            orig_max_retries = args_dict.get("max_orig_retries", 3)
            video_original_dir = os.path.join(task_dir, "video", "video_original")
            os.makedirs(video_original_dir, exist_ok=True)
            video_orig_path = os.path.join(video_original_dir,
                                           f"{demo_tag}_replay_joint.mp4")
            original_sim_npz = os.path.join(hum_dir, "original_sim.npz")
            tmp_orig_dir = os.path.join(hum_dir, "_tmp_orig_replay")
            os.makedirs(tmp_orig_dir, exist_ok=True)

            for attempt in range(1, orig_max_retries + 1):
                orig_attempts = attempt
                lf.write(f"\n=== REPLAY original attempt {attempt}/{orig_max_retries} ===\n")
                lf.flush()
                cmd_orig = [
                    PYTHON, "A_libero_joint_replay.py",
                    "--hdf5", hdf5,
                    "--suite", "libero_90",
                    "--demo_idx", str(demo_idx),
                    "--control_freq", "20",
                    "--out_video", video_orig_path,
                    "--out_success_dir", tmp_orig_dir,
                    "--no_save_views",
                ]
                if collect_obs:
                    cmd_orig.append("--only_collect_obs")
                else:
                    cmd_orig.append("--no_collect_obs")
                if no_original_sim_npz:
                    cmd_orig.append("--no_save_sim_npz")
                else:
                    cmd_orig += ["--sim_npz_path", original_sim_npz]
                lf.write(f"$ {' '.join(cmd_orig)}\n\n")
                lf.flush()
                try:
                    ret = subprocess.run(cmd_orig, cwd=SCRIPTS_DIR, stdout=lf,
                                         stderr=subprocess.STDOUT, timeout=orig_replay_timeout)
                except subprocess.TimeoutExpired:
                    lf.write(f"  ORIG REPLAY TIMEOUT attempt {attempt}\n")
                    continue
                if ret.returncode != 0:
                    continue
                tmp_success_f = os.path.join(tmp_orig_dir,
                                             f"success_demo_{demo_idx}.txt")
                if check_success(tmp_success_f):
                    orig_success = True
                    lf.write(f"  Original replay SUCCESS on attempt {attempt}\n")
                    break

            # Merge original replay info into humanized success file
            tmp_success_f = os.path.join(tmp_orig_dir,
                                         f"success_demo_{demo_idx}.txt")
            _merge_orig_success(tmp_success_f, success_file)
            success_meta = _read_success_metadata(success_file)

            # Clean up
            import shutil
            shutil.rmtree(tmp_orig_dir, ignore_errors=True)
        elif not stage_replay:
            lf.write("=== ORIGINAL REPLAY skipped ===\n")

        result["orig_success"] = orig_success
        result["orig_retries"] = orig_attempts

        # ── Step 3: Evaluate HL ──
        if stage_eval and os.path.isfile(humanized_npz):
            # Evaluate humanized (offline) vs demo
            eval_human_dir = os.path.join(eval_dir, "eval_human")
            cmd_eval_h = [
                PYTHON, "A_human_likeness_evaluate.py",
                "--npz", humanized_npz,
                "--suite", "libero_90",
                "--out_dir", eval_human_dir,
            ]
            lf.write(f"\n=== EVAL (human) ===\n$ {' '.join(cmd_eval_h)}\n\n")
            lf.flush()
            try:
                subprocess.run(cmd_eval_h, cwd=SCRIPTS_DIR, stdout=lf,
                               stderr=subprocess.STDOUT, timeout=eval_human_timeout)
            except subprocess.TimeoutExpired:
                lf.write("EVAL HUMAN TIMEOUT\n")
            result["metrics_human"] = read_metrics(eval_human_dir)

            # Evaluate sim replay vs demo
            if os.path.isfile(sim_npz):
                eval_sim_dir = os.path.join(eval_dir, "eval_sim")
                cmd_eval_s = [
                    PYTHON, "A_human_likeness_evaluate.py",
                    "--npz", humanized_npz,
                    "--sim_npz", sim_npz,
                    "--suite", "libero_90",
                    "--out_dir", eval_sim_dir,
                ]
                lf.write(f"\n=== EVAL (sim) ===\n$ {' '.join(cmd_eval_s)}\n\n")
                lf.flush()
                try:
                    subprocess.run(cmd_eval_s, cwd=SCRIPTS_DIR, stdout=lf,
                                   stderr=subprocess.STDOUT, timeout=eval_sim_timeout)
                except subprocess.TimeoutExpired:
                    lf.write("EVAL SIM TIMEOUT\n")
                result["metrics_sim"] = read_metrics(eval_sim_dir)
        elif not stage_eval:
            lf.write("=== EVAL skipped ===\n")

    return result


def _merge_orig_success(src_path, target_path):
    """Merge original demo replay success info into humanized success file."""
    demo_success = None
    demo_step = None
    demo_total = None
    if os.path.isfile(src_path):
        with open(src_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("task_success="):
                    demo_success = line.split("=", 1)[1].strip()
                elif line.startswith("task_success_step="):
                    demo_step = line.split("=", 1)[1].strip()
                elif line.startswith("total_steps="):
                    demo_total = line.split("=", 1)[1].strip()

    if demo_success is None:
        return

    demo_lines = (
        f"# original demo replay\n"
        f"demo_replay_success={demo_success}\n"
        f"demo_replay_success_step={demo_step}\n"
        f"demo_replay_total_steps={demo_total}\n"
    )

    if os.path.isfile(target_path):
        with open(target_path) as f:
            existing = f.read()
        clean_lines = []
        skip = False
        for line in existing.splitlines(True):
            if line.strip() == "# original demo replay":
                skip = True
                continue
            if skip and line.strip().startswith("demo_replay_"):
                continue
            skip = False
            clean_lines.append(line)
        with open(target_path, "w") as f:
            f.writelines(clean_lines)
            f.write(demo_lines)
    else:
        with open(target_path, "w") as f:
            f.write(demo_lines)


# ════════════════════════════════════════════════════════════════
#  Per-task runner (sequential demos within one task)
# ════════════════════════════════════════════════════════════════

def run_task(task_short, suite_root, datasets_dir, args_dict):
    """Process all demos for one task. Returns list of result dicts."""
    start = args_dict.get("start", 0)
    end = args_dict.get("end", args_dict.get("num_demos", NUM_DEMOS_DEFAULT))
    demo_list = args_dict.get("demo_list", None)

    if demo_list is not None:
        indices = demo_list
    else:
        indices = list(range(start, end))

    results = []
    for di in indices:
        t0 = time.time()
        r = run_single_demo(task_short, di, suite_root, datasets_dir, args_dict)
        elapsed = time.time() - t0
        r["elapsed"] = elapsed
        results.append(r)
        status = "OK" if r.get("success") else "FAIL"
        retries = r.get("retries", 0)
        uni = r.get("metrics_sim", {}).get("unified_score", 0)
        print(f"  [{task_short}] d{di:02d}: {status} "
              f"(retries={retries}, UNI={uni:.4f}, {elapsed:.1f}s)",
              flush=True)
    return results


# ════════════════════════════════════════════════════════════════
#  Comparison videos for failures
# ════════════════════════════════════════════════════════════════

def generate_comparison_videos(all_results, suite_root, orig_root):
    """Generate comparison videos for broken demos (orig OK, humanized FAIL)."""

    orig_json = os.path.join(orig_root, "orig_eval_results.json") if orig_root else None
    orig_results_map = {}
    if orig_json and os.path.isfile(orig_json):
        with open(orig_json) as f:
            for r in json.load(f):
                orig_results_map[r.get("tag", f"{r['task']}_d{r['demo']}")] = r

    failed_demos = []
    for r in all_results:
        tag = r["tag"]
        task_short = r["task"]
        full_task = TASK_MAP[task_short]
        di = r["demo"]

        orig_ok = orig_results_map.get(tag, {}).get("success", False)
        hum_ok = r.get("success", False)

        if orig_ok and not hum_ok:
            demo_str = f"demo_{di:02d}"
            task_suffix = f"{full_task}_demo"

            task_vid_dir = os.path.join(suite_root, "video_compare")
            os.makedirs(task_vid_dir, exist_ok=True)

            hum_sim_p = os.path.join(suite_root, task_suffix,
                                     "humanized_demo", demo_str, "humanized_sim.npz")
            hum_vid_p = os.path.join(suite_root, task_suffix,
                                     "video", "video_humanized", f"{demo_str}_replay_joint.mp4")
            hum_npz_p = os.path.join(suite_root, task_suffix,
                                     "humanized_demo", demo_str, "humanized.npz")

            if orig_root:
                orig_sim_p = os.path.join(orig_root, task_suffix,
                                          "original_demo", demo_str, "original_sim.npz")
                orig_vid_p = os.path.join(orig_root, task_suffix,
                                          "video", f"{demo_str}_replay_joint.mp4")
            else:
                continue

            if not os.path.isfile(hum_sim_p) or not os.path.isfile(orig_sim_p):
                continue

            out_path = os.path.join(task_vid_dir, f"{task_short}_d{di:02d}_compare.mp4")
            cmd = [
                PYTHON, "A_compare_video.py",
                "--orig_sim", orig_sim_p,
                "--orig_vid", orig_vid_p,
                "--hum_sim", hum_sim_p,
                "--hum_vid", hum_vid_p,
                "--hum_npz", hum_npz_p,
                "--hum_label", "humanized",
                "--task", task_short,
                "--demo_idx", str(di),
                "--out_video", out_path,
            ]
            try:
                subprocess.run(cmd, cwd=SCRIPTS_DIR, timeout=120,
                               capture_output=True)
            except Exception:
                pass
            failed_demos.append({"task": task_short, "demo": di})

    if failed_demos:
        with open(os.path.join(suite_root, "failed_demos.json"), "w") as f:
            json.dump(failed_demos, f, indent=2)
    print(f"  Generated comparison videos for {len(failed_demos)} broken demos")
    return failed_demos


# ════════════════════════════════════════════════════════════════
#  Aggregation
# ════════════════════════════════════════════════════════════════

def aggregate_results(all_results, suite_root, orig_root=None):
    """Suite-level aggregation: CSV, summary, success_record, results JSON."""
    agg_dir = os.path.join(suite_root, "aggregate")
    os.makedirs(agg_dir, exist_ok=True)

    all_tasks = sorted(TASK_MAP.keys())
    num_demos = NUM_DEMOS_DEFAULT
    metric_keys_full = ['m_HJL', 'm_MJE', 'm_SOAq', 'm_SOAx', 'm_EEA']
    score_keys = ['unified_score', 'unified_noMJE']

    def avg(lst):
        return np.mean(lst) if lst else 0.0

    # Build lookup
    result_lu = {}
    for r in all_results:
        result_lu[r["tag"]] = r

    # ── 1. all_scores.csv ──
    csv_path = os.path.join(agg_dir, "all_scores.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "demo", "success", "retries",
                         "orig_success", "orig_retries",
                         "m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
                         "unified_score", "unified_noMJE",
                         "sim_m_HJL", "sim_m_MJE", "sim_m_SOAq",
                         "sim_m_SOAx", "sim_m_EEA",
                         "sim_unified_score", "sim_unified_noMJE"])
        for r in sorted(all_results, key=lambda x: (x["task"], x["demo"])):
            mh = r.get("metrics_human", {})
            ms = r.get("metrics_sim", {})
            writer.writerow([
                r["task"], r["demo"],
                1 if r.get("success") else 0, r.get("retries", 0),
                1 if r.get("orig_success") else 0, r.get("orig_retries", 0),
                f"{mh.get('m_HJL', '')}", f"{mh.get('m_MJE', '')}",
                f"{mh.get('m_SOAq', '')}", f"{mh.get('m_SOAx', '')}",
                f"{mh.get('m_EEA', '')}",
                f"{mh.get('unified_score', '')}", f"{mh.get('unified_noMJE', '')}",
                f"{ms.get('m_HJL', '')}", f"{ms.get('m_MJE', '')}",
                f"{ms.get('m_SOAq', '')}", f"{ms.get('m_SOAx', '')}",
                f"{ms.get('m_EEA', '')}",
                f"{ms.get('unified_score', '')}", f"{ms.get('unified_noMJE', '')}",
            ])
    print(f"[OK] {csv_path}")

    # ── 2. success_record.txt ──
    rec_path = os.path.join(agg_dir, "success_record.txt")
    lines = []
    for ts in all_tasks:
        n_ok = sum(1 for di in range(num_demos)
                   if result_lu.get(f"{ts}_d{di}", {}).get("success"))
        bits = "".join("1" if result_lu.get(f"{ts}_d{di}", {}).get("success")
                       else "0" for di in range(num_demos))
        lines.append(f"{ts:<6}: {n_ok:>2}/{num_demos}  {bits}")
    with open(rec_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[OK] {rec_path}")

    # ── 3. summary.txt ──
    summary_lines = []
    summary_lines.append("=" * 160)
    summary_lines.append("  LIBERO-90 HUMANIZED SUITE REPORT")
    summary_lines.append("=" * 160)

    # Per-task summary
    header = (f"{'Task':<7} {'SR':>5} "
              f"{'HJL':>7} {'MJE':>7} {'SOAq':>8} {'SOAx':>8} {'EEA':>7} "
              f"{'UNI':>7} {'noMJE':>7} {'SxU':>7} "
              f"{'s_HJL':>7} {'s_MJE':>7} {'s_SOAq':>8} {'s_SOAx':>8} {'s_EEA':>7} "
              f"{'s_UNI':>7} {'s_noMJE':>7} {'s_SxU':>7}")
    summary_lines.append(f"\n{header}")
    summary_lines.append("─" * 160)

    for ts in all_tasks:
        n_ok = sum(1 for di in range(num_demos)
                   if result_lu.get(f"{ts}_d{di}", {}).get("success"))
        sr = n_ok / num_demos

        mh_agg = {k: [] for k in metric_keys_full + score_keys}
        ms_agg = {k: [] for k in metric_keys_full + score_keys}
        sxu_h = []
        sxu_s = []

        for di in range(num_demos):
            tag = f"{ts}_d{di}"
            r = result_lu.get(tag, {})
            succ = 1.0 if r.get("success") else 0.0

            for src, agg, sxu_list in [
                ("metrics_human", mh_agg, sxu_h),
                ("metrics_sim", ms_agg, sxu_s),
            ]:
                m = r.get(src, {})
                for k in metric_keys_full + score_keys:
                    if k in m:
                        agg[k].append(m[k])
                if "unified_score" in m:
                    sxu_list.append(succ * m["unified_score"])

        line = f"{ts:<7} {n_ok:>2}/{num_demos}"
        # Human metrics
        for k in metric_keys_full:
            line += f" {avg(mh_agg[k]):>7.4f}"
        line += f" {avg(mh_agg['unified_score']):>7.4f}"
        line += f" {avg(mh_agg['unified_noMJE']):>7.4f}"
        line += f" {avg(sxu_h):>7.4f}"
        # Sim metrics
        for k in metric_keys_full:
            line += f" {avg(ms_agg[k]):>7.4f}"
        line += f" {avg(ms_agg['unified_score']):>7.4f}"
        line += f" {avg(ms_agg['unified_noMJE']):>7.4f}"
        line += f" {avg(sxu_s):>7.4f}"

        summary_lines.append(line)

    # Totals
    summary_lines.append("─" * 160)
    n_total = len(all_results)
    n_ok_total = sum(1 for r in all_results if r.get("success"))
    sr_total = n_ok_total / max(n_total, 1)

    mh_total = {k: [] for k in metric_keys_full + score_keys}
    ms_total = {k: [] for k in metric_keys_full + score_keys}
    sxu_h_total = []
    sxu_s_total = []

    for r in all_results:
        succ = 1.0 if r.get("success") else 0.0
        for src, agg, sxu_list in [
            ("metrics_human", mh_total, sxu_h_total),
            ("metrics_sim", ms_total, sxu_s_total),
        ]:
            m = r.get(src, {})
            for k in metric_keys_full + score_keys:
                if k in m:
                    agg[k].append(m[k])
            if "unified_score" in m:
                sxu_list.append(succ * m["unified_score"])

    line = f"{'TOTAL':<7} {n_ok_total:>2}/{n_total}"
    for k in metric_keys_full:
        line += f" {avg(mh_total[k]):>7.4f}"
    line += f" {avg(mh_total['unified_score']):>7.4f}"
    line += f" {avg(mh_total['unified_noMJE']):>7.4f}"
    line += f" {avg(sxu_h_total):>7.4f}"
    for k in metric_keys_full:
        line += f" {avg(ms_total[k]):>7.4f}"
    line += f" {avg(ms_total['unified_score']):>7.4f}"
    line += f" {avg(ms_total['unified_noMJE']):>7.4f}"
    line += f" {avg(sxu_s_total):>7.4f}"
    summary_lines.append(line)

    # Combined scores
    summary_lines.append(f"\n\n{'='*80}")
    summary_lines.append("  COMBINED SCORES")
    summary_lines.append("=" * 80)
    summary_lines.append(f"  Total demos: {n_total}")
    summary_lines.append(f"  Success rate: {n_ok_total}/{n_total} ({sr_total*100:.1f}%)")
    summary_lines.append(f"  Human UNIFIED: {avg(mh_total['unified_score']):.4f}")
    summary_lines.append(f"  Sim UNIFIED:   {avg(ms_total['unified_score']):.4f}")
    summary_lines.append(f"  Human SxU:     {avg(sxu_h_total):.4f}")
    summary_lines.append(f"  Sim SxU:       {avg(sxu_s_total):.4f}")

    # Retry stats
    total_hum_retries = sum(r.get("retries", 0) for r in all_results)
    total_orig_retries = sum(r.get("orig_retries", 0) for r in all_results)
    first_try = sum(1 for r in all_results
                    if r.get("success") and r.get("retries", 0) <= 1)
    summary_lines.append(f"\n  Retry statistics:")
    summary_lines.append(f"    Humanized total attempts: {total_hum_retries}")
    summary_lines.append(f"    Humanized 1st-try success: {first_try}/{n_total}")
    summary_lines.append(f"    Original total attempts: {total_orig_retries}")

    summary_report = "\n".join(summary_lines)
    summary_path = os.path.join(agg_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary_report)
    print(summary_report)
    print(f"\n[OK] {summary_path}")

    return summary_report


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="LIBERO-90 humanized demo suite pipeline "
                    "(parallel per task, sequential per demo)")

    ap.add_argument("--suite_root", default=None,
                    help="Output root directory for the suite. "
                         "Default: humanized/{suite}_humanized (for v14/p20) "
                         "or humanized/{suite}_humanized_v{X}p{Y}")
    ap.add_argument("--datasets_dir", default=DATASETS_DIR_DEFAULT,
                    help="Path to LIBERO-90 dataset directory with HDF5 files")
    ap.add_argument("--num_demos", type=int, default=NUM_DEMOS_DEFAULT,
                    help="Number of demos per task (default: 50)")
    ap.add_argument("--parallel", type=int, default=30,
                    help="Number of parallel demo workers (default: 30)")
    ap.add_argument("--max_replay_retries", type=int, default=10,
                    help="Max humanized replay retries per reprocess cycle (default: 10)")
    ap.add_argument("--max_orig_retries", type=int, default=3,
                    help="Max original demo replay retries (default: 3)")
    ap.add_argument("--max_reprocess_cycles", type=int, default=3,
                    help="Max reprocess cycles for humanized replay (default: 3)")
    ap.add_argument("--preprocessor_version", type=str, default="14",
                    help="Preprocessor version (default: 14, also supports 'base')")
    ap.add_argument("--projector", type=int, default=20,
                    help="Elbow projector version (default: 20)")
    ap.add_argument("--replay_mode", default="both",
                    choices=["humanized", "original", "both"],
                    help="Which replay(s) to run (default: both)")
    ap.add_argument("--save_views", nargs="*",
                    default=DEFAULT_SAVE_VIEWS,
                    choices=["agentview", "eye_in_hand", "front_view"])
    ap.add_argument("--no_save_views", action="store_true")
    ap.add_argument("--collect_obs", action="store_true", default=True)
    ap.add_argument("--no_collect_obs", dest="collect_obs", action="store_false")
    ap.add_argument("--no_humanized_sim_npz", action="store_true",
                    help="Run humanized replay normally but skip writing humanized_sim.npz.")
    ap.add_argument("--no_original_sim_npz", action="store_true",
                    help="Still run original replay for success status, but skip writing original_sim.npz.")
    ap.add_argument("--preprocess_args", type=str, default="",
                    help="Extra args forwarded to the preprocessor")
    ap.add_argument("--orig_root", default=None,
                    help="Root for original (un-humanized) demo data, "
                         "for comparison videos. "
                         "Default: result/orig/libero_90")
    ap.add_argument("--task", nargs="+", default=None,
                    help="Task short names to process (e.g. KS10a KS1a). "
                         "Also accepts full task names. "
                         "Default: all 90 tasks")
    ap.add_argument("--demo", nargs="+", type=int, default=None,
                    help="Specific demo indices to process")
    ap.add_argument("--start", type=int, default=None,
                    help="Start demo index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="End demo index (exclusive)")
    ap.add_argument("--skip_pipeline", action="store_true",
                    help="Skip the pipeline phase, only aggregate")
    ap.add_argument("--skip_preprocess", action="store_true",
                    help="Skip preprocess and use existing humanized.npz")
    ap.add_argument("--skip_replay", action="store_true",
                    help="Skip replay and reuse existing success / sim artifacts")
    ap.add_argument("--skip_eval", action="store_true",
                    help="Skip evaluation and preserve existing metrics")
    ap.add_argument("--skip_report", action="store_true",
                    help="Skip report generation")
    ap.add_argument("--skip_compare_videos", action="store_true",
                    help="Skip comparison video generation")
    ap.add_argument("--retry_timeout_failures_only", action="store_true",
                    help="Rerun only demos whose current worker log contains a timeout marker "
                         "and whose saved result still looks like a timeout-style failure")
    ap.add_argument("--retry_failed_jobs_only", action="store_true",
                    help="Rerun only demos whose latest saved result is still failed")
    ap.add_argument("--retry_failure_type", choices=RETRY_FAILURE_TYPES, default="any",
                    help="When using --retry_failed_jobs_only, select timeout, non-timeout, or any failed jobs")
    ap.add_argument("--retry_failed_retries_eq", type=int, default=None,
                    help="When using --retry_failed_jobs_only, select only jobs whose saved retries exactly match this value")
    ap.add_argument("--retry_failed_retries_min", type=int, default=None,
                    help="When using --retry_failed_jobs_only, select only jobs whose saved retries are at least this value")
    ap.add_argument("--retry_failed_retries_max", type=int, default=None,
                    help="When using --retry_failed_jobs_only, select only jobs whose saved retries are at most this value")
    ap.add_argument("--preprocess_timeout", type=int, default=900,
                    help="Timeout in seconds for preprocess stage (default: 900)")
    ap.add_argument("--reprocess_timeout", type=int, default=None,
                    help="Timeout in seconds for reprocess stage (default: same as --preprocess_timeout)")
    ap.add_argument("--replay_timeout", type=int, default=600,
                    help="Timeout in seconds for humanized replay stage (default: 600)")
    ap.add_argument("--orig_replay_timeout", type=int, default=None,
                    help="Timeout in seconds for original replay stage (default: same as --replay_timeout)")
    ap.add_argument("--eval_human_timeout", type=int, default=300,
                    help="Timeout in seconds for human evaluation stage (default: 300)")
    ap.add_argument("--eval_sim_timeout", type=int, default=300,
                    help="Timeout in seconds for sim evaluation stage (default: 300)")

    args = ap.parse_args()

    # Auto-compute suite_root if not given
    if args.suite_root is None:
        pv = args.preprocessor_version
        proj = args.projector
        if str(pv) == "14" and proj == 20:
            suite_name = "libero_90_humanized"
        else:
            method = method_label(pv, proj)
            suite_name = f"libero_90_humanized_{method}" if method else f"libero_90_humanized_v{pv}p{proj}"
        args.suite_root = os.path.join(SCRIPTS_DIR, "humanized", suite_name)

    suite_root = os.path.abspath(args.suite_root)
    os.makedirs(suite_root, exist_ok=True)

    log_dir = os.path.join(suite_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Resolve orig_root
    if args.orig_root is None:
        default_orig = os.path.join(SCRIPTS_DIR, "result", "orig", "libero_90")
        if os.path.isdir(default_orig):
            args.orig_root = default_orig

    # Resolve tasks
    if args.task:
        tasks = []
        for t in args.task:
            if t in TASK_MAP:
                tasks.append(t)
            else:
                # Try matching full task name
                if t in TASK_MAP_REV:
                    tasks.append(TASK_MAP_REV[t])
                else:
                    print(f"[WARN] Unknown task: {t}")
        if not tasks:
            print("[ERROR] No valid tasks specified")
            sys.exit(1)
    else:
        tasks = sorted(TASK_MAP.keys())

    if args.retry_timeout_failures_only and args.retry_failed_jobs_only:
        print("[ERROR] Use only one of --retry_timeout_failures_only or --retry_failed_jobs_only")
        sys.exit(1)

    retry_jobs = None
    retry_jobs_desc = None
    if args.retry_timeout_failures_only:
        retry_jobs = discover_timeout_failed_jobs(suite_root)
        retry_jobs_desc = "timeout-style failures"
    elif args.retry_failed_jobs_only:
        retry_jobs = discover_failed_jobs(
            suite_root,
            failure_type=args.retry_failure_type,
            retries_eq=args.retry_failed_retries_eq,
            retries_min=args.retry_failed_retries_min,
            retries_max=args.retry_failed_retries_max,
        )
        retry_jobs_desc = f"{args.retry_failure_type} failed demos"
        if args.task:
            task_filter = set(tasks)
            retry_jobs = [(ts, di) for ts, di in retry_jobs if ts in task_filter]
        if args.demo is not None:
            demo_filter = set(args.demo)
            retry_jobs = [(ts, di) for ts, di in retry_jobs if di in demo_filter]
        else:
            start_idx = args.start if args.start is not None else 0
            end_idx = args.end if args.end is not None else args.num_demos
            retry_jobs = [(ts, di) for ts, di in retry_jobs if start_idx <= di < end_idx]

        tasks = sorted({ts for ts, _ in retry_jobs})
        if not retry_jobs:
            print("[WARN] No matching failed demos found for retry.")

    # Build args dict for workers
    args_dict = {
        "num_demos": args.num_demos,
        "max_replay_retries": args.max_replay_retries,
        "max_orig_retries": args.max_orig_retries,
        "max_reprocess_cycles": args.max_reprocess_cycles,
        "preprocessor_version": args.preprocessor_version,
        "projector": args.projector,
        "preprocess_timeout": args.preprocess_timeout,
        "reprocess_timeout": args.reprocess_timeout if args.reprocess_timeout is not None else args.preprocess_timeout,
        "replay_timeout": args.replay_timeout,
        "orig_replay_timeout": args.orig_replay_timeout if args.orig_replay_timeout is not None else args.replay_timeout,
        "eval_human_timeout": args.eval_human_timeout,
        "eval_sim_timeout": args.eval_sim_timeout,
        "replay_mode": args.replay_mode,
        "stage_preprocess": not args.skip_preprocess,
        "stage_replay": not args.skip_replay,
        "stage_eval": not args.skip_eval,
        "collect_obs": args.collect_obs,
        "no_humanized_sim_npz": args.no_humanized_sim_npz,
        "no_original_sim_npz": args.no_original_sim_npz,
        "save_views": args.save_views,
        "no_save_views": args.no_save_views,
        "preprocess_args": args.preprocess_args,
        "replay_args": REPLAY_ARGS_DEFAULT,
        "log_dir": log_dir,
    }
    if args.start is not None:
        args_dict["start"] = args.start
    if args.end is not None:
        args_dict["end"] = args.end
    if args.demo is not None:
        args_dict["demo_list"] = args.demo

    n_demos = args.num_demos
    if args.demo:
        n_demos = len(args.demo)
    elif args.start is not None or args.end is not None:
        s = args.start if args.start is not None else 0
        e = args.end if args.end is not None else args.num_demos
        n_demos = e - s

    print(f"{'='*80}")
    print(f"  LIBERO-90 Humanized Suite Pipeline")
    print(f"  Suite root      : {suite_root}")
    print(f"  Datasets dir    : {args.datasets_dir}")
    print(f"  Tasks           : {len(tasks)} tasks")
    print(f"  Demos/task      : {n_demos}")
    print(f"  Total demos     : {len(tasks) * n_demos}")
    print(f"  Parallel        : {args.parallel}")
    print(f"  Preprocessor    : v{args.preprocessor_version}")
    print(f"  Projector       : {args.projector}")
    print(f"  Replay mode     : {args.replay_mode}")
    print(f"  Stage preprocess: {not args.skip_preprocess}")
    print(f"  Stage replay    : {not args.skip_replay}")
    print(f"  Stage eval      : {not args.skip_eval}")
    print(f"  Hum retries     : {args.max_replay_retries}")
    print(f"  Orig retries    : {args.max_orig_retries}")
    print(f"  Reprocess cycles: {args.max_reprocess_cycles}")
    print(f"  PP timeout      : {args.preprocess_timeout}s")
    print(f"  Reprocess TO    : {(args.reprocess_timeout if args.reprocess_timeout is not None else args.preprocess_timeout)}s")
    print(f"  Replay timeout  : {args.replay_timeout}s")
    print(f"  Orig replay TO  : {(args.orig_replay_timeout if args.orig_replay_timeout is not None else args.replay_timeout)}s")
    print(f"  Eval human TO   : {args.eval_human_timeout}s")
    print(f"  Eval sim TO     : {args.eval_sim_timeout}s")
    if retry_jobs is not None:
        print(f"  Retry-only jobs : {len(retry_jobs)} {retry_jobs_desc}")
    if args.orig_root:
        print(f"  Orig root       : {args.orig_root}")
    print(f"{'='*80}")
    sys.stdout.flush()

    # ══════════════════════════════════════════════════════════
    #  Phase 1: Process all demos in parallel (demo-level)
    # ══════════════════════════════════════════════════════════
    all_results = []
    results_path = os.path.join(suite_root, "results.json")
    existing_results = []
    existing_results_map = {}
    if os.path.isfile(results_path):
        with open(results_path) as f:
            existing_results = json.load(f)
        existing_results_map = {
            f"{r.get('task')}_d{r.get('demo')}": r
            for r in existing_results
        }

    if not args.skip_pipeline:
        # Build flat list of (task_short, demo_idx) jobs
        if retry_jobs is not None:
            demo_jobs = list(retry_jobs)
        else:
            demo_jobs = []
            start_idx = args_dict.get("start", 0)
            end_idx = args_dict.get("end", args.num_demos)
            demo_list = args_dict.get("demo_list", None)
            for ts in tasks:
                if demo_list is not None:
                    indices = demo_list
                else:
                    indices = list(range(start_idx, end_idx))
                for di in indices:
                    demo_jobs.append((ts, di))

        total_jobs = len(demo_jobs)
        print(f"\n{'='*80}")
        phase_parts = []
        if not args.skip_preprocess:
            phase_parts.append("Preprocess")
        if not args.skip_replay:
            phase_parts.append("Replay")
        if not args.skip_eval:
            phase_parts.append("Eval")
        if not phase_parts:
            phase_parts.append("No-op")
        print(f"  PHASE 1: {' + '.join(phase_parts)} "
              f"({total_jobs} demos, {args.parallel} workers)")
        print(f"{'='*80}")
        sys.stdout.flush()

        t0_all = time.time()
        done_count = 0

        if demo_jobs:
            with ProcessPoolExecutor(max_workers=args.parallel) as executor:
                futs = {}
                for ts, di in demo_jobs:
                    futs[executor.submit(
                        run_single_demo, ts, di, suite_root,
                        args.datasets_dir, args_dict,
                        existing_results_map.get(f"{ts}_d{di}")
                    )] = (ts, di)

                for fut in as_completed(futs):
                    ts, di = futs[fut]
                    done_count += 1
                    try:
                        r = fut.result()
                        r["elapsed"] = r.get("elapsed", 0)
                        all_results.append(r)
                        status = "OK" if r.get("success") else "FAIL"
                        retries = r.get("retries", 0)
                        uni = r.get("metrics_sim", {}).get("unified_score", 0)
                        print(f"  [{done_count}/{total_jobs}] {ts}_d{di:02d}: {status} "
                              f"(retries={retries}, UNI={uni:.4f})", flush=True)
                    except Exception as e:
                        print(f"  [{done_count}/{total_jobs}] {ts}_d{di:02d}: ERROR: {e}",
                              flush=True)
                        traceback.print_exc()
        else:
            print("  No demo jobs selected.", flush=True)

        elapsed_all = time.time() - t0_all
        n_ok_all = sum(1 for r in all_results if r.get("success"))
        print(f"\n  TOTAL: {n_ok_all}/{len(all_results)} success "
              f"({_fmt_duration(elapsed_all)})")

        # Save results JSON
        partial_update = any([
            retry_jobs is not None,
            args.task is not None,
            args.demo is not None,
            args.start is not None,
            args.end is not None,
            args.skip_preprocess,
            args.skip_replay,
            args.skip_eval,
        ])
        if partial_update:
            all_results = _merge_results(existing_results, all_results)
        else:
            all_results = _sort_results(all_results)
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"[OK] {results_path}")
    else:
        # Load existing results
        results_path = os.path.join(suite_root, "results.json")
        if os.path.isfile(results_path):
            with open(results_path) as f:
                all_results = json.load(f)
            print(f"[Loaded] {results_path}: {len(all_results)} results")
        else:
            print(f"[WARN] No results to load from {results_path}")

    if not all_results:
        print("[WARN] No results available.")
        return

    # ══════════════════════════════════════════════════════════
    #  Phase 2: Comparison videos for failures
    # ══════════════════════════════════════════════════════════
    if not args.skip_compare_videos and args.orig_root:
        print(f"\n{'='*80}")
        print(f"  PHASE 2: Comparison videos for broken demos")
        print(f"{'='*80}")
        sys.stdout.flush()
        generate_comparison_videos(all_results, suite_root, args.orig_root)

    # ══════════════════════════════════════════════════════════
    #  Phase 3: Aggregation + Report
    # ══════════════════════════════════════════════════════════
    if not args.skip_report:
        print(f"\n{'='*80}")
        print(f"  PHASE 3: Aggregation & Report")
        print(f"{'='*80}")
        sys.stdout.flush()
        aggregate_results(all_results, suite_root, args.orig_root)

    print(f"\n[Pipeline] LIBERO-90 humanized suite complete!")
    print(f"  Suite root: {suite_root}")
    print(f"  Results: {os.path.join(suite_root, 'results.json')}")
    print(f"  Aggregate: {os.path.join(suite_root, 'aggregate')}/")


if __name__ == "__main__":
    main()
