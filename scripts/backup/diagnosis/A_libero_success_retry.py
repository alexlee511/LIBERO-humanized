#!/usr/bin/env python3
"""
A_libero_success_retry.py
=========================
Unified Monte-Carlo retry test for original or humanized LIBERO demos.

Steps:
  cycle   – For each of N cycles × 500 demos:
             replay with up to --max_retries attempts, recording which attempt
             succeeded. Save per-cycle intermediate JSON files.
  combine – Reload saved cycle data + HL metrics, compute reports at ALL
             thresholds 1..max_retries, generate txt report + plots.

Both steps run by default (--steps cycle combine).

Scoring rules:
  - Original demos:   use the LOWEST  unified_score across retries (conservative)
  - Humanized demos:  use the BEST    unified_score across retries (optimistic)

Output files:
  cycle_N.json             Per-cycle raw results
  cycle_test_results.json  Full reports at all thresholds
  report.txt               Formatted text report
  overall_sr.png           Overall SR bar chart vs max retries
  per_task_sr.png          Per-task grouped SR bar chart vs max retries

Usage examples:
  # Original demos, 10 cycles, up to 10 retries, report at 3/5/10
  python A_libero_success_retry.py \\
      --mode original \\
      --suite libero_10 \\
      --max_retries 10 --cycles 10 --parallel 30 \\
      --report_at 3 5 10 \\
      --output_dir result/cycle_test_orig

  # Humanized V14 demos, 10 cycles, up to 10 retries
  python A_libero_success_retry.py \\
      --mode humanized \\
      --input_dir result/v14_test/v14 \\
      --suite libero_10 \\
      --max_retries 10 --cycles 10 --parallel 30 \\
      --report_at 3 5 10 \\
      --output_dir result/cycle_test_v14 \\
      --hl_json result/v14_test/v14_results.json \\
      --hl_key best \\
      --replay_args "--kp_overshoot 3.5 --clip_margin 200 --inner_kp 120 --use_feedforward --per_joint_lead --init_humanized_pose --per_joint_kp --substep_interp 5"

  # Re-run combine only (to regenerate txt/plots with auto-detected HL)
  python A_libero_success_retry.py \\
      --mode original \\
      --output_dir result/cycle_test_orig \\
      --steps combine
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

PYTHON = sys.executable
SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

TASK_MAP = {
    "KS3":  "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KS4":  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6":  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KS8":  "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LR1":  "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LR2a": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LR2b": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LR5":  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LR6":  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "SS1":  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
}
ALL_TASKS = ["KS3", "KS4", "KS6", "KS8", "LR1", "LR2a", "LR2b", "LR5", "LR6", "SS1"]
DATASET_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", "libero_10")


# ═══════════════════════════════════════════════════════════════════
#  HL JSON loading
# ═══════════════════════════════════════════════════════════════════

# Reverse map: full task name -> short key
TASK_REVERSE = {v: k for k, v in TASK_MAP.items()}


def _tag_to_task_demo(tag):
    """Parse tag like 'KS3_d5' or 'KS3_d05' -> ('KS3', 5)."""
    parts = tag.rsplit("_d", 1)
    if len(parts) == 2:
        return parts[0], int(parts[1])
    return None, None


def load_hl_json(path):
    """
    Load pre-computed HL metrics from JSON.
    Supports two formats:
      1. List of {tag: "KS3_d0", metrics_sim: {...}} (orig_eval_results.json style)
      2. List of {task: "KS3", demo: 0, metrics_sim: {...}} (v14_results.json style)
    Returns dict: (task_short, demo_idx) -> metrics_dict
    """
    with open(path) as f:
        data = json.load(f)

    result = {}
    for item in data:
        ms = item.get("metrics_sim")
        if not ms:
            continue

        # Try format 1: tag-based
        if "tag" in item:
            task_short, demo_idx = _tag_to_task_demo(item["tag"])
            if task_short is not None:
                result[(task_short, demo_idx)] = ms
                continue

        # Try format 2: task+demo
        if "task" in item and "demo" in item:
            task_short = item["task"]
            demo_idx = int(item["demo"])
            result[(task_short, demo_idx)] = ms
            continue

    return result


def load_hl_csv(path):
    """
    Load pre-computed HL metrics from all_scores.csv (humanized suite format).
    CSV columns: task, demo_idx, HJL, MJE, SOAq, SOAx, EEA, UNIFIED, noMJE, success, OVERALL
    Returns dict: (task_short, demo_idx) -> metrics_dict
    """
    import csv
    result = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_task = row["task"]
            demo_idx = int(row["demo_idx"])
            task_short = TASK_REVERSE.get(full_task)
            if task_short is None:
                continue
            ms = {
                "m_HJL": float(row["HJL"]),
                "m_MJE": float(row["MJE"]),
                "m_SOAq": float(row["SOAq"]),
                "m_SOAx": float(row["SOAx"]),
                "m_EEA": float(row["EEA"]),
                "unified_score": float(row["UNIFIED"]),
                "unified_noMJE": float(row["noMJE"]),
            }
            result[(task_short, demo_idx)] = ms
    return result


def auto_detect_hl(mode, input_dir, suite, suite_name=None):
    """Try to auto-detect HL metrics file from well-known paths.
    Returns (path, format) or (None, None)."""
    candidates = []
    if mode == "original":
        candidates.append((os.path.join(SCRIPTS_DIR, "result", "original_npz",
                                        suite, "aggregate", "orig_eval_results.json"), "json"))
    elif mode == "humanized":
        # input_dir is typically the humanized suite root (contains tasks directly)
        if input_dir:
            for base in [input_dir, os.path.dirname(input_dir)]:
                candidates.append((os.path.join(base, "aggregate", "all_scores.csv"), "csv"))
                candidates.append((os.path.join(base, "aggregate", "orig_eval_results.json"), "json"))
        # Also try well-known humanized_npz location
        sn = suite_name or f"{suite}_humanized"
        candidates.append((os.path.join(SCRIPTS_DIR, "result", "humanized_npz",
                                        sn, "aggregate", "all_scores.csv"), "csv"))
    for path, fmt in candidates:
        if os.path.isfile(path):
            return path, fmt
    return None, None


def load_hl_auto(path, fmt):
    """Load HL metrics from a file with known format."""
    if fmt == "json":
        return load_hl_json(path)
    elif fmt == "csv":
        return load_hl_csv(path)
    return {}


# ═══════════════════════════════════════════════════════════════════
#  HL metric evaluation (imported from A_human_likeness_evaluate.py)
# ═══════════════════════════════════════════════════════════════════

def evaluate_sim_npz(sim_npz_path, suite="libero_10"):
    """
    Evaluate HL metrics on a humanized_sim.npz file.
    Returns dict with m_HJL, m_MJE, m_SOAq, m_SOAx, m_EEA, unified_score, unified_noMJE.
    Returns None on failure.
    """
    try:
        sys.path.insert(0, SCRIPTS_DIR)
        from A_human_likeness_evaluate import (
            evaluate_trajectory, unwrap_mujoco, METRIC_KEYS,
            WEIGHTS, WEIGHTS_NO_MJE,
        )
        import mujoco as _mj
        from libero.libero.benchmark import get_benchmark
        from libero.libero.envs.env_wrapper import ControlEnv

        data_npz = np.load(sim_npz_path, allow_pickle=True)
        js_sim = data_npz["joint_states_sim"].astype(np.float32)

        # Get task name
        if "task_name" in data_npz:
            tn = data_npz["task_name"]
            task_name = tn.item() if hasattr(tn, "item") else str(tn)
        else:
            return None

        B = get_benchmark(suite)()
        task_names = B.get_task_names()
        task_idx = None
        for i, n in enumerate(task_names):
            if n == task_name or n.lower() == task_name.lower():
                task_idx = i
                break
        if task_idx is None:
            return None

        bddl = B.get_task_bddl_file_path(task_idx)
        env = ControlEnv(
            bddl_file_name=bddl, robots=["Panda"],
            controller="JOINT_POSITION", has_renderer=False,
            use_camera_obs=False, horizon=1000, ignore_done=True,
            hard_reset=True,
        )
        sim = env.sim
        model, mj_data = unwrap_mujoco(sim)
        shoulder_id = _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, "robot0_link1")
        elbow_id = _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, "robot0_link4")
        wrist_id = _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, "robot0_link7")
        qpos_adrs = [sim.model.get_joint_qpos_addr(f"robot0_joint{j}") for j in range(1, 8)]
        dt = 1.0 / 20.0  # control_freq=20

        raw, norm, unified, unified_noMJE, diag = evaluate_trajectory(
            js_sim, model, mj_data, shoulder_id, elbow_id, wrist_id,
            qpos_adrs, dt, label="eval",
        )
        env.close()

        avg_norm = {k: float(np.mean(norm[k])) for k in METRIC_KEYS}
        return {
            "m_HJL": avg_norm["HJL"],
            "m_MJE": avg_norm["MJE"],
            "m_SOAq": avg_norm["SOAq"],
            "m_SOAx": avg_norm["SOAx"],
            "m_EEA": avg_norm["EEA"],
            "unified_score": float(np.mean(unified)),
            "unified_noMJE": float(np.mean(unified_noMJE)),
        }
    except Exception as e:
        print(f"  [EVAL ERROR] {sim_npz_path}: {e}", flush=True)
        return None


# ═══════════════════════════════════════════════════════════════════
#  Path helpers
# ═══════════════════════════════════════════════════════════════════

def hdf5_path(task_short):
    return os.path.join(DATASET_DIR, f"{TASK_MAP[task_short]}_demo.hdf5")


def check_success(filepath):
    if not os.path.isfile(filepath):
        return False
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return False


# ═══════════════════════════════════════════════════════════════════
#  Replay functions
# ═══════════════════════════════════════════════════════════════════

def replay_demo(task_short, demo_idx, max_retries, cycle_id, mode, input_dir,
                extra_replay_args, tmp_dir, evaluate_hl):
    """
    Replay one demo up to max_retries times.
    Returns:
      {
        "success_at": int or None (1-based attempt number of first success, None = all failed),
        "metrics": list of (attempt_num, metrics_dict) for successful attempts
      }
    """
    tag = f"c{cycle_id}_{task_short}_d{demo_idx}"
    tmp = os.path.join(tmp_dir, tag)
    result = {"success_at": None, "metrics": []}

    for attempt in range(1, max_retries + 1):
        # Clean tmp for this attempt
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)

        # Build command
        cmd = [
            PYTHON, "A_libero_joint_replay.py",
            "--hdf5", hdf5_path(task_short),
            "--suite", "libero_10",
            "--demo_idx", str(demo_idx),
            "--control_freq", "20",
            "--speed", "1.0",
            "--out_success_dir", tmp,
            "--no_save_views",
            "--no_collect_obs",
        ]

        if mode == "humanized":
            # Add humanized NPZ path
            # Try direct: {input_dir}/{task}_demo/humanized_demo/...
            # Fallback:   {input_dir}/{suite}/{task}_demo/humanized_demo/...
            full_task = TASK_MAP[task_short]
            demo_subpath = os.path.join(
                f"{full_task}_demo", "humanized_demo",
                f"demo_{demo_idx:02d}", "humanized.npz"
            )
            direct = os.path.join(input_dir, demo_subpath)
            via_suite = os.path.join(input_dir, "libero_10", demo_subpath)
            humanized_npz = direct if os.path.isfile(direct) else via_suite
            cmd.extend(["--humanized_npz", humanized_npz])

        # Add extra replay args
        cmd.extend(extra_replay_args)

        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                           cwd=SCRIPTS_DIR)
        except subprocess.TimeoutExpired:
            continue

        sf = os.path.join(tmp, f"success_demo_{demo_idx}.txt")
        if check_success(sf):
            if result["success_at"] is None:
                result["success_at"] = attempt

            # Evaluate HL metrics on this successful replay
            if evaluate_hl:
                sim_npz = os.path.join(tmp, "humanized_sim.npz")
                if os.path.isfile(sim_npz):
                    metrics = evaluate_sim_npz(sim_npz)
                    if metrics is not None:
                        result["metrics"].append((attempt, metrics))

            # After first success: stop (HL evaluated once is enough)
            shutil.rmtree(tmp, ignore_errors=True)
            return result

    # All attempts failed
    shutil.rmtree(tmp, ignore_errors=True)
    return result


def run_one_cycle(cycle_id, max_retries, parallel, mode, input_dir,
                  extra_replay_args, tmp_dir, evaluate_hl):
    """Run one full cycle of 500 demos. Returns dict of {(task, demo): result_dict}."""
    results = {}
    demos = [(t, d) for t in ALL_TASKS for d in range(50)]

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futs = {}
        for t, d in demos:
            fut = pool.submit(replay_demo, t, d, max_retries, cycle_id,
                              mode, input_dir, extra_replay_args, tmp_dir,
                              evaluate_hl)
            futs[fut] = (t, d)

        done = 0
        for fut in as_completed(futs):
            t, d = futs[fut]
            try:
                results[(t, d)] = fut.result()
            except Exception as e:
                print(f"  [ERROR] {t}_d{d}: {e}", flush=True)
                results[(t, d)] = {"success_at": None, "metrics": []}
            done += 1
            if done % 50 == 0:
                n_ok = sum(1 for v in results.values() if v["success_at"] is not None)
                print(f"  Cycle {cycle_id}: {done}/500 done, {n_ok} success so far",
                      flush=True)

    return results


# ═══════════════════════════════════════════════════════════════════
#  Report generation
# ═══════════════════════════════════════════════════════════════════

def compute_report(all_cycles, report_thresholds, mode, evaluate_hl,
                   hl_metrics_map=None):
    """
    Compute per-threshold success rates and combined scores.

    For each threshold K:
      - A demo succeeds if success_at <= K
      - HL score comes from:
        (a) pre-loaded hl_metrics_map (if provided), or
        (b) live-evaluated metrics from replay

    When using hl_metrics_map: HL is a fixed per-demo property (not retry-dependent).
    """
    reports = {}

    for K in report_thresholds:
        task_cycle_counts = {t: [] for t in ALL_TASKS}
        task_cycle_metrics = {t: [] for t in ALL_TASKS}

        for cycle_results in all_cycles:
            task_counts = {t: 0 for t in ALL_TASKS}
            task_metric_list = {t: [] for t in ALL_TASKS}

            for (t, d), result in cycle_results.items():
                success = result["success_at"] is not None and result["success_at"] <= K
                if success:
                    task_counts[t] += 1

                    # Get HL metrics
                    if hl_metrics_map and (t, d) in hl_metrics_map:
                        task_metric_list[t].append(hl_metrics_map[(t, d)])
                    elif evaluate_hl and result["metrics"]:
                        valid_metrics = [
                            m for attempt_num, m in result["metrics"]
                            if attempt_num <= K
                        ]
                        if valid_metrics:
                            if mode == "original":
                                best = min(valid_metrics, key=lambda m: m["unified_score"])
                            else:
                                best = max(valid_metrics, key=lambda m: m["unified_score"])
                            task_metric_list[t].append(best)

            for t in ALL_TASKS:
                task_cycle_counts[t].append(task_counts[t])
                if task_metric_list[t]:
                    avg_uni = np.mean([m["unified_score"] for m in task_metric_list[t]])
                    avg_noMJE = np.mean([m["unified_noMJE"] for m in task_metric_list[t]])
                    avg_metrics = {}
                    for key in ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
                                "unified_score", "unified_noMJE"]:
                        avg_metrics[key] = float(np.mean([m[key] for m in task_metric_list[t]]))
                    task_cycle_metrics[t].append(avg_metrics)

        # Aggregate
        task_stats = {}
        for t in ALL_TASKS:
            counts = task_cycle_counts[t]
            rates = [c / 50.0 for c in counts]
            task_stats[t] = {
                "mean_sr": float(np.mean(rates)),
                "std_sr": float(np.std(rates)),
                "per_cycle_count": counts,
                "per_cycle_sr": [float(r) for r in rates],
            }
            if task_cycle_metrics[t]:
                all_m = task_cycle_metrics[t]
                avg = {}
                for key in ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
                            "unified_score", "unified_noMJE"]:
                    avg[key] = float(np.mean([m[key] for m in all_m]))
                task_stats[t]["hl_metrics"] = avg

        # Per-task COMBINED score = task_mean_SR * task_UNIFIED
        for t in ALL_TASKS:
            if "hl_metrics" in task_stats[t]:
                task_stats[t]["combined_score"] = (
                    task_stats[t]["mean_sr"] * task_stats[t]["hl_metrics"]["unified_score"]
                )

        overall_counts = [sum(task_cycle_counts[t][c] for t in ALL_TASKS)
                          for c in range(len(all_cycles))]
        overall_rates = [c / 500.0 for c in overall_counts]

        overall = {
            "mean_sr": float(np.mean(overall_rates)),
            "std_sr": float(np.std(overall_rates)),
            "per_cycle_count": overall_counts,
            "per_cycle_sr": [float(r) for r in overall_rates],
        }

        # Overall HL: average of per-task averages
        all_uni = [task_stats[t]["hl_metrics"]["unified_score"]
                   for t in ALL_TASKS if "hl_metrics" in task_stats[t]]
        all_noMJE = [task_stats[t]["hl_metrics"]["unified_noMJE"]
                     for t in ALL_TASKS if "hl_metrics" in task_stats[t]]
        if all_uni:
            overall["hl_unified"] = float(np.mean(all_uni))
            overall["hl_noMJE"] = float(np.mean(all_noMJE))
            overall["SxU"] = overall["mean_sr"] * overall["hl_unified"]
            overall["SxN"] = overall["mean_sr"] * overall["hl_noMJE"]
            # COMBINED = mean of per-task (SR * UNIFIED)
            all_combined = [task_stats[t]["combined_score"]
                            for t in ALL_TASKS if "combined_score" in task_stats[t]]
            if all_combined:
                overall["combined_score"] = float(np.mean(all_combined))

        reports[K] = {"overall": overall, "per_task": task_stats}

    return reports


def print_report(reports, mode):
    """Print formatted comparison report."""
    thresholds = sorted(reports.keys())

    print(f"\n{'='*80}")
    print(f"SUCCESS RATE & COMBINED SCORE COMPARISON")
    print(f"Mode: {mode}")
    print(f"{'='*80}")

    # Overall comparison table
    print(f"\n{'Metric':<20}", end="")
    for K in thresholds:
        print(f"  {'≤'+str(K)+' retry':>12}", end="")
    print()
    print("-" * (20 + 14 * len(thresholds)))

    # Mean SR
    print(f"{'Mean SR':<20}", end="")
    for K in thresholds:
        sr = reports[K]["overall"]["mean_sr"]
        print(f"  {sr*100:>11.1f}%", end="")
    print()

    # Std SR
    print(f"{'Std SR':<20}", end="")
    for K in thresholds:
        std = reports[K]["overall"]["std_sr"]
        print(f"  {std*100:>11.1f}%", end="")
    print()

    # HL unified
    has_hl = "hl_unified" in reports[thresholds[0]]["overall"]
    if has_hl:
        print(f"{'HL Unified':<20}", end="")
        for K in thresholds:
            u = reports[K]["overall"].get("hl_unified", 0)
            print(f"  {u:>12.4f}", end="")
        print()

        print(f"{'SxU':<20}", end="")
        for K in thresholds:
            sxu = reports[K]["overall"].get("SxU", 0)
            print(f"  {sxu:>12.4f}", end="")
        print()

        print(f"{'SxN':<20}", end="")
        for K in thresholds:
            sxn = reports[K]["overall"].get("SxN", 0)
            print(f"  {sxn:>12.4f}", end="")
        print()

        print(f"{'COMBINED':<20}", end="")
        for K in thresholds:
            comb = reports[K]["overall"].get("combined_score", 0)
            print(f"  {comb:>12.4f}", end="")
        print()

    # Per-cycle counts
    for K in thresholds:
        counts = reports[K]["overall"]["per_cycle_count"]
        print(f"\n  ≤{K} retry per-cycle: {counts}")

    # Per-task table
    print(f"\n{'='*80}")
    print(f"PER-TASK BREAKDOWN")
    print(f"{'='*80}")

    for K in thresholds:
        r = reports[K]
        print(f"\n--- ≤{K} retries ---")
        if has_hl:
            print(f"{'Task':<8} {'SR':>8} {'±':>6} {'UNI':>8} {'SxU':>8}  Counts")
            print("-" * 70)
            for t in ALL_TASKS:
                ts = r["per_task"][t]
                sr = ts["mean_sr"]
                std = ts["std_sr"]
                uni = ts.get("hl_metrics", {}).get("unified_score", 0)
                sxu = sr * uni if uni else 0
                counts = ts["per_cycle_count"]
                print(f"{t:<8} {sr*100:>7.1f}% {std*100:>5.1f}% {uni:>8.4f} {sxu:>8.4f}  {counts}")
        else:
            print(f"{'Task':<8} {'SR':>8} {'±':>6}  Counts")
            print("-" * 60)
            for t in ALL_TASKS:
                ts = r["per_task"][t]
                sr = ts["mean_sr"]
                std = ts["std_sr"]
                counts = ts["per_cycle_count"]
                print(f"{t:<8} {sr*100:>7.1f}% {std*100:>5.1f}%  {counts}")

    # Full HL breakdown for each threshold
    if has_hl:
        print(f"\n{'='*80}")
        print(f"FULL HL METRICS PER THRESHOLD")
        print(f"{'='*80}")
        hl_keys = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA", "unified_score", "unified_noMJE"]
        hl_labels = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"]

        for K in thresholds:
            r = reports[K]
            print(f"\n--- ≤{K} retries ---")
            header = f"{'Task':<8}" + "".join(f"{l:>10}" for l in hl_labels)
            print(header)
            print("-" * len(header))
            avg_vals = defaultdict(list)
            for t in ALL_TASKS:
                hl = r["per_task"][t].get("hl_metrics", {})
                row = f"{t:<8}"
                for mk, ml in zip(hl_keys, hl_labels):
                    v = hl.get(mk, 0)
                    row += f"{v:>10.4f}"
                    avg_vals[mk].append(v)
                print(row)
            print("-" * len(header))
            row = f"{'AVG':<8}"
            for mk in hl_keys:
                v = np.mean(avg_vals[mk]) if avg_vals[mk] else 0
                row += f"{v:>10.4f}"
            print(row)


def save_report(reports, config, output_dir):
    """Save reports to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    out = {
        "config": config,
        "reports": {},
    }
    for K, r in reports.items():
        out["reports"][str(K)] = r

    path = os.path.join(output_dir, "cycle_test_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════
#  Cycle data reload
# ═══════════════════════════════════════════════════════════════════

def load_cycles_from_dir(output_dir):
    """Reload all cycle_N.json files → list of {(task_short, demo_idx): result_dict}.
    Returns (all_cycles, max_retries) where max_retries is inferred from config."""
    import glob as _glob
    cycle_files = sorted(_glob.glob(os.path.join(output_dir, "cycle_*.json")))
    # Exclude cycle_test_results.json
    cycle_files = [f for f in cycle_files
                   if os.path.basename(f) != "cycle_test_results.json"]
    if not cycle_files:
        return [], 10

    all_cycles = []
    max_success_at = 1
    for cf in cycle_files:
        with open(cf) as f:
            data = json.load(f)
        results = {}
        for key, val in data["results"].items():
            task_short, demo_idx = _tag_to_task_demo(key)
            if task_short is None:
                continue
            results[(task_short, demo_idx)] = {
                "success_at": val["success_at"],
                "metrics": val.get("metrics", []),
            }
            if val["success_at"] is not None:
                max_success_at = max(max_success_at, val["success_at"])
        all_cycles.append(results)

    # Try to get max_retries from config
    cfg_path = os.path.join(output_dir, "cycle_test_results.json")
    max_retries = max_success_at
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        max_retries = cfg.get("config", {}).get("max_retries", max_success_at)
    return all_cycles, max_retries


# ═══════════════════════════════════════════════════════════════════
#  Text report
# ═══════════════════════════════════════════════════════════════════

def save_txt_report(reports, mode, output_dir, filename="report.txt"):
    """Write the formatted report to a text file (same content as print_report)."""
    import io
    buf = io.StringIO()
    _print_report_to(reports, mode, buf)
    txt = buf.getvalue()
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        f.write(txt)
    print(f"  Saved txt report: {path}")
    return path


def _print_report_to(reports, mode, out):
    """Write formatted report to a file-like object."""
    thresholds = sorted(reports.keys())
    W = out.write

    W(f"{'='*80}\n")
    W(f"SUCCESS RATE & COMBINED SCORE COMPARISON\n")
    W(f"Mode: {mode}\n")
    W(f"{'='*80}\n\n")

    W(f"{'Metric':<20}")
    for K in thresholds:
        W(f"  {'≤'+str(K)+' retry':>12}")
    W("\n")
    W("-" * (20 + 14 * len(thresholds)) + "\n")

    W(f"{'Mean SR':<20}")
    for K in thresholds:
        sr = reports[K]["overall"]["mean_sr"]
        W(f"  {sr*100:>11.1f}%")
    W("\n")

    W(f"{'Std SR':<20}")
    for K in thresholds:
        std = reports[K]["overall"]["std_sr"]
        W(f"  {std*100:>11.1f}%")
    W("\n")

    has_hl = "hl_unified" in reports[thresholds[0]]["overall"]
    if has_hl:
        W(f"{'HL Unified':<20}")
        for K in thresholds:
            u = reports[K]["overall"].get("hl_unified", 0)
            W(f"  {u:>12.4f}")
        W("\n")
        W(f"{'SxU':<20}")
        for K in thresholds:
            sxu = reports[K]["overall"].get("SxU", 0)
            W(f"  {sxu:>12.4f}")
        W("\n")
        W(f"{'SxN':<20}")
        for K in thresholds:
            sxn = reports[K]["overall"].get("SxN", 0)
            W(f"  {sxn:>12.4f}")
        W("\n")
        W(f"{'COMBINED':<20}")
        for K in thresholds:
            comb = reports[K]["overall"].get("combined_score", 0)
            W(f"  {comb:>12.4f}")
        W("\n")

    for K in thresholds:
        counts = reports[K]["overall"]["per_cycle_count"]
        W(f"\n  ≤{K} retry per-cycle: {counts}\n")

    W(f"\n{'='*80}\n")
    W(f"PER-TASK BREAKDOWN\n")
    W(f"{'='*80}\n")

    for K in thresholds:
        r = reports[K]
        W(f"\n--- ≤{K} retries ---\n")
        if has_hl:
            W(f"{'Task':<8} {'SR':>8} {'±':>6} {'UNI':>8} {'SxU':>8}  Counts\n")
            W("-" * 70 + "\n")
            for t in ALL_TASKS:
                ts = r["per_task"][t]
                sr = ts["mean_sr"]
                std = ts["std_sr"]
                uni = ts.get("hl_metrics", {}).get("unified_score", 0)
                sxu = sr * uni if uni else 0
                counts = ts["per_cycle_count"]
                W(f"{t:<8} {sr*100:>7.1f}% {std*100:>5.1f}% {uni:>8.4f} {sxu:>8.4f}  {counts}\n")
        else:
            W(f"{'Task':<8} {'SR':>8} {'±':>6}  Counts\n")
            W("-" * 60 + "\n")
            for t in ALL_TASKS:
                ts = r["per_task"][t]
                sr = ts["mean_sr"]
                std = ts["std_sr"]
                counts = ts["per_cycle_count"]
                W(f"{t:<8} {sr*100:>7.1f}% {std*100:>5.1f}%  {counts}\n")

    if has_hl:
        W(f"\n{'='*80}\n")
        W(f"FULL HL METRICS PER THRESHOLD\n")
        W(f"{'='*80}\n")
        hl_keys = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
                    "unified_score", "unified_noMJE"]
        hl_labels = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"]
        for K in thresholds:
            r = reports[K]
            W(f"\n--- ≤{K} retries ---\n")
            header = f"{'Task':<8}" + "".join(f"{l:>10}" for l in hl_labels)
            W(header + "\n")
            W("-" * len(header) + "\n")
            avg_vals = defaultdict(list)
            for t in ALL_TASKS:
                hl = r["per_task"][t].get("hl_metrics", {})
                row = f"{t:<8}"
                for mk in hl_keys:
                    v = hl.get(mk, 0)
                    row += f"{v:>10.4f}"
                    avg_vals[mk].append(v)
                W(row + "\n")
            W("-" * len(header) + "\n")
            row = f"{'AVG':<8}"
            for mk in hl_keys:
                v = np.mean(avg_vals[mk]) if avg_vals[mk] else 0
                row += f"{v:>10.4f}"
            W(row + "\n")


# ═══════════════════════════════════════════════════════════════════
#  Plots
# ═══════════════════════════════════════════════════════════════════

def plot_overall_sr(reports, output_dir, filename="overall_sr.png"):
    """Bar chart: x = retry threshold (1..max), y = mean SR%, with std error bars."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping plot_overall_sr")
        return
    thresholds = sorted(reports.keys())
    means = [reports[K]["overall"]["mean_sr"] * 100 for K in thresholds]
    stds = [reports[K]["overall"]["std_sr"] * 100 for K in thresholds]

    fig, ax = plt.subplots(figsize=(max(6, len(thresholds) * 0.8), 5))
    x = np.arange(len(thresholds))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color="#4C72B0", edgecolor="black",
                  linewidth=0.5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in thresholds])
    ax.set_xlabel("Max Retries Allowed")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Overall Success Rate vs Max Retries")
    ax.set_ylim(0, 105)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 1.5, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {path}")


def plot_per_task_sr(reports, output_dir, filename="per_task_sr.png"):
    """Grouped bar chart: per-task SR at each threshold, with std error bars."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping plot_per_task_sr")
        return
    thresholds = sorted(reports.keys())
    n_tasks = len(ALL_TASKS)
    n_thresh = len(thresholds)

    fig, ax = plt.subplots(figsize=(max(10, n_tasks * n_thresh * 0.4), 6))
    x = np.arange(n_tasks)
    width = 0.8 / n_thresh
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_thresh, 1)))

    for i, K in enumerate(thresholds):
        means = [reports[K]["per_task"][t]["mean_sr"] * 100 for t in ALL_TASKS]
        stds = [reports[K]["per_task"][t]["std_sr"] * 100 for t in ALL_TASKS]
        offset = (i - (n_thresh - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2, label=f"≤{K}",
               color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Per-Task Success Rate vs Max Retries")
    ax.set_ylim(0, 105)
    ax.legend(title="Max Retries")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {path}")


def plot_per_task_hl(reports, output_dir, filename="per_task_hl.png"):
    """Bar chart of per-task UNIFIED (HL) score at the highest threshold."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping plot_per_task_hl")
        return
    max_K = max(reports.keys())
    r = reports[max_K]
    vals = []
    for t in ALL_TASKS:
        hl = r["per_task"][t].get("hl_metrics", {})
        vals.append(hl.get("unified_score", 0))
    if all(v == 0 for v in vals):
        print("  [WARN] No HL data available, skipping plot_per_task_hl")
        return

    fig, ax = plt.subplots(figsize=(max(8, len(ALL_TASKS) * 0.8), 5))
    x = np.arange(len(ALL_TASKS))
    colors = plt.cm.Set2(np.linspace(0, 1, len(ALL_TASKS)))
    bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("UNIFIED Score")
    ax.set_title(f"Per-Task Human-Likeness (UNIFIED) — threshold ≤{max_K}")
    ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {path}")


def plot_combined_vs_retries(reports, output_dir, filename="combined_score.png"):
    """Bar chart: x = retry threshold, y = COMBINED = mean(task_SR * task_UNIFIED)."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping plot_combined_vs_retries")
        return
    thresholds = sorted(reports.keys())
    vals = [reports[K]["overall"].get("combined_score", 0) for K in thresholds]
    if all(v == 0 for v in vals):
        print("  [WARN] No COMBINED data, skipping plot_combined_vs_retries")
        return

    fig, ax = plt.subplots(figsize=(max(6, len(thresholds) * 0.8), 5))
    x = np.arange(len(thresholds))
    bars = ax.bar(x, vals, color="#E07B39", edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in thresholds])
    ax.set_xlabel("Max Retries Allowed")
    ax.set_ylabel("COMBINED Score")
    ax.set_title("COMBINED Score (mean of task_SR × task_UNIFIED) vs Max Retries")
    ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {path}")


def plot_per_task_combined(reports, output_dir, filename="per_task_combined.png"):
    """Grouped bar chart: per-task COMBINED (SR * UNIFIED) at each threshold."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping plot_per_task_combined")
        return
    thresholds = sorted(reports.keys())
    # Check HL is available
    any_hl = any("hl_metrics" in reports[thresholds[-1]]["per_task"][t] for t in ALL_TASKS)
    if not any_hl:
        print("  [WARN] No HL data, skipping plot_per_task_combined")
        return

    n_tasks = len(ALL_TASKS)
    n_thresh = len(thresholds)

    fig, ax = plt.subplots(figsize=(max(10, n_tasks * n_thresh * 0.4), 6))
    x = np.arange(n_tasks)
    width = 0.8 / n_thresh
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_thresh, 1)))

    for i, K in enumerate(thresholds):
        vals = [reports[K]["per_task"][t].get("combined_score", 0) for t in ALL_TASKS]
        offset = (i - (n_thresh - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=f"≤{K}",
               color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("COMBINED Score (SR × UNIFIED)")
    ax.set_title("Per-Task COMBINED Score vs Max Retries")
    ax.legend(title="Max Retries")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {path}")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Monte-Carlo retry test for LIBERO demos (original or humanized)")
    ap.add_argument("--mode", choices=["original", "humanized"], required=True,
                    help="'original' = replay from HDF5; 'humanized' = replay from input_dir NPZ")
    ap.add_argument("--input_dir", default=None,
                    help="Root dir for humanized demos (e.g. result/v14_test/v14). "
                         "Required for --mode humanized.")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--suite_name", default=None,
                    help="Suite name for output_dir naming (e.g. libero_10_humanized, "
                         "libero_10_humanized_vbase_p21). "
                         "Default: '{suite}' for original, '{suite}_humanized' for humanized.")
    ap.add_argument("--max_retries", type=int, default=10,
                    help="Max retry attempts per demo per cycle")
    ap.add_argument("--report_at", type=int, nargs="+", default=[3, 5, 10],
                    help="Retry thresholds to report (e.g. 3 5 10)")
    ap.add_argument("--cycles", type=int, default=10,
                    help="Number of Monte-Carlo cycles")
    ap.add_argument("--parallel", type=int, default=30,
                    help="Number of parallel workers")
    ap.add_argument("--output_dir", default=None,
                    help="Directory to save results and report")
    ap.add_argument("--steps", nargs="+", default=["cycle", "combine"],
                    choices=["cycle", "combine"],
                    help="Steps to run. 'cycle' = Monte-Carlo replay cycles, "
                         "'combine' = reload results + HL scores, generate txt/plots. "
                         "Default: cycle combine")
    ap.add_argument("--evaluate_hl", action="store_true", default=False,
                    help="Evaluate HL metrics live on successful replays (slower)")
    ap.add_argument("--no_evaluate_hl", action="store_true",
                    help="Skip HL evaluation (faster, SR only)")
    ap.add_argument("--hl_json", default=None,
                    help="Pre-computed HL metrics JSON or CSV file. "
                         "JSON: list of {tag, metrics_sim{...}} or {task, demo, metrics_sim{...}}. "
                         "CSV: all_scores.csv with task,demo_idx,HJL,... columns.")
    ap.add_argument("--hl_key", choices=["best", "lowest"], default=None,
                    help="How to pick HL score when using --hl_json. "
                         "'best' for humanized (use highest unified_score), "
                         "'lowest' for original (use lowest). "
                         "Auto-set based on --mode if not specified.")
    ap.add_argument("--replay_args", type=str, default="",
                    help="Extra args passed to A_libero_joint_replay.py "
                         "(space-separated string, e.g. '--kp_overshoot 3.5 --clip_margin 200')")
    args = ap.parse_args()

    if args.no_evaluate_hl:
        args.evaluate_hl = False

    if "cycle" in args.steps and args.mode == "humanized" and args.input_dir is None:
        ap.error("--input_dir required for --mode humanized when running cycle step")

    # Auto-set hl_key based on mode
    if args.hl_key is None:
        args.hl_key = "lowest" if args.mode == "original" else "best"

    # Validate report_at
    for k in args.report_at:
        if k > args.max_retries:
            ap.error(f"--report_at {k} exceeds --max_retries {args.max_retries}")

    # Parse extra replay args
    extra_replay_args = args.replay_args.split() if args.replay_args.strip() else []

    # Auto-compute suite_name if not given
    if args.suite_name is None:
        if args.mode == "original":
            args.suite_name = args.suite
        else:
            args.suite_name = f"{args.suite}_humanized"

    # Default output dir: result/cycle_test_{mode}/{suite_name}
    if args.output_dir is None:
        args.output_dir = os.path.join(SCRIPTS_DIR, "result",
                                       f"cycle_test_{args.mode}",
                                       args.suite_name)

    os.makedirs(args.output_dir, exist_ok=True)

    # ═══════════════════════════════════════════
    #  Step: cycle
    # ═══════════════════════════════════════════
    if "cycle" in args.steps:
        tmp_dir = os.path.join(SCRIPTS_DIR, "result", "tmp",
                               f"cycle_test_{args.mode}")
        os.makedirs(tmp_dir, exist_ok=True)

        config = {
            "mode": args.mode,
            "input_dir": args.input_dir,
            "suite": args.suite,
            "max_retries": args.max_retries,
            "report_at": sorted(args.report_at),
            "cycles": args.cycles,
            "parallel": args.parallel,
            "evaluate_hl": args.evaluate_hl,
            "hl_json": args.hl_json,
            "hl_key": args.hl_key,
            "extra_replay_args": extra_replay_args,
        }

        # Load pre-computed HL metrics if provided (for cycle-time scoring)
        hl_metrics_map = None
        if args.hl_json and os.path.isfile(args.hl_json):
            if args.hl_json.endswith(".csv"):
                hl_metrics_map = load_hl_csv(args.hl_json)
            else:
                hl_metrics_map = load_hl_json(args.hl_json)
            print(f"Loaded {len(hl_metrics_map)} HL metrics from {args.hl_json}")
        elif args.hl_json:
            print(f"[WARN] HL JSON not found: {args.hl_json}")

        print(f"Cycle test: {args.cycles} cycles, {args.max_retries} max retries, "
              f"{args.parallel} parallel")
        print(f"Mode: {args.mode}" +
              (f", input_dir: {args.input_dir}" if args.input_dir else ""))
        print(f"Report at: {sorted(args.report_at)} retries")
        print(f"Evaluate HL: {args.evaluate_hl}" +
              (f" (from {args.hl_json})" if hl_metrics_map else
               " (live)" if args.evaluate_hl else ""))
        print(f"Extra replay args: {extra_replay_args}")
        print(f"Output: {args.output_dir}")
        print(f"{'='*70}")

        # Run cycles
        all_cycles = []
        for c in range(1, args.cycles + 1):
            t0 = time.time()
            print(f"\n--- Cycle {c}/{args.cycles} ---", flush=True)
            results = run_one_cycle(
                c, args.max_retries, args.parallel,
                args.mode, args.input_dir, extra_replay_args,
                tmp_dir, args.evaluate_hl,
            )
            dt = time.time() - t0

            n_ok = sum(1 for v in results.values() if v["success_at"] is not None)
            print(f"  Cycle {c} done: {n_ok}/500 ({100*n_ok/500:.1f}%) in {dt:.0f}s",
                  flush=True)
            for t in ALL_TASKS:
                ok = sum(1 for (tk, d), v in results.items()
                         if tk == t and v["success_at"] is not None)
                print(f"    {t:5s}: {ok}/50", flush=True)

            all_cycles.append(results)

            # Save intermediate cycle file
            cycle_data = {
                "cycle": c,
                "results": {
                    f"{t}_d{d}": {
                        "success_at": v["success_at"],
                        "metrics": [(a, m) for a, m in v["metrics"]],
                    }
                    for (t, d), v in results.items()
                },
                "total_success": n_ok,
                "elapsed_s": dt,
            }
            intermediate_path = os.path.join(args.output_dir, f"cycle_{c}.json")
            with open(intermediate_path, "w") as f:
                json.dump(cycle_data, f, indent=2)

        # Compute and save report at --report_at thresholds
        print(f"\n{'='*70}")
        print("COMPUTING REPORTS")
        print(f"{'='*70}")

        reports = compute_report(all_cycles, sorted(args.report_at),
                                 args.mode, args.evaluate_hl,
                                 hl_metrics_map=hl_metrics_map)
        print_report(reports, args.mode)
        save_report(reports, config, args.output_dir)

        # Clean up tmp
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # ═══════════════════════════════════════════
    #  Step: combine
    # ═══════════════════════════════════════════
    if "combine" in args.steps:
        print(f"\n{'='*70}")
        print("COMBINE: reload cycles + HL → txt report + plots")
        print(f"{'='*70}")

        # Reload cycle data
        all_cycles, saved_max_retries = load_cycles_from_dir(args.output_dir)
        if not all_cycles:
            print("[ERROR] No cycle_N.json files found in", args.output_dir)
            return
        max_retries = args.max_retries if "cycle" in args.steps else saved_max_retries
        print(f"  Loaded {len(all_cycles)} cycles, max_retries={max_retries}")

        # Load HL metrics: explicit --hl_json > auto-detect
        hl_metrics_map = None
        hl_source = None
        if args.hl_json:
            hl_path = args.hl_json
            if os.path.isfile(hl_path):
                if hl_path.endswith(".csv"):
                    hl_metrics_map = load_hl_csv(hl_path)
                else:
                    hl_metrics_map = load_hl_json(hl_path)
                hl_source = hl_path
        else:
            hl_path, hl_fmt = auto_detect_hl(args.mode, args.input_dir,
                                               args.suite, args.suite_name)
            if hl_path:
                hl_metrics_map = load_hl_auto(hl_path, hl_fmt)
                hl_source = hl_path

        if hl_metrics_map:
            print(f"  Loaded {len(hl_metrics_map)} HL metrics from {hl_source}")
        else:
            print("  [WARN] No HL metrics found — reports will be SR-only")

        # Compute reports at ALL thresholds 1..max_retries
        all_thresholds = list(range(1, max_retries + 1))
        reports = compute_report(all_cycles, all_thresholds,
                                 args.mode, False,
                                 hl_metrics_map=hl_metrics_map)

        # Print summary at --report_at thresholds only
        summary_reports = {K: reports[K] for K in sorted(args.report_at) if K in reports}
        print_report(summary_reports, args.mode)

        # Save full results JSON
        cfg_path = os.path.join(args.output_dir, "cycle_test_results.json")
        config = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                config = json.load(f).get("config", {})
        config["hl_source"] = hl_source
        save_report(reports, config, args.output_dir)

        # Save txt report (all thresholds)
        save_txt_report(reports, args.mode, args.output_dir)

        # Generate plots (all thresholds)
        plot_overall_sr(reports, args.output_dir)
        plot_per_task_sr(reports, args.output_dir)
        plot_per_task_hl(reports, args.output_dir)
        plot_combined_vs_retries(reports, args.output_dir)
        plot_per_task_combined(reports, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
