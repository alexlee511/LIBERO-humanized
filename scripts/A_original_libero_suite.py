#!/usr/bin/env python3
"""
A_original_libero_suite.py
═══════════════════════════════════════════════════════════════
Replay and evaluate human-likeness of **original** (un-humanized) demos
for a LIBERO suite.

For every demo in the chosen suite:
  1. Replay the original HDF5 demo through A_libero_joint_replay.py
     (no --humanized_npz → robot replays original joint trajectory)
  2. Evaluate HL metrics via A_human_likeness_evaluate.py
     (HJL, MJE, SOAq, SOAx, EEA, UNIFIED, noMJE)

After all demos:
  3. Aggregate per-task and suite-level results (CSV, summary, plots)

Directory structure:
    {output_root}/                         ← e.g. result/original_npz
    └── {suite}/                           ← e.g. libero_10
        ├── {task_name}_demo/
        │   ├── original_demo/
        │   │   └── demo_XX/
        │   │       ├── original_sim.npz   ← replay output
        │   │       ├── success_demo_XX.txt
        │   │       └── obs/               ← agentview/, eye_in_hand/
        │   ├── eval/
        │   │   └── demo_XX/
        │   │       └── eval_sim/          ← HL evaluation output
        │   └── video/
        │       └── demo_XX_replay_joint.mp4
        └── aggregate/
            ├── all_scores.csv
            ├── summary.txt
            ├── success_record.txt
            ├── overall_compare_bar.png
            ├── per_task_overall.png
            └── orig_eval_results.json

Usage:
    # Full suite processing (replay + eval + aggregate)
    python A_original_libero_suite.py --suite libero_10

    # Only aggregate (all demos already processed)
    python A_original_libero_suite.py --suite libero_10 --steps aggregate

    # Only specific tasks
    python A_original_libero_suite.py --suite libero_10 --task KS3 SS1

    # Custom output root
    python A_original_libero_suite.py --suite libero_10 --output_root result/original_npz
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import textwrap
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
DATASETS_DIR_DEFAULT = os.path.join(os.path.dirname(SCRIPTS_DIR), "libero", "datasets")

VALID_SUITES = ["libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial"]
DEFAULT_SAVE_VIEWS = []

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]
WEIGHTS = {"HJL": 0.16, "MJE": 0.48, "SOAq": 0.12, "SOAx": 0.12, "EEA": 0.12}

TASK_SHORT = {
    'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it': 'KS3',
    'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it': 'KS4',
    'KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it': 'KS6',
    'KITCHEN_SCENE8_put_both_moka_pots_on_the_stove': 'KS8',
    'LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket': 'LR1',
    'LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket': 'LR2a',
    'LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket': 'LR2b',
    'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate': 'LR5',
    'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate': 'LR6',
    'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy': 'SS1',
}
SHORT_TO_FULL = {v: k for k, v in TASK_SHORT.items()}


def get_task_label(task_name):
    return TASK_SHORT.get(task_name, task_name)


def format_plot_label(task_name, width=30):
    if task_name == "AVG":
        return task_name

    label = task_name.replace("_", " ")
    lines = textwrap.wrap(label, width=width,
                          break_long_words=False,
                          break_on_hyphens=False)
    if len(lines) <= 2:
        return "\n".join(lines)
    return f"{lines[0]}\n{' '.join(lines[1:])}"


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def infer_task_name(hdf5_path):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[:-len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[:-len(".hdf5")]
    return base


def discover_tasks(suite, datasets_dir):
    suite_dir = os.path.join(datasets_dir, suite)
    if not os.path.isdir(suite_dir):
        print(f"[ERROR] Suite directory not found: {suite_dir}")
        sys.exit(1)
    hdf5s = sorted(glob.glob(os.path.join(suite_dir, "*_demo.hdf5")))
    if not hdf5s:
        print(f"[ERROR] No *_demo.hdf5 files in {suite_dir}")
        sys.exit(1)
    return hdf5s


def check_success(filepath):
    if not os.path.isfile(filepath):
        return None
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return None


def read_metrics(eval_dir):
    metrics = {}
    for fname in ["average_metrics.txt", "average_unified.txt"]:
        fpath = os.path.join(eval_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Handle comma-separated: unified_score=0.73, unified_noMJE=0.49
                parts = line.split(",")
                for part in parts:
                    if "=" in part:
                        k, v = part.strip().split("=", 1)
                        try:
                            metrics[k.strip()] = float(v.strip().split()[0])
                        except ValueError:
                            pass
    return metrics


# ═══════════════════════════════════════════════════════════════
#  Single demo processing
# ═══════════════════════════════════════════════════════════════

def process_demo(hdf5, suite, task_name, demo_idx, task_root,
                 max_retries, collect_obs, frontview_obs,
                 save_views, no_save_views, log_dir):
    """Replay original demo and evaluate HL. Returns result dict."""
    demo_tag = f"demo_{demo_idx:02d}"
    task_label = get_task_label(task_name)
    tag = f"{task_label}_d{demo_idx}"

    original_demo_dir = os.path.join(task_root, "original_demo", demo_tag)
    eval_parent = os.path.join(task_root, "eval", demo_tag)
    eval_dir = os.path.join(eval_parent, "eval_rollout")
    video_dir = os.path.join(task_root, "video")
    os.makedirs(original_demo_dir, exist_ok=True)
    os.makedirs(eval_parent, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    original_sim_npz = os.path.join(original_demo_dir, "original_sim.npz")
    success_file = os.path.join(original_demo_dir, f"success_demo_{demo_idx}.txt")
    video_path = os.path.join(video_dir, f"{demo_tag}_replay_joint.mp4")
    log_file = os.path.join(log_dir, f"orig_{tag}.log")

    result = {
        "task": task_name,
        "task_label": task_label,
        "demo": demo_idx,
        "tag": tag,
    }

    with open(log_file, "w") as lf:
        # ── Step 1: Replay original demo ──
        hum_sim = os.path.join(original_demo_dir, "humanized_sim.npz")
        # Backward-compatibility for old runs that wrote humanized_sim.npz
        if os.path.isfile(hum_sim) and not os.path.isfile(original_sim_npz):
            os.rename(hum_sim, original_sim_npz)

        if os.path.isfile(original_sim_npz):
            success = check_success(success_file) or False
            attempt = 0
            lf.write(f"[Skip] original_sim.npz exists, success={success}\n")
        else:
            success = False
            attempt = 0
            for attempt in range(1, max_retries + 1):
                lf.write(f"\n=== REPLAY attempt {attempt}/{max_retries} ===\n")
                lf.flush()
                cmd = [
                    PYTHON, os.path.join(SCRIPTS_DIR, "A_libero_joint_replay.py"),
                    "--hdf5", hdf5,
                    "--suite", suite,
                    "--demo_idx", str(demo_idx),
                    "--control_freq", "20",
                    "--sim_npz_path", original_sim_npz,
                    "--out_video", video_path,
                    "--out_success_dir", original_demo_dir,
                ]
                if collect_obs:
                    cmd.append("--collect_obs")
                else:
                    cmd.append("--no_collect_obs")
                if not frontview_obs:
                    cmd.append("--no_frontview_obs")
                if no_save_views or not save_views:
                    cmd.append("--no_save_views")
                else:
                    cmd += ["--save_views"] + save_views

                lf.write(f"$ {' '.join(cmd)}\n\n")
                lf.flush()
                try:
                    ret = subprocess.run(cmd, cwd=SCRIPTS_DIR, stdout=lf,
                                         stderr=subprocess.STDOUT, timeout=600)
                except subprocess.TimeoutExpired:
                    lf.write(f"  REPLAY TIMEOUT attempt {attempt}\n")
                    continue
                if ret.returncode != 0:
                    lf.write(f"  Replay failed (rc={ret.returncode})\n")
                    continue
                success = check_success(success_file) or False
                lf.write(f"  attempt {attempt}: success={success}\n")
                if success:
                    break

            # Backward-compatibility in case an older replay script ignores --sim_npz_path
            if os.path.isfile(hum_sim) and not os.path.isfile(original_sim_npz):
                os.rename(hum_sim, original_sim_npz)

        result["success"] = success
        result["retries"] = attempt

        # ── Step 2: Evaluate HL ──
        existing_metrics = read_metrics(eval_dir) if os.path.isdir(eval_dir) else {}
        if existing_metrics:
            lf.write(f"[Skip] eval_rollout already has metrics\n")
            result["metrics_sim"] = existing_metrics
        elif os.path.isfile(original_sim_npz):
            cmd_eval = [
                PYTHON, os.path.join(SCRIPTS_DIR, "A_human_likeness_evaluate.py"),
                "--rollout_npz", original_sim_npz,
                "--suite", suite,
                "--out_dir", eval_parent,
            ]
            lf.write(f"\n=== EVAL ===\n$ {' '.join(cmd_eval)}\n\n")
            lf.flush()
            try:
                subprocess.run(cmd_eval, cwd=SCRIPTS_DIR, stdout=lf,
                               stderr=subprocess.STDOUT, timeout=300)
            except subprocess.TimeoutExpired:
                lf.write("EVAL TIMEOUT\n")
            result["metrics_sim"] = read_metrics(eval_dir)

    return result





# ═══════════════════════════════════════════════════════════════
#  Aggregation
# ═══════════════════════════════════════════════════════════════

def step_aggregate(args, hdf5_list, suite_root, all_results=None):
    """Aggregate results across all tasks. Can use pre-computed results or read from disk."""
    agg_dir = os.path.join(suite_root, "aggregate")
    os.makedirs(agg_dir, exist_ok=True)

    hl_keys = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
               "unified_score", "unified_noMJE"]
    hl_labels = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"]

    # Collect results — either from pipeline output or from disk
    task_data = {}  # task_name -> {label, results}

    if all_results:
        for r in all_results:
            task_name = r["task"]
            bucket = task_data.setdefault(
                task_name,
                {"label": r.get("task_label", get_task_label(task_name)), "results": []},
            )
            bucket["results"].append(r)
    else:
        # Rebuild from disk
        for hdf5 in hdf5_list:
            task_name = infer_task_name(hdf5)
            task_label = get_task_label(task_name)
            task_root = os.path.join(suite_root, f"{task_name}_demo")
            results = []
            for di in range(args.num_demos):
                demo_tag = f"demo_{di:02d}"
                demo_dir = os.path.join(task_root, "original_demo", demo_tag)
                eval_dir = os.path.join(task_root, "eval", demo_tag, "eval_rollout")
                success_file = os.path.join(demo_dir, f"success_demo_{di}.txt")

                r = {
                    "task": task_name,
                    "task_label": task_label,
                    "demo": di,
                    "tag": f"{task_label}_d{di}",
                }
                r["success"] = check_success(success_file) or False
                if os.path.isdir(eval_dir):
                    r["metrics_sim"] = read_metrics(eval_dir)
                results.append(r)
            task_data[task_name] = {"label": task_label, "results": results}

    # ── Build summary ──
    all_rows = []
    task_summaries = []

    for task_name in sorted(task_data.keys()):
        task_label = task_data[task_name]["label"]
        results = task_data[task_name]["results"]
        n_ok = sum(1 for r in results if r.get("success"))
        n_total = len(results)

        metrics_agg = defaultdict(list)
        overall_vals = []
        for r in results:
            m = r.get("metrics_sim", {})
            for k in hl_keys:
                if k in m:
                    metrics_agg[k].append(m[k])
            row = {"task": task_label, "demo_idx": r["demo"],
                   "success": 1 if r.get("success") else 0}
            for k, label in zip(hl_keys, hl_labels):
                row[label] = m.get(k, np.nan)
            uni = m.get("unified_score", np.nan)
            row["OVERALL"] = ((1.0 if r.get("success") else 0.0) * uni
                              if not np.isnan(uni) else np.nan)
            if not np.isnan(row["OVERALL"]):
                overall_vals.append(row["OVERALL"])
            all_rows.append(row)

        task_summaries.append({
            "task": task_label,
            "task_name": task_name,
            "plot_label": task_name,
            "n_demos": n_total,
            "n_success": n_ok,
            "sr": n_ok / max(n_total, 1),
            "metrics": {k: float(np.mean(v)) if v else 0.0
                        for k, v in metrics_agg.items()},
            "mean_OVERALL": float(np.mean(overall_vals)) if overall_vals else np.nan,
        })

    # ── all_scores.csv ──
    csv_path = os.path.join(agg_dir, "all_scores.csv")
    fieldnames = ["task", "demo_idx"] + hl_labels + ["success", "OVERALL"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({
                k: (f"{row[k]:.6f}" if isinstance(row[k], float) and not np.isnan(row[k])
                    else str(row[k]) if row[k] is not None else "")
                for k in fieldnames
            })
    print(f"[OK] {csv_path}")

    # ── summary.txt ──
    summary_path = os.path.join(agg_dir, "summary.txt")
    n_total_all = len(all_rows)
    n_success_all = sum(1 for r in all_rows if r["success"] == 1)
    sr_all = n_success_all / max(n_total_all, 1) * 100

    with open(summary_path, "w") as f:
        f.write(f"# Original Demo Evaluation — {args.suite}\n")
        f.write(f"# Total: {n_success_all}/{n_total_all} ({sr_all:.1f}%)\n\n")

        f.write(f"{'Task':<8} {'SR':>8} {'HJL':>8} {'MJE':>8} {'SOAq':>8} "
                f"{'SOAx':>8} {'EEA':>8} {'UNI':>8} {'noMJE':>8}\n")
        f.write("-" * 75 + "\n")
        for ts in task_summaries:
            m = ts["metrics"]
            f.write(f"{ts['task']:<8} "
                    f"{ts['n_success']}/{ts['n_demos']:>2} "
                    f"{m.get('m_HJL',0):>8.4f} {m.get('m_MJE',0):>8.4f} "
                    f"{m.get('m_SOAq',0):>8.4f} {m.get('m_SOAx',0):>8.4f} "
                    f"{m.get('m_EEA',0):>8.4f} {m.get('unified_score',0):>8.4f} "
                    f"{m.get('unified_noMJE',0):>8.4f}\n")
        f.write("-" * 75 + "\n")
        # Overall averages across all demos with available metrics.
        avg_m = {}
        for k, label in zip(hl_keys, hl_labels):
            vals = [row[label] for row in all_rows if not np.isnan(row[label])]
            avg_m[k] = float(np.mean(vals)) if vals else 0
        overall_vals = [row["OVERALL"] for row in all_rows if not np.isnan(row["OVERALL"])]
        avg_m["OVERALL"] = float(np.mean(overall_vals)) if overall_vals else np.nan
        f.write(f"{'AVG':<8} "
                f"{n_success_all}/{n_total_all:>3} "
                f"{avg_m.get('m_HJL',0):>8.4f} {avg_m.get('m_MJE',0):>8.4f} "
                f"{avg_m.get('m_SOAq',0):>8.4f} {avg_m.get('m_SOAx',0):>8.4f} "
                f"{avg_m.get('m_EEA',0):>8.4f} {avg_m.get('unified_score',0):>8.4f} "
                f"{avg_m.get('unified_noMJE',0):>8.4f}\n")
    print(f"[OK] {summary_path}")

    # ── success_record.txt ──
    sr_path = os.path.join(agg_dir, "success_record.txt")
    with open(sr_path, "w") as f:
        f.write(f"# Original Demo Success Record — {args.suite}\n")
        f.write(f"# Total: {n_success_all}/{n_total_all} ({sr_all:.1f}%)\n\n")
        for ts in task_summaries:
            f.write(f"{ts['task']}: {ts['n_success']}/{ts['n_demos']} "
                    f"({ts['sr']*100:.1f}%)\n")
    print(f"[OK] {sr_path}")

    # ── orig_eval_results.json (compatible with cycle test scripts) ──
    json_results = []
    for task_name in sorted(task_data.keys()):
        for r in task_data[task_name]["results"]:
            entry = {
                "task": r["task_label"],
                "task_name": r["task"],
                "demo": r["demo"],
                "tag": r["tag"],
                "success": r.get("success", False),
            }
            if "metrics_sim" in r:
                entry["metrics_sim"] = r["metrics_sim"]
            json_results.append(entry)

    json_path = os.path.join(agg_dir, "orig_eval_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"[OK] {json_path}")

    # Print summary
    print(f"\n{'='*75}")
    print(f"ORIGINAL DEMO EVALUATION — {args.suite}")
    print(f"{'='*75}")
    print(f"Success: {n_success_all}/{n_total_all} ({sr_all:.1f}%)\n")
    print(f"{'Task':<8} {'SR':>8} {'HJL':>8} {'MJE':>8} {'SOAq':>8} "
          f"{'SOAx':>8} {'EEA':>8} {'UNI':>8} {'noMJE':>8}")
    print("-" * 75)
    for ts in task_summaries:
        m = ts["metrics"]
        print(f"{ts['task']:<8} "
              f"{ts['n_success']}/{ts['n_demos']:>2} "
              f"{m.get('m_HJL',0):>8.4f} {m.get('m_MJE',0):>8.4f} "
              f"{m.get('m_SOAq',0):>8.4f} {m.get('m_SOAx',0):>8.4f} "
              f"{m.get('m_EEA',0):>8.4f} {m.get('unified_score',0):>8.4f} "
              f"{m.get('unified_noMJE',0):>8.4f}")
    print("-" * 75)
    print(f"{'AVG':<8} "
          f"{n_success_all}/{n_total_all:>3} "
          f"{avg_m.get('m_HJL',0):>8.4f} {avg_m.get('m_MJE',0):>8.4f} "
          f"{avg_m.get('m_SOAq',0):>8.4f} {avg_m.get('m_SOAx',0):>8.4f} "
          f"{avg_m.get('m_EEA',0):>8.4f} {avg_m.get('unified_score',0):>8.4f} "
          f"{avg_m.get('unified_noMJE',0):>8.4f}")

    # ── HL Plots ──
    _generate_hl_plots(args, agg_dir, all_rows, task_summaries, avg_m,
                       n_success_all, n_total_all)


# ═══════════════════════════════════════════════════════════════
#  HL Plots
# ═══════════════════════════════════════════════════════════════

PLOT_COLORS = {
    "HJL": "#4e79a7", "MJE": "#f28e2b", "SOAq": "#e15759",
    "SOAx": "#76b7b2", "EEA": "#59a14f",
}


def _generate_hl_plots(args, agg_dir, all_rows, task_summaries, avg_m,
                       n_success, n_total):
    """Generate human-likeness plots for the original suite."""
    hl_keys = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
               "unified_score", "unified_noMJE"]
    hl_labels = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"]
    sr_pct = n_success / max(n_total, 1) * 100
    N_tasks = len(task_summaries)
    task_names = [ts["plot_label"] for ts in task_summaries]
    task_tick_labels = [format_plot_label(name) for name in task_names]

    # ── 1. avg_score_bar.png — suite-wide mean ± std per metric ──
    fig, ax = plt.subplots(figsize=(10, 5))
    means, stds = [], []
    for k in hl_keys:
        vals = [r[hl_labels[hl_keys.index(k)]] for r in all_rows
                if not np.isnan(r[hl_labels[hl_keys.index(k)]])]
        means.append(np.mean(vals) if vals else 0)
        stds.append(np.std(vals) if vals else 0)
    x = np.arange(len(hl_labels))
    colors = [PLOT_COLORS.get(l, "#999999") for l in hl_labels]
    colors[-2] = "#edc948"   # UNIFIED
    colors[-1] = "#b07aa1"   # noMJE
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                  edgecolor="black", linewidth=0.5, alpha=0.85, width=0.5)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.02,
                f"{m:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(hl_labels, fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Original Demo HL Scores — {args.suite} "
                 f"({n_total} demos, SR={sr_pct:.1f}%)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "avg_score_bar.png"), dpi=150)
    plt.close(fig)
    print(f"[OK] avg_score_bar.png")

    # ── 2. per_task_unified.png — per-task UNIFIED bars + AVG ──
    unified_means = [ts["metrics"].get("unified_score", 0) for ts in task_summaries]
    display = task_names + ["AVG"]
    vals_u = unified_means + [avg_m.get("unified_score", 0)]
    fig, ax = plt.subplots(figsize=(max(16, len(display) * 1.6), 8))
    x = np.arange(len(display))
    bar_c = ["#4e79a7"] * N_tasks + ["#2d7d2d"]
    bars = ax.bar(x, vals_u, color=bar_c, edgecolor="black", linewidth=0.5,
                  alpha=0.85, width=0.5)
    for bar, v in zip(bars, vals_u):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.axvline(N_tasks - 0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    mean_u = avg_m.get("unified_score", 0)
    ax.axhline(mean_u, color="blue", linestyle="--", linewidth=1,
               label=f"mean={mean_u:.4f}")
    ax.set_xticks(x)
    xlabels = task_tick_labels + ["AVG"]
    ax.set_xticklabels(xlabels, rotation=45, fontsize=8, ha="right")
    ax.set_ylabel("UNIFIED Score", fontsize=11)
    ax.set_title(f"Per-Task UNIFIED — {args.suite} ({N_tasks} tasks)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(bottom=0.42, top=0.90)
    fig.savefig(os.path.join(agg_dir, "per_task_unified.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] per_task_unified.png")

    # ── 3. per_task_success.png — per-task success rate + AVG ──
    sr_vals = [ts["sr"] * 100 for ts in task_summaries]
    display_sr = task_names + ["AVG"]
    vals_sr = sr_vals + [sr_pct]
    fig, ax = plt.subplots(figsize=(max(16, len(display_sr) * 1.6), 8))
    x = np.arange(len(display_sr))
    bar_c_sr = ["#4e79a7"] * N_tasks + ["#2d7d2d"]
    bars = ax.bar(x, vals_sr, color=bar_c_sr, edgecolor="black", linewidth=0.5,
                  alpha=0.85, width=0.5)
    for bar, v, ts in zip(bars[:N_tasks], vals_sr[:N_tasks], task_summaries):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{ts['n_success']}/{ts['n_demos']}", ha="center", va="bottom", fontsize=7)
    # AVG bar label
    ax.text(bars[-1].get_x() + bars[-1].get_width() / 2, bars[-1].get_height() + 1,
            f"{n_success}/{n_total}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.axvline(N_tasks - 0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(task_tick_labels + ["AVG"], rotation=45, fontsize=8, ha="right")
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"Per-Task Success Rate — {args.suite} "
                 f"({n_success}/{n_total}={sr_pct:.1f}%)", fontsize=13)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(bottom=0.42, top=0.90)
    fig.savefig(os.path.join(agg_dir, "per_task_success.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] per_task_success.png")

    # ── 4. score_distribution.png — box plot ──
    box_keys = hl_labels + ["OVERALL"]
    box_data = [[r[k] for r in all_rows if not np.isnan(r.get(k, np.nan))]
                for k in box_keys]
    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(box_data, tick_labels=box_keys, patch_artist=True, widths=0.5,
                    showmeans=False, showfliers=False)
    bc = [PLOT_COLORS.get(k, "#999999") for k in box_keys]
    bc[-3] = "#edc948"  # UNIFIED
    bc[-2] = "#b07aa1"  # noMJE
    bc[-1] = "#ff9da7"  # OVERALL
    for patch, c in zip(bp["boxes"], bc):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    for i, vals in enumerate(box_data):
        if not vals:
            continue
        arr = np.array(vals)
        med = np.median(arr)
        ax.text(i + 1.28, med, f"med={med:.3f}", ha="left", va="center",
                fontsize=6.5, color="black")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Score Distribution — {args.suite} ({n_total} demos, "
                 f"SR={sr_pct:.1f}%)", fontsize=13)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "score_distribution.png"), dpi=150)
    plt.close(fig)
    print(f"[OK] score_distribution.png")

    # ── 5. per_task_metric_panel.png — 7 subplots (each metric + UNIFIED + noMJE) ──
    panel_keys_m = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA",
                    "unified_score", "unified_noMJE"]
    panel_labels = hl_labels
    ncols, nrows = 4, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(24, 14))
    axes_flat = axes.flatten()
    task_x = np.arange(N_tasks)
    for idx, (mk, ml) in enumerate(zip(panel_keys_m, panel_labels)):
        ax = axes_flat[idx]
        vals = [ts["metrics"].get(mk, 0) for ts in task_summaries]
        mean_v = np.mean(vals)
        c = PLOT_COLORS.get(ml, "#4e79a7")
        ax.bar(task_x, vals, color=c, edgecolor="black", linewidth=0.3,
               alpha=0.85, width=0.5)
        ax.axhline(mean_v, color="blue", linestyle="--", linewidth=1,
                   label=f"mean={mean_v:.4f}")
        ax.set_xticks(task_x)
        ax.set_xticklabels(task_tick_labels, rotation=45, fontsize=8, ha="right")
        ax.set_title(f"{ml}: μ={mean_v:.4f}", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="y", alpha=0.3)
    # Hide unused subplot
    for idx in range(len(panel_keys_m), nrows * ncols):
        axes_flat[idx].axis("off")
    fig.suptitle(f"Per-Task HL Metrics — {args.suite} ({N_tasks} tasks)",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.30, top=0.92,
                        wspace=0.25, hspace=0.55)
    fig.savefig(os.path.join(agg_dir, "per_task_metric_panel.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] per_task_metric_panel.png")

    # ── 6. overall_compare_bar.png — original overall vs success-only unified ──
    mean_overall = avg_m.get("OVERALL", np.nan)
    success_unified_vals = [r["UNIFIED"] for r in all_rows if r["success"] == 1 and not np.isnan(r["UNIFIED"])]
    mean_success_unified = float(np.mean(success_unified_vals)) if success_unified_vals else np.nan

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_labels = ["Original Demo\n(Success×UNIFIED)",
                  "Original Success\n(avg UNIFIED)"]
    bar_values = [mean_overall, mean_success_unified]
    colors = ["#4e79a7", "#59a14f"]
    x = np.arange(len(bar_labels))
    bars = ax.bar(x, bar_values, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
    for bar, value in zip(bars, bar_values):
        if not np.isnan(value):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{value:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=9)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Overall — {args.suite} (SR={sr_pct:.1f}%)", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "overall_compare_bar.png"), dpi=150)
    plt.close(fig)
    print(f"[OK] overall_compare_bar.png")

    # ── 7. per_task_overall.png — per-task overall + suite reference lines ──
    overall_means = [ts.get("mean_OVERALL", np.nan) for ts in task_summaries]
    fig, ax = plt.subplots(figsize=(max(16, len(task_names) * 1.6), 8))
    x = np.arange(N_tasks)
    bars = ax.bar(x, overall_means, color="#4e79a7", edgecolor="black", linewidth=0.5,
                  alpha=0.85, width=0.5)
    for bar, value in zip(bars, overall_means):
        if not np.isnan(value):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{value:.4f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    if not np.isnan(mean_overall):
        ax.axhline(mean_overall, color="blue", linestyle="--", linewidth=1,
                   label=f"overall mean={mean_overall:.4f}")
    if not np.isnan(mean_success_unified):
        ax.axhline(mean_success_unified, color="#edc948", linestyle="--", linewidth=1,
                   label=f"success unified mean={mean_success_unified:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(task_tick_labels, rotation=45, fontsize=8, ha="right")
    ax.set_ylabel("Overall (Success × UNIFIED)", fontsize=11)
    ax.set_title(f"Per-Task Overall — {args.suite} ({N_tasks} tasks)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.subplots_adjust(bottom=0.42, top=0.90)
    fig.savefig(os.path.join(agg_dir, "per_task_overall.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] per_task_overall.png")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Replay and evaluate original (un-humanized) demos for a LIBERO suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--suite", type=str, required=True,
                    choices=VALID_SUITES)
    ap.add_argument("--output_root", type=str, default=None,
                    help="Output root directory. Default: result/original_npz")
    ap.add_argument("--num_demos", type=int, default=50)
    ap.add_argument("--max_retries", type=int, default=3,
                    help="Max replay retries per demo (default: 3).")
    ap.add_argument("--parallel", type=int, default=30,
                    help="Number of parallel demo workers (default: 30).")
    ap.add_argument("--save_views", nargs="*",
                    default=DEFAULT_SAVE_VIEWS,
                    choices=["agentview", "eye_in_hand", "front_view"],
                    help="Camera views to save as PNG frames. Default: none.")
    ap.add_argument("--no_save_views", action="store_true",
                    help="Disable saving PNG view frames during replay.")
    ap.add_argument("--collect_obs", action="store_true", default=True,
                    help="Collect full observations during replay (default: True).")
    ap.add_argument("--no_collect_obs", dest="collect_obs", action="store_false")
    ap.add_argument("--frontview_obs", action="store_true", default=False,
                    help="Include frontview_rgb in original_sim.npz. Default: False.")
    ap.add_argument("--steps", nargs="+", default=["pipeline", "aggregate"],
                    choices=["pipeline", "aggregate"],
                    help="Steps to run. Default: pipeline aggregate.")
    ap.add_argument("--task", nargs="+", default=None,
                    help="Specific task short names (e.g. KS3 SS1) or full names. "
                         "If omitted, processes all tasks in the suite.")
    ap.add_argument("--datasets_dir", type=str, default=DATASETS_DIR_DEFAULT)
    args = ap.parse_args()

    # Output root
    if args.output_root:
        output_root = os.path.abspath(args.output_root)
    else:
        output_root = os.path.join(SCRIPTS_DIR, "result", "original_npz")
    suite_root = os.path.join(output_root, args.suite)
    os.makedirs(suite_root, exist_ok=True)

    # Discover tasks
    all_hdf5 = discover_tasks(args.suite, args.datasets_dir)

    # Filter by --task if specified
    if args.task:
        # Resolve short names to full names
        requested = set()
        for t in args.task:
            if t in SHORT_TO_FULL:
                requested.add(SHORT_TO_FULL[t])
            else:
                requested.add(t)
        hdf5_list = [h for h in all_hdf5 if infer_task_name(h) in requested]
        if not hdf5_list:
            print(f"[ERROR] No matching tasks found. Available:")
            for h in all_hdf5:
                tn = infer_task_name(h)
                short = get_task_label(tn)
                print(f"  {short}: {tn}")
            sys.exit(1)
    else:
        hdf5_list = all_hdf5

    print(f"{'='*60}")
    print(f"  Original Demo Evaluation — {args.suite}")
    print(f"  Output: {suite_root}")
    print(f"  Tasks:  {len(hdf5_list)}")
    print(f"  Demos:  {args.num_demos} per task")
    print(f"  Steps:  {args.steps}")
    print(f"{'='*60}\n")

    all_results = []

    if "pipeline" in args.steps:
        log_dir = os.path.join(output_root, "logs")
        os.makedirs(log_dir, exist_ok=True)

        # Build flat list of all demo jobs (demo-level parallelism)
        jobs = []
        for hdf5 in hdf5_list:
            task_name = infer_task_name(hdf5)
            task_root = os.path.join(suite_root, f"{task_name}_demo")
            os.makedirs(task_root, exist_ok=True)
            for di in range(args.num_demos):
                jobs.append((hdf5, task_name, task_root, di))

        total = len(jobs)
        print(f"  Total jobs: {total} "
              f"({len(hdf5_list)} tasks × {args.num_demos} demos)")
        print(f"  Parallel workers: {args.parallel}\n")

        futures = {}
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for hdf5, task_name, task_root, di in jobs:
                fut = pool.submit(process_demo, hdf5, args.suite, task_name,
                                  di, task_root, args.max_retries,
                                  args.collect_obs, args.frontview_obs,
                                  args.save_views,
                                  args.no_save_views, log_dir)
                futures[fut] = (task_name, di)

            done_count = 0
            for fut in as_completed(futures):
                task_name, di = futures[fut]
                short = get_task_label(task_name)
                done_count += 1
                try:
                    r = fut.result()
                    all_results.append(r)
                except Exception as e:
                    print(f"  [{done_count}/{total}] {short}_d{di:02d}: "
                          f"ERROR {e}", flush=True)
                    continue
                if done_count % 50 == 0 or done_count == total:
                    n_ok = sum(1 for x in all_results if x.get("success"))
                    print(f"  [{done_count}/{total}] {n_ok} success so far",
                          flush=True)

        # Per-task summary
        task_ok = defaultdict(int)
        task_n = defaultdict(int)
        for r in all_results:
            t = r["task"]
            task_n[t] += 1
            if r.get("success"):
                task_ok[t] += 1
        print(f"\n  Per-task results:")
        for t in sorted(task_n.keys()):
            print(f"    {t}: {task_ok[t]}/{task_n[t]}")

    if "aggregate" in args.steps:
        step_aggregate(args, hdf5_list, suite_root,
                       all_results if all_results else None)


if __name__ == "__main__":
    main()
