#!/usr/bin/env python3
# A_compare_human_likeness.py
"""
Compare human-likeness scores across one or more NPZ result directories.

Reads aggregate/all_scores.csv from each directory, produces:
  - UNIFIED score bar chart per task (grouped bars)
  - Per-metric bar chart per task (HJL, MJE, SOAq, SOAx, EEA)
  - Overall average table (printed + text file)
  - noMJE bar chart per task

Usage:
  # Single directory (still produces a report)
  python A_compare_human_likeness.py \
    --dirs result/original_npz/libero_10 \
    --labels Original

  # Two-way comparison
  python A_compare_human_likeness.py \
    --dirs result/original_npz/libero_10 \
          result/humanized_npz/libero_10_humanized \
    --labels Original Humanized

  # Three or more
  python A_compare_human_likeness.py \
    --dirs dir1 dir2 dir3 \
    --labels "Method A" "Method B" "Method C" \
    --output_dir result/hl_compare
"""

import argparse, os, csv, sys, glob, json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]
BASE_SCORE_KEYS = METRIC_KEYS + ["UNIFIED", "noMJE"]
SCORE_KEYS = BASE_SCORE_KEYS + ["SUCCESS", "COMBINED"]
OPTIONAL_KEYS = SCORE_KEYS + ["OVERALL"]
PLOT_OVERALL_KEYS = METRIC_KEYS + ["SUCCESS", "UNIFIED", "COMBINED"]

LABEL_SHORT_MAP = {
    "TH-IK(Ours)_OLD": "TH-IK(Ours)_O",
    "TH-IK(Ours)_NEW": "TH-IK(Ours)_N",
    "SCAE(Ours)_NEW": "SCAE(Ours)_N",
}

# Short names ↔ full names mapping (for normalisation)
TASK_MAP = {
    'KS3':  'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it',
    'KS4':  'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it',
    'KS6':  'KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it',
    'KS8':  'KITCHEN_SCENE8_put_both_moka_pots_on_the_stove',
    'LR1':  'LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket',
    'LR2a': 'LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket',
    'LR2b': 'LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket',
    'LR5':  'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate',
    'LR6':  'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate',
    'SS1':  'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy',
}
FULL_TO_SHORT = {v: k for k, v in TASK_MAP.items()}
TASK_ORDER = ['KS3', 'KS4', 'KS6', 'KS8', 'LR1', 'LR2a', 'LR2b', 'LR5', 'LR6', 'SS1']

COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple',
          'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']


# ═══════════════════════════════════════════════════════════════════
#  Data loading
# ═══════════════════════════════════════════════════════════════════

def normalise_task_name(name):
    """Convert full task name to short name; return as-is if already short."""
    if name in TASK_MAP:
        return name
    if name in FULL_TO_SHORT:
        return FULL_TO_SHORT[name]
    # Partial match
    name_lower = name.lower()
    for full, short in FULL_TO_SHORT.items():
        if full.lower() == name_lower:
            return short
    return name  # unknown — keep as-is


def display_label(label):
    return LABEL_SHORT_MAP.get(label, label)


def _safe_float(value):
    if value is None or value == "":
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _first_finite(*values):
    for value in values:
        if np.isfinite(value):
            return value
    return np.nan


def _to_percent_fraction(value):
    if value is None or not np.isfinite(value):
        return np.nan
    return value / 100.0 if value > 1.0 else value


def _format_metric_label(metric):
    return {"SUCCESS": "SR", "COMBINED": "COMBINED"}.get(metric, metric)


def _format_bar_value(metric, value):
    if not np.isfinite(value):
        return "N/A"
    if metric == "SUCCESS":
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def _finite_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0
    return float(np.mean(arr)), float(np.std(arr)), int(arr.size)


def _success_from_file(path):
    if not os.path.isfile(path):
        return np.nan
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("task_success") and "=" in line:
                value = line.split("=", 1)[1].strip().lower()
                if value == "true":
                    return 1.0
                if value == "false":
                    return 0.0
    return np.nan


def _success_candidates(task_path, demo_idx):
    demo_name = f"demo_{demo_idx:02d}"
    patterns = [
        os.path.join(task_path, "humanized_demo", demo_name, "success_demo_*.txt"),
        os.path.join(task_path, "humanized_demo", demo_name, "success.txt"),
        os.path.join(task_path, "eval", demo_name, "eval_rollout", "success*.txt"),
        os.path.join(task_path, "eval", demo_name, "eval_sim", "success*.txt"),
        os.path.join(task_path, "eval", demo_name, "success*.txt"),
    ]
    matches = []
    for pattern in patterns:
        matches.extend(sorted(glob.glob(pattern)))
    return matches


def build_success_lookup(root_dir):
    lookup = {}
    for item in sorted(os.listdir(root_dir)):
        task_path = os.path.join(root_dir, item)
        if not os.path.isdir(task_path):
            continue
        short_task = normalise_task_name(item[:-5] if item.endswith("_demo") else item)
        for pattern in [
            os.path.join(task_path, "humanized_demo", "demo_*"),
            os.path.join(task_path, "eval", "demo_*"),
        ]:
            for demo_dir in sorted(glob.glob(pattern)):
                base = os.path.basename(demo_dir)
                if not base.startswith("demo_"):
                    continue
                try:
                    demo_idx = int(base.split("_")[1])
                except (IndexError, ValueError):
                    continue
                key = (short_task, demo_idx)
                if key in lookup and np.isfinite(lookup[key]):
                    continue
                for candidate in _success_candidates(task_path, demo_idx):
                    success = _success_from_file(candidate)
                    if np.isfinite(success):
                        lookup[key] = success
                        break
    return lookup


def apply_success_lookup(rows, success_lookup):
    for row in rows:
        success = row.get("SUCCESS", np.nan)
        if not np.isfinite(success):
            success = success_lookup.get((row["task"], row["demo_idx"]), np.nan)
            row["SUCCESS"] = success
        unified = row.get("UNIFIED", np.nan)
        combined = row.get("COMBINED", np.nan)
        if not np.isfinite(combined) and np.isfinite(success) and np.isfinite(unified):
            combined = success * unified
        row["COMBINED"] = combined
        if np.isfinite(combined):
            row["OVERALL"] = combined
    return rows


def load_all_scores(csv_path):
    """Load aggregate/all_scores.csv from either legacy or newer suite formats."""
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task = normalise_task_name(row["task"])
            demo_idx = int(row.get("demo_idx", row.get("demo")))
            r = {"task": task, "demo_idx": demo_idx}

            # Legacy format: HJL, MJE, ..., UNIFIED, noMJE, success, OVERALL
            if "HJL" in row and "UNIFIED" in row:
                for k in BASE_SCORE_KEYS:
                    r[k] = _safe_float(row.get(k))
                success = _safe_float(row.get("success"))
                r["SUCCESS"] = success
                overall = _safe_float(row.get("OVERALL"))
                if np.isfinite(overall):
                    r["OVERALL"] = overall
                    r["COMBINED"] = overall
                elif np.isfinite(success) and np.isfinite(r["UNIFIED"]):
                    r["COMBINED"] = success * r["UNIFIED"]
            # Newer suite format: m_HJL, ..., unified_score, unified_noMJE, sim_*
            # Some runs only populate sim_* columns in aggregate/all_scores.csv.
            # Fall back to those values only when the base columns are missing.
            elif "m_HJL" in row and "unified_score" in row:
                r["HJL"] = _first_finite(_safe_float(row.get("m_HJL")), _safe_float(row.get("sim_m_HJL")))
                r["MJE"] = _first_finite(_safe_float(row.get("m_MJE")), _safe_float(row.get("sim_m_MJE")))
                r["SOAq"] = _first_finite(_safe_float(row.get("m_SOAq")), _safe_float(row.get("sim_m_SOAq")))
                r["SOAx"] = _first_finite(_safe_float(row.get("m_SOAx")), _safe_float(row.get("sim_m_SOAx")))
                r["EEA"] = _first_finite(_safe_float(row.get("m_EEA")), _safe_float(row.get("sim_m_EEA")))
                r["UNIFIED"] = _first_finite(_safe_float(row.get("unified_score")), _safe_float(row.get("sim_unified_score")))
                r["noMJE"] = _first_finite(_safe_float(row.get("unified_noMJE")), _safe_float(row.get("sim_unified_noMJE")))
                success = _safe_float(row.get("success"))
                r["SUCCESS"] = success
                if np.isfinite(success) and np.isfinite(r["UNIFIED"]):
                    r["COMBINED"] = success * r["UNIFIED"]
                    r["OVERALL"] = r["COMBINED"]
            else:
                raise ValueError(f"Unsupported all_scores.csv format: {csv_path}")
            rows.append(r)
    return rows


def find_csv(root_dir):
    """Find all_scores.csv inside root_dir/aggregate/."""
    p = os.path.join(root_dir, "aggregate", "all_scores.csv")
    if os.path.isfile(p):
        return p
    # Try one level deeper
    for sub in os.listdir(root_dir):
        p2 = os.path.join(root_dir, sub, "aggregate", "all_scores.csv")
        if os.path.isfile(p2):
            return p2
    return None


# ── Directory-scanning loader (reads per-demo eval files) ──────

def _parse_average_metrics(path):
    """Parse average_metrics.txt → {metric: norm_score}."""
    if not os.path.isfile(path):
        return None
    d = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            # m_HJL = 0.718551   (raw_avg=0.271535  x0=0.48)
            if "=" in line:
                key, rest = line.split("=", 1)
                key = key.strip()
                val_str = rest.split("(")[0].strip()
                try:
                    d[key] = float(val_str)
                except ValueError:
                    pass
    return d if d else None


def _parse_average_unified(path):
    """Parse average_unified.txt → (unified, noMJE)."""
    if not os.path.isfile(path):
        return None, None
    unified = noMJE = None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("unified_score"):
                unified = float(line.split("=")[1].strip())
            elif line.startswith("unified_noMJE"):
                noMJE = float(line.split("=")[1].strip())
    return unified, noMJE


# Eval sub-paths to search (ordered by preference)
EVAL_SEARCH_PATHS = [
    "eval_sim/eval_sim",      # humanized sim replay
    "eval_rollout",           # original sim replay
    "eval_human/eval_human",  # humanized offline trajectory
    "eval_demo",              # demo trajectory
]


def load_scores_from_dirs(root_dir, eval_source="sim"):
    """Scan eval directories and read per-demo scores.

    eval_source:
      'sim'    → prefer eval_sim/eval_sim or eval_rollout (sim replay)
      'human'  → prefer eval_human/eval_human (offline trajectory)
      'csv'    → fall back to aggregate CSV
    """
    rows = []

    # Find task directories (contain eval/ subdirs)
    task_dirs = []
    for item in sorted(os.listdir(root_dir)):
        item_path = os.path.join(root_dir, item)
        eval_path = os.path.join(item_path, "eval")
        if os.path.isdir(eval_path):
            task_dirs.append((item, item_path))

    if not task_dirs:
        return rows

    # Determine search order based on eval_source
    if eval_source == "sim":
        search_order = ["eval_sim/eval_sim", "eval_rollout"]
    elif eval_source == "human":
        search_order = ["eval_human/eval_human"]
    else:
        search_order = EVAL_SEARCH_PATHS

    for task_dir_name, task_path in task_dirs:
        # Derive task name (strip _demo suffix)
        task_name = task_dir_name
        if task_name.endswith("_demo"):
            task_name = task_name[:-5]

        eval_root = os.path.join(task_path, "eval")
        if not os.path.isdir(eval_root):
            continue

        for demo_dir in sorted(os.listdir(eval_root)):
            if not demo_dir.startswith("demo_"):
                continue
            try:
                demo_idx = int(demo_dir.split("_")[1])
            except (IndexError, ValueError):
                continue

            demo_eval = os.path.join(eval_root, demo_dir)

            # Find the best matching eval subdir
            metrics = None
            unified = noMJE = None
            for sub in search_order:
                eval_sub = os.path.join(demo_eval, sub)
                m = _parse_average_metrics(os.path.join(eval_sub, "average_metrics.txt"))
                u, nm = _parse_average_unified(os.path.join(eval_sub, "average_unified.txt"))
                if m is not None and u is not None:
                    metrics = m
                    unified = u
                    noMJE = nm
                    break

            if metrics is None or unified is None:
                continue

            r = {"task": normalise_task_name(task_name),
                 "demo_idx": demo_idx}
            for k in METRIC_KEYS:
                r[k] = metrics.get(f"m_{k}", 0.0)
            r["UNIFIED"] = unified
            r["noMJE"] = noMJE if noMJE is not None else 0.0
            success = np.nan
            for candidate in _success_candidates(task_path, demo_idx):
                success = _success_from_file(candidate)
                if np.isfinite(success):
                    break
            r["SUCCESS"] = success
            if np.isfinite(success) and np.isfinite(unified):
                r["COMBINED"] = success * unified
                r["OVERALL"] = r["COMBINED"]
            rows.append(r)

    return rows


def aggregate_per_task(rows):
    """Aggregate rows → {task_short: {metric: [values]}}."""
    by_task = {}
    for r in rows:
        t = r["task"]
        if t not in by_task:
            by_task[t] = {k: [] for k in OPTIONAL_KEYS}
        for k in SCORE_KEYS:
            val = r.get(k, np.nan)
            if np.isfinite(val):
                by_task[t][k].append(val)
        overall = r.get("OVERALL", np.nan)
        if np.isfinite(overall):
            by_task[t]["OVERALL"].append(overall)
    return by_task


def compute_stats(by_task):
    """Return {task: {metric: (mean, std, n)}} and overall {metric: (mean, std, n)}."""
    per_task = {}
    all_vals = {k: [] for k in OPTIONAL_KEYS}
    for task, mdict in by_task.items():
        per_task[task] = {}
        for k in OPTIONAL_KEYS:
            stats = _finite_stats(mdict[k])
            per_task[task][k] = stats
            if stats[2] > 0:
                all_vals[k].extend([v for v in mdict[k] if np.isfinite(v)])
    overall = {}
    for k in OPTIONAL_KEYS:
        overall[k] = _finite_stats(all_vals[k])
    return per_task, overall


def apply_manual_success_rates(all_stats, labels, success_rates):
    if success_rates is None:
        return
    if len(success_rates) != len(labels):
        raise ValueError("Number of --success_rates values must match --dirs/--labels")

    for label, success_rate in zip(labels, success_rates):
        success = _to_percent_fraction(float(success_rate))
        overall = all_stats[label]["overall"]
        existing_n = overall["SUCCESS"][2]
        overall["SUCCESS"] = (success, 0.0, existing_n)
        unified = overall["UNIFIED"][0]
        combined = success * unified if np.isfinite(unified) else 0.0
        combined_n = overall["COMBINED"][2] if "COMBINED" in overall else existing_n
        overall["COMBINED"] = (combined, 0.0, combined_n)
        overall["OVERALL"] = overall["COMBINED"]


def build_report_summary(all_stats, labels, tasks, computed_success_rates=None,
                         manual_success_rates=None):
    computed_success_rates = computed_success_rates or {}
    manual_success_rates = manual_success_rates or {}

    methods = {}
    for label in labels:
        overall = all_stats[label]["overall"]
        metrics = {}
        for key in OPTIONAL_KEYS:
            if key not in overall:
                continue
            metrics[key] = {
                "mean": float(overall[key][0]),
                "std": float(overall[key][1]),
                "n": int(overall[key][2]),
            }

        methods[label] = {
            "n_demos": int(all_stats[label].get("n_demos", 0)),
            "success_rate": computed_success_rates.get(label, np.nan),
            "success_rate_average": manual_success_rates.get(label, np.nan),
            "metrics": metrics,
        }

    return {
        "labels": labels,
        "tasks": tasks,
        "methods": methods,
    }


# ═══════════════════════════════════════════════════════════════════
#  Plots
# ═══════════════════════════════════════════════════════════════════

def _color(i):
    return COLORS[i % len(COLORS)]


def plot_unified_per_task(all_stats, labels, tasks, out_dir):
    """Grouped bar chart of UNIFIED score per task + AVG."""
    n = len(labels)
    display = list(tasks) + ["AVG"]
    fig, ax = plt.subplots(figsize=(max(10, len(display) * 1.2), 5))
    x = np.arange(len(display))
    bw = 0.8 / max(n, 1)

    for i, label in enumerate(labels):
        pt = all_stats[label]["per_task"]
        ov = all_stats[label]["overall"]
        vals = [pt[t]["UNIFIED"][0] if t in pt else 0 for t in tasks] + [ov["UNIFIED"][0]]
        offset = (i - (n - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw,
                      label=display_label(label), color=_color(i), alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

    # Separator line before AVG
    ax.axvline(len(tasks) - 0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=9)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylabel("UNIFIED Score (mean)")
    ax.set_title("UNIFIED Human-Likeness Score per Task")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "unified_per_task.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] unified_per_task.png")


def plot_unified_per_method(all_stats, labels, out_dir):
    """Single bar per method showing overall UNIFIED score."""
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 5))
    x = np.arange(len(labels))
    vals = [all_stats[l]["overall"]["UNIFIED"][0] for l in labels]
    colors = [_color(i) for i in range(len(labels))]

    bars = ax.bar(x, vals,
                  color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([display_label(label) for label in labels], fontsize=9)
    ax.set_ylabel("UNIFIED Score (mean)")
    ax.set_title("Overall UNIFIED Human-Likeness Score per Method")
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "unified_per_method.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] unified_per_method.png")


def plot_noMJE_per_task(all_stats, labels, tasks, out_dir):
    """Grouped bar chart of noMJE score per task + AVG."""
    n = len(labels)
    display = list(tasks) + ["AVG"]
    fig, ax = plt.subplots(figsize=(max(10, len(display) * 1.2), 5))
    x = np.arange(len(display))
    bw = 0.8 / max(n, 1)

    for i, label in enumerate(labels):
        pt = all_stats[label]["per_task"]
        ov = all_stats[label]["overall"]
        vals = [pt[t]["noMJE"][0] if t in pt else 0 for t in tasks] + [ov["noMJE"][0]]
        offset = (i - (n - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw,
                      label=display_label(label), color=_color(i), alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

    ax.axvline(len(tasks) - 0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=9)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylabel("UNIFIED (no MJE) Score (mean)")
    ax.set_title("UNIFIED (no MJE) Human-Likeness Score per Task")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noMJE_per_task.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] noMJE_per_task.png")


def plot_metric_per_task(all_stats, labels, tasks, metric, out_dir):
    """Grouped bar chart for a single metric per task + AVG."""
    n = len(labels)
    display = list(tasks) + ["AVG"]
    fig, ax = plt.subplots(figsize=(max(10, len(display) * 1.2), 5))
    x = np.arange(len(display))
    bw = 0.8 / max(n, 1)

    for i, label in enumerate(labels):
        pt = all_stats[label]["per_task"]
        ov = all_stats[label]["overall"]
        vals = [pt[t][metric][0] if t in pt else 0 for t in tasks] + [ov[metric][0]]
        offset = (i - (n - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw,
                      label=display_label(label), color=_color(i), alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

    ax.axvline(len(tasks) - 0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=9)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylabel(f"m_{metric} (mean)")
    ax.set_title(f"{metric} Score per Task")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{metric}_per_task.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] {metric}_per_task.png")


def plot_overall_bar(all_stats, labels, out_dir):
    """Grouped bar chart of overall average scores without noMJE."""
    n = len(labels)
    keys = PLOT_OVERALL_KEYS
    fig, ax = plt.subplots(figsize=(max(10, len(keys) * 1.5), 5))
    x = np.arange(len(keys))
    bw = 0.8 / max(n, 1)

    for i, label in enumerate(labels):
        ov = all_stats[label]["overall"]
        vals = [ov[k][0] for k in keys]
        offset = (i - (n - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw,
                      label=display_label(label), color=_color(i), alpha=0.85)
        for bar, v, key in zip(bars, vals, keys):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    _format_bar_value(key, v), ha="center", va="bottom", fontsize=7,
                    rotation=45 if key == "SUCCESS" else 0)

    ax.set_xticks(x)
    ax.set_xticklabels([_format_metric_label(key) for key in keys], fontsize=9)
    ax.set_ylabel("Score (mean)")
    ax.set_title("Overall Average Human-Likeness Scores")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overall_scores.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] overall_scores.png")


def plot_panel(all_stats, labels, tasks, out_dir):
    """Panel plot: one subplot per metric, each showing per-task bars."""
    n = len(labels)
    metrics_to_plot = METRIC_KEYS + ["UNIFIED", "SUCCESS", "COMBINED"]
    ncols = 4
    nrows = (len(metrics_to_plot) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    display = list(tasks) + ["AVG"]
    for idx, metric in enumerate(metrics_to_plot):
        r_, c_ = divmod(idx, ncols)
        ax = axes[r_, c_]
        x = np.arange(len(display))
        bw = 0.8 / max(n, 1)
        for i, label in enumerate(labels):
            pt = all_stats[label]["per_task"]
            ov = all_stats[label]["overall"]
            vals = [pt[t][metric][0] if t in pt else 0 for t in tasks] + [ov[metric][0]]
            offset = (i - (n - 1) / 2) * bw
            ax.bar(x + offset, vals, bw, label=display_label(label), color=_color(i), alpha=0.85)
        ax.axvline(len(tasks) - 0.5, color="grey", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(display, fontsize=7, rotation=45)
        ax.set_title(_format_metric_label(metric), fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis="y")
        if idx == 0:
            ax.legend(fontsize=7)

    # Hide unused subplots
    for idx in range(len(metrics_to_plot), nrows * ncols):
        r_, c_ = divmod(idx, ncols)
        axes[r_, c_].axis("off")

    fig.suptitle("Human-Likeness Scores per Task — " + " vs ".join(labels),
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "panel_all_metrics.png"), dpi=150)
    plt.close(fig)
    print(f"  [plot] panel_all_metrics.png")


def plot_success_unified_combined(all_stats, labels, out_dir):
    """Grouped bar chart for overall success, unified, and combined scores."""
    keys = ["SUCCESS", "UNIFIED", "COMBINED"]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(8, len(keys) * 2.0), 5))
    x = np.arange(len(keys))
    bw = 0.8 / max(n, 1)

    for i, label in enumerate(labels):
        ov = all_stats[label]["overall"]
        vals = [ov[key][0] for key in keys]
        offset = (i - (n - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw,
                      label=display_label(label), color=_color(i), alpha=0.85)
        for bar, value, key in zip(bars, vals, keys):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    _format_bar_value(key, value), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([_format_metric_label(key) for key in keys], fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("Overall Success, UNIFIED, and COMBINED Scores")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "success_unified_combined.png"), dpi=150)
    plt.close(fig)
    print("  [plot] success_unified_combined.png")


# ═══════════════════════════════════════════════════════════════════
#  Text report
# ═══════════════════════════════════════════════════════════════════

def write_report(all_stats, labels, tasks, out_dir, computed_success_rates=None,
                 manual_success_rates=None):
    """Write text summary report to file + print."""
    computed_success_rates = computed_success_rates or {}
    manual_success_rates = manual_success_rates or {}
    lines = []
    lines.append("=" * 90)
    lines.append("  HUMAN-LIKENESS COMPARISON REPORT")
    lines.append("=" * 90)
    lines.append(f"  Sources: {', '.join(labels)}")
    lines.append(f"  Tasks:   {', '.join(tasks)}")
    if computed_success_rates:
        lines.append("  Computed success_rate (%):")
        for label in labels:
            value = computed_success_rates.get(label, np.nan)
            if np.isfinite(value):
                lines.append(f"    {label}: {value:.2f}")
    if manual_success_rates:
        lines.append("  Provided success_rate_average (%):")
        for label in labels:
            value = manual_success_rates.get(label, np.nan)
            if np.isfinite(value):
                lines.append(f"    {label}: {value:.2f}")
    lines.append("")

    # Overall averages table
    header = f"{'Metric':<10}"
    for label in labels:
        header += f"  {label:>12}"
    if len(labels) >= 2:
        header += f"  {'Delta':>12}"
    lines.append(header)
    lines.append("-" * len(header))

    for k in BASE_SCORE_KEYS + ["SUCCESS", "COMBINED"]:
        row = f"{k:<10}"
        vals = []
        for label in labels:
            v = all_stats[label]["overall"][k][0]
            vals.append(v)
            row += f"  {v:>12.4f}"
        if len(labels) >= 2:
            d = vals[-1] - vals[0]
            row += f"  {'+' if d >= 0 else ''}{d:>11.4f}"
        lines.append(row)

    # Per-task UNIFIED
    lines.append("")
    lines.append("  Per-Task UNIFIED Scores:")
    header2 = f"{'Task':<8}"
    for label in labels:
        header2 += f"  {label:>12}"
    if len(labels) >= 2:
        header2 += f"  {'Delta':>12}"
    lines.append(header2)
    lines.append("-" * len(header2))

    for task in tasks:
        row = f"{task:<8}"
        vals = []
        for label in labels:
            pt = all_stats[label]["per_task"]
            v = pt[task]["UNIFIED"][0] if task in pt else 0.0
            vals.append(v)
            row += f"  {v:>12.4f}"
        if len(labels) >= 2:
            d = vals[-1] - vals[0]
            row += f"  {'+' if d >= 0 else ''}{d:>11.4f}"
        lines.append(row)

    # Per-task demo counts
    lines.append("")
    lines.append("  Demo counts per task:")
    for label in labels:
        pt = all_stats[label]["per_task"]
        counts = [f"{t}={pt[t]['UNIFIED'][2]}" if t in pt else f"{t}=0" for t in tasks]
        lines.append(f"    {label}: {', '.join(counts)}")

    lines.append("=" * 90)

    # Print + save
    for l in lines:
        print(l)

    p = os.path.join(out_dir, "comparison_report.txt")
    with open(p, "w") as f:
        for l in lines:
            f.write(l + "\n")
    print(f"\n  [report] {p}")

    summary = build_report_summary(
        all_stats,
        labels,
        tasks,
        computed_success_rates=computed_success_rates,
        manual_success_rates=manual_success_rates,
    )
    json_path = os.path.join(out_dir, "comparison_report.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  [json] {json_path}")


def write_csv_summary(all_stats, labels, tasks, out_dir):
    """Write CSV summary with per-task scores for all sources."""
    p = os.path.join(out_dir, "comparison_per_task.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        header = ["task"]
        for label in labels:
            for k in SCORE_KEYS:
                header.append(f"{label}_{k}")
            if "OVERALL" in all_stats[label]["overall"]:
                header.append(f"{label}_OVERALL")
        w.writerow(header)

        for task in tasks:
            row = [task]
            for label in labels:
                pt = all_stats[label]["per_task"]
                for k in SCORE_KEYS:
                    if task in pt:
                        row.append(f"{pt[task][k][0]:.6f}")
                    else:
                        row.append("")
                if "OVERALL" in all_stats[label]["overall"]:
                    if task in pt and pt[task]["OVERALL"][2] > 0:
                        row.append(f"{pt[task]['OVERALL'][0]:.6f}")
                    else:
                        row.append("")
            w.writerow(row)

        # Overall row
        row = ["OVERALL"]
        for label in labels:
            ov = all_stats[label]["overall"]
            for k in SCORE_KEYS:
                row.append(f"{ov[k][0]:.6f}")
            if "OVERALL" in ov:
                row.append(f"{ov['OVERALL'][0]:.6f}")
        w.writerow(row)

    print(f"  [csv] {p}")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Compare human-likeness scores across result directories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="Root result directories (each must contain aggregate/all_scores.csv)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Labels for each directory (default: directory basenames)")
    ap.add_argument("--output_dir", default="result/hl_compare",
                    help="Output directory for plots and report")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="Task short names to include (default: all found tasks in TASK_ORDER)")
    ap.add_argument("--eval_source", choices=["csv", "sim", "human"], default="csv",
                    help="Where to read scores from. "
                         "'csv' = aggregate/all_scores.csv (default), "
                         "'sim' = scan eval dirs for sim replay (eval_sim/eval_sim or eval_rollout), "
                         "'human' = scan eval dirs for offline trajectory (eval_human/eval_human)")
    ap.add_argument("--success_rates", nargs="+", type=float, default=None,
                    help="Optional manual overall success-rate overrides per label. "
                         "Values may be fractions (0.885) or percentages (88.5).")
    args = ap.parse_args()

    if args.labels is None:
        args.labels = [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    if len(args.labels) != len(args.dirs):
        ap.error("Number of --labels must match number of --dirs")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    all_stats = {}
    all_tasks_found = set()
    computed_success_rates = {}

    for dir_path, label in zip(args.dirs, args.labels):
        if args.eval_source == "csv":
            csv_path = find_csv(dir_path)
            if csv_path is None:
                print(f"[ERROR] Cannot find aggregate/all_scores.csv in {dir_path}")
                sys.exit(1)
            print(f"[{label}] Loading {csv_path}")
            rows = load_all_scores(csv_path)
        else:
            print(f"[{label}] Scanning eval dirs in {dir_path} (source={args.eval_source})")
            rows = load_scores_from_dirs(dir_path, eval_source=args.eval_source)
            if not rows:
                print(f"[ERROR] No eval results found in {dir_path}")
                sys.exit(1)

        rows = apply_success_lookup(rows, build_success_lookup(dir_path))

        by_task = aggregate_per_task(rows)
        per_task, overall = compute_stats(by_task)
        all_stats[label] = {"per_task": per_task, "overall": overall, "n_demos": len(rows)}
        computed_success_rates[label] = float(overall["SUCCESS"][0] * 100.0) if np.isfinite(overall["SUCCESS"][0]) else np.nan
        all_tasks_found.update(per_task.keys())
        print(f"  {len(rows)} demos, {len(per_task)} tasks, "
              f"UNIFIED={overall['UNIFIED'][0]:.4f}, SUCCESS={overall['SUCCESS'][0] * 100:.1f}%, "
              f"COMBINED={overall['COMBINED'][0]:.4f}")

    manual_success_rates = {}
    if args.success_rates is not None:
        for label, success_rate in zip(args.labels, args.success_rates):
            manual_success_rates[label] = float(_to_percent_fraction(float(success_rate)) * 100.0)

    try:
        apply_manual_success_rates(all_stats, args.labels, args.success_rates)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    # Determine task order
    if args.tasks:
        tasks = args.tasks
    else:
        tasks = [t for t in TASK_ORDER if t in all_tasks_found]
        # Add any unknown tasks at the end
        for t in sorted(all_tasks_found):
            if t not in tasks:
                tasks.append(t)

    print(f"\n[Compare] {len(args.labels)} sources, {len(tasks)} tasks")
    print(f"[Compare] Output → {args.output_dir}/\n")

    # Generate all outputs
    plot_unified_per_task(all_stats, args.labels, tasks, args.output_dir)
    plot_unified_per_method(all_stats, args.labels, args.output_dir)
    plot_noMJE_per_task(all_stats, args.labels, tasks, args.output_dir)
    for metric in METRIC_KEYS:
        plot_metric_per_task(all_stats, args.labels, tasks, metric, args.output_dir)
    plot_success_unified_combined(all_stats, args.labels, args.output_dir)
    plot_overall_bar(all_stats, args.labels, args.output_dir)
    plot_panel(all_stats, args.labels, tasks, args.output_dir)
    write_csv_summary(all_stats, args.labels, tasks, args.output_dir)

    print()
    write_report(all_stats, args.labels, tasks, args.output_dir,
                 computed_success_rates=computed_success_rates,
                 manual_success_rates=manual_success_rates)

    print(f"\n[Done] All outputs → {args.output_dir}/")


if __name__ == "__main__":
    main()
