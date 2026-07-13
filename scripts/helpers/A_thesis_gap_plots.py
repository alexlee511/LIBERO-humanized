#!/usr/bin/env python3
"""Align per-task success gap with orientation excess gap for thesis plots.

This script consumes per-threshold per-task CSVs produced by
A_critical_phase_comparison.py and success_demo_*.txt roots from two compared
methods. It produces:
  - per-threshold correlation summary CSV/TXT
  - selected-threshold per-task alignment CSV/TXT
  - thesis-ready plots (scatter, threshold-correlation line, per-task bars)
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_OUT_DIR = os.path.join(SCRIPTS_DIR, "result", "analysis")


def parse_args():
    ap = argparse.ArgumentParser(description="Align success gap with orientation excess gap")
    ap.add_argument("--comparison_dir", required=True,
                    help="Directory containing *_tXX_per_task.csv files from A_critical_phase_comparison.py")
    ap.add_argument("--comparison_prefix", required=True,
                    help="Base prefix used by A_critical_phase_comparison.py before _tXX_per_task.csv")
    ap.add_argument("--success_root", action="append", default=[],
                    help="Success root containing success_demo_*.txt. Pass twice, one per compared label. If omitted, auto-detect from comparison per-demo CSVs.")
    ap.add_argument("--success_label", action="append", default=[],
                    help="Labels matching --success_root order. Must match comparison labels.")
    ap.add_argument("--plot_label", action="append", default=[],
                    help="Optional display labels for plots, ordered to match the resolved comparison labels.")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Threshold to use for the main per-task alignment plot. If omitted, auto-select the threshold with the largest absolute mean orientation excess gap.")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                    help="Directory to write CSV/TXT/plots")
    ap.add_argument("--out_prefix", default=None,
                    help="Optional output prefix")
    return ap.parse_args()


def normalize_labels(roots, labels):
    resolved = list(labels)
    while len(resolved) < len(roots):
        resolved.append(os.path.basename(os.path.abspath(roots[len(resolved)])))
    return resolved


def resolve_display_labels(labels, plot_labels):
    if not plot_labels:
        return {label: label for label in labels}
    if len(plot_labels) != len(labels):
        raise SystemExit(f"Expected {len(labels)} --plot_label values, got {len(plot_labels)}")
    return {label: display for label, display in zip(labels, plot_labels)}


def threshold_from_path(path: str) -> float:
    m = re.search(r"_t(\d+\.\d+|\d+)_per_task\.csv$", os.path.basename(path))
    if not m:
        raise ValueError(f"Cannot parse threshold from {path}")
    return float(m.group(1))


def load_task_metric_files(comparison_dir: str, comparison_prefix: str):
    pattern = os.path.join(comparison_dir, f"{comparison_prefix}_t*_per_task.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No per-task comparison CSVs found for pattern: {pattern}")

    threshold_rows = {}
    for path in files:
        threshold = threshold_from_path(path)
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["n_demos"] = int(float(row["n_demos"]))
            for key in ["mean_pos_all_mm", "mean_pos_critical_mm", "mean_ori_all_deg", "mean_ori_critical_deg"]:
                row[key] = float(row[key])
        threshold_rows[threshold] = rows
    return threshold_rows


def load_demo_metric_files(comparison_dir: str, comparison_prefix: str):
    pattern = os.path.join(comparison_dir, f"{comparison_prefix}_t*_per_demo.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No per-demo comparison CSVs found for pattern: {pattern}")

    threshold_rows = {}
    for path in files:
        threshold = threshold_from_path(path.replace("_per_demo.csv", "_per_task.csv"))
        with open(path, newline="") as f:
            threshold_rows[threshold] = list(csv.DictReader(f))
    return threshold_rows


def infer_suite_root_from_npz_path(npz_path: str) -> str:
    path = os.path.abspath(npz_path)
    demo_dir = os.path.dirname(path)
    humanized_dir = os.path.dirname(demo_dir)
    task_dir = os.path.dirname(humanized_dir)
    return os.path.dirname(task_dir)


def auto_detect_success_roots(demo_rows_by_threshold):
    label_roots = {}
    for threshold in sorted(demo_rows_by_threshold):
        for row in demo_rows_by_threshold[threshold]:
            label = row.get("label")
            npz_path = row.get("npz_path", "")
            if not label or not npz_path:
                continue
            root = infer_suite_root_from_npz_path(npz_path)
            if label in label_roots and os.path.abspath(label_roots[label]) != os.path.abspath(root):
                raise SystemExit(
                    f"Inconsistent auto-detected success roots for label {label}: {label_roots[label]} vs {root}"
                )
            label_roots[label] = root
    if not label_roots:
        raise SystemExit("Could not auto-detect success roots from comparison per-demo CSVs")
    return label_roots


def parse_success_file(path: str):
    result = {"task_success": False, "task_success_step": None}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key == "task_success":
                result[key] = value.lower() == "true"
            elif key == "task_success_step":
                result[key] = None if value in {"None", "-1"} else int(value)
    return result


def infer_task_demo_from_success_path(path: str):
    parts = os.path.normpath(path).split(os.sep)
    task_name = None
    demo_idx = None
    for part in parts:
        if part.endswith("_demo") and part != "humanized_demo":
            task_name = part[:-5]
        if part.startswith("demo_"):
            try:
                demo_idx = int(part.split("_")[-1])
            except ValueError:
                pass
    if task_name is None or demo_idx is None:
        raise ValueError(f"Could not infer task/demo from success path: {path}")
    return task_name, demo_idx


def load_success_task_rates(success_root: str, label: str):
    pattern = os.path.join(success_root, "**", "success_demo_*.txt")
    rows = []
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            task_name, demo_idx = infer_task_demo_from_success_path(path)
        except ValueError:
            continue
        info = parse_success_file(path)
        rows.append({
            "label": label,
            "task_name": task_name,
            "demo_idx": demo_idx,
            "task_success": 1.0 if info["task_success"] else 0.0,
            "success_path": path,
        })

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_name"]].append(row["task_success"])

    task_rates = {}
    for task_name, vals in grouped.items():
        task_rates[task_name] = float(np.mean(vals))
    return rows, task_rates


def align_threshold_rows(task_rows, success_rates, labels):
    first, second = labels
    task_metrics = defaultdict(dict)
    for row in task_rows:
        if row["label"] not in labels:
            continue
        task_metrics[row["task_name"]][row["label"]] = row

    aligned = []
    shared_tasks = sorted(task for task, item in task_metrics.items() if first in item and second in item and task in success_rates[first] and task in success_rates[second])
    for task_name in shared_tasks:
        first_row = task_metrics[task_name][first]
        second_row = task_metrics[task_name][second]
        success_first = success_rates[first][task_name]
        success_second = success_rates[second][task_name]
        aligned.append({
            "task_name": task_name,
            f"success_rate_{first}": success_first,
            f"success_rate_{second}": success_second,
            "success_gap_second_minus_first": success_second - success_first,
            "success_drop_first_minus_second": success_first - success_second,
            f"ori_critical_{first}": first_row["mean_ori_critical_deg"],
            f"ori_critical_{second}": second_row["mean_ori_critical_deg"],
            "ori_critical_gap_second_minus_first": second_row["mean_ori_critical_deg"] - first_row["mean_ori_critical_deg"],
            f"pos_all_{first}": first_row["mean_pos_all_mm"],
            f"pos_all_{second}": second_row["mean_pos_all_mm"],
            "pos_all_gap_second_minus_first": second_row["mean_pos_all_mm"] - first_row["mean_pos_all_mm"],
        })
    return aligned


def pearson_corr(xs, ys):
    if len(xs) < 2:
        return np.nan
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def short_task_name(task_name: str, max_len: int = 18) -> str:
    return task_name if len(task_name) <= max_len else task_name[:max_len - 3] + "..."


def write_outputs(correlation_rows, selected_rows, selected_threshold, labels, display_labels, args):
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = args.out_prefix or f"{args.comparison_prefix}_success_gap_alignment"
    corr_csv = os.path.join(args.out_dir, f"{prefix}_correlation_sweep.csv")
    corr_txt = os.path.join(args.out_dir, f"{prefix}_correlation_sweep_summary.txt")
    selected_csv = os.path.join(args.out_dir, f"{prefix}_t{selected_threshold:.2f}_per_task.csv")
    selected_txt = os.path.join(args.out_dir, f"{prefix}_t{selected_threshold:.2f}_summary.txt")

    with open(corr_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(correlation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(correlation_rows)

    with open(corr_txt, "w") as f:
        f.write("# Success gap vs orientation excess gap correlation sweep\n")
        f.write("# selected-threshold rule: use --threshold if provided; otherwise choose the threshold with the largest absolute mean orientation excess gap\n\n")
        for row in correlation_rows:
            f.write(
                f"threshold={row['threshold']:.2f} tasks={row['n_tasks']} "
                f"mean_ori_gap={row['mean_ori_gap_deg']:.6f} "
                f"mean_success_drop={row['mean_success_drop']:.6f} "
                f"corr_success_drop_vs_ori_gap={row['corr_success_drop_vs_ori_gap']:.6f}\n"
            )

    with open(selected_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected_rows)

    with open(selected_txt, "w") as f:
        f.write("# Selected-threshold task alignment\n")
        f.write(f"threshold={selected_threshold:.2f}\n")
        f.write("# This file is the per-task table for the single threshold chosen as the main thesis figure threshold.\n")
        f.write(f"first_label={labels[0]}\n")
        f.write(f"second_label={labels[1]}\n\n")
        for row in selected_rows:
            f.write(
                f"task={row['task_name']} "
                f"success_drop={row['success_drop_first_minus_second']:.6f} "
                f"ori_gap={row['ori_critical_gap_second_minus_first']:.6f} "
                f"pos_gap={row['pos_all_gap_second_minus_first']:.6f}\n"
            )

    plot_paths = write_plots(correlation_rows, selected_rows, selected_threshold, labels, display_labels, args, prefix)
    return [corr_csv, corr_txt, selected_csv, selected_txt], plot_paths


def write_plots(correlation_rows, selected_rows, selected_threshold, labels, display_labels, args, prefix):
    if plt is None:
        return []

    plot_paths = []
    first_label, second_label = labels
    first_display = display_labels[first_label]
    second_display = display_labels[second_label]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    thresholds = [row["threshold"] for row in correlation_rows]
    axes[0].plot(thresholds, [row["corr_success_drop_vs_ori_gap"] for row in correlation_rows], marker="o", color="tab:blue")
    axes[0].set_title("Correlation: success drop vs orientation excess gap")
    axes[0].set_xlabel("blend threshold")
    axes[0].set_ylabel("Pearson r")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(thresholds, [row["mean_ori_gap_deg"] for row in correlation_rows], marker="o", color="tab:orange")
    axes[1].set_title("Mean orientation excess gap")
    axes[1].set_xlabel("blend threshold")
    axes[1].set_ylabel("deg")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    path = os.path.join(args.out_dir, f"{prefix}_correlation_sweep.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, [row["mean_ori_gap_deg"] for row in correlation_rows], marker="o", color="tab:orange")
    ax.set_title(f"Orientation Excess Gap: {second_display} - {first_display}")
    ax.set_xlabel("blend threshold")
    ax.set_ylabel("orientation excess gap (deg)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = os.path.join(args.out_dir, f"{prefix}_threshold_gap_only.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        [row["ori_critical_gap_second_minus_first"] for row in selected_rows],
        [row["success_drop_first_minus_second"] for row in selected_rows],
        color="tab:red",
        alpha=0.8,
    )
    for row in selected_rows:
        ax.annotate(short_task_name(row["task_name"], 12),
                    (row["ori_critical_gap_second_minus_first"], row["success_drop_first_minus_second"]),
                    fontsize=7, alpha=0.8)
    ax.set_title(f"Success drop vs orientation excess gap @ threshold={selected_threshold:.2f}")
    ax.set_xlabel(f"Orientation excess gap ({second_display} - {first_display}) [deg]")
    ax.set_ylabel(f"Success drop ({first_display} - {second_display})")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = os.path.join(args.out_dir, f"{prefix}_t{selected_threshold:.2f}_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    x = np.arange(len(selected_rows))
    task_labels = [short_task_name(row["task_name"], 14) for row in selected_rows]
    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(selected_rows) * 1.1), 9), sharex=True)
    axes[0].bar(x, [row["ori_critical_gap_second_minus_first"] for row in selected_rows], color="tab:orange", alpha=0.85)
    axes[0].set_ylabel("deg")
    axes[0].set_title(f"Per-task orientation excess gap ({second_display} - {first_display})")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[1].bar(x, [row["success_drop_first_minus_second"] for row in selected_rows], color="tab:blue", alpha=0.85)
    axes[1].set_ylabel("success drop")
    axes[1].set_title(f"Per-task success drop ({first_display} - {second_display})")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(task_labels, rotation=45, ha="right")
    fig.tight_layout()
    path = os.path.join(args.out_dir, f"{prefix}_t{selected_threshold:.2f}_per_task.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    return plot_paths


def main():
    args = parse_args()
    threshold_rows = load_task_metric_files(args.comparison_dir, args.comparison_prefix)
    demo_rows_by_threshold = load_demo_metric_files(args.comparison_dir, args.comparison_prefix)

    if args.success_root:
        if len(args.success_root) != 2:
            raise SystemExit("Provide exactly two --success_root values")
        success_labels = normalize_labels(args.success_root, args.success_label)
        if len(success_labels) != 2:
            raise SystemExit("Could not resolve exactly two success labels")
        success_root_map = {label: root for label, root in zip(success_labels, args.success_root)}
    else:
        success_root_map = auto_detect_success_roots(demo_rows_by_threshold)
        success_labels = sorted(success_root_map)

    success_rates = {}
    for label in success_labels:
        root = success_root_map[label]
        _, task_rates = load_success_task_rates(root, label)
        success_rates[label] = task_rates

    all_labels = sorted({row["label"] for rows in threshold_rows.values() for row in rows})
    if sorted(success_labels) != all_labels:
        raise SystemExit(f"Success labels {success_labels} do not match comparison labels {all_labels}")
    labels = success_labels
    display_labels = resolve_display_labels(labels, args.plot_label)

    correlation_rows = []
    aligned_by_threshold = {}
    for threshold, rows in sorted(threshold_rows.items()):
        aligned = align_threshold_rows(rows, success_rates, labels)
        if not aligned:
            continue
        aligned_by_threshold[threshold] = aligned
        correlation_rows.append({
            "threshold": threshold,
            "n_tasks": len(aligned),
            "mean_ori_gap_deg": float(np.mean([row["ori_critical_gap_second_minus_first"] for row in aligned])),
            "mean_success_drop": float(np.mean([row["success_drop_first_minus_second"] for row in aligned])),
            "corr_success_drop_vs_ori_gap": pearson_corr(
                [row["ori_critical_gap_second_minus_first"] for row in aligned],
                [row["success_drop_first_minus_second"] for row in aligned],
            ),
        })

    if not correlation_rows:
        raise SystemExit("No overlapping task-level metrics/success rates found")

    if args.threshold is not None:
        selected_threshold = min(aligned_by_threshold, key=lambda t: abs(t - args.threshold))
    else:
        selected_threshold = max(correlation_rows, key=lambda row: abs(row["mean_ori_gap_deg"]))["threshold"]

    selected_rows = aligned_by_threshold[selected_threshold]
    output_files, plot_paths = write_outputs(correlation_rows, selected_rows, selected_threshold, labels, display_labels, args)
    for path in output_files + plot_paths:
        print(f"[OK] Wrote {path}")


if __name__ == "__main__":
    main()
