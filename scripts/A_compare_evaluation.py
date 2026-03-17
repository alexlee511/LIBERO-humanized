# A_compare_evaluation.py
"""
Compare human-likeness evaluation results across multiple versions.

Reads eval_demo/ and eval_human/ sub-folders from each result directory,
extracts per-timestep and average metrics, and produces:
  - 5 metric comparison plots (HJL, MJE, SOAq, SOAx, EEA)
  - 1 unified score comparison plot
  - A combined comparison summary table (TXT + CSV)

Usage:
    # Compare two or more versions:
    python A_compare_evaluation.py \
        --dirs eval_results_v8 eval_results_v9 \
        --labels v8 v9 \
        --include_demo \
        --out_dir compare_v8_v9

    # Single dir (auto-compares humanized vs original demo):
    python A_compare_evaluation.py \
        --dirs eval_results_v8 \
        --out_dir compare_v8

    # Multiple dirs without original demo:
    python A_compare_evaluation.py \
        --dirs eval_results_v8 eval_results_v9 \
        --labels v8 v9 \
        --no_demo \
        --out_dir compare_v8_v9
"""

import argparse
import os
import csv
import re
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]

WEIGHTS = {
    "EEA":  0.12,
    "SOAx": 0.12,
    "SOAq": 0.12,
    "HJL":  0.16,
    "MJE":  0.48,
}

X0 = {
    "EEA":  0.3,
    "SOAx": 0.2,
    "SOAq": 0.34,
    "HJL":  0.48,
    "MJE":  0.0002,
}

# Unified-score weights WITHOUT MJE (re-normalised to sum=1)
_NO_MJE_KEYS = ["HJL", "SOAq", "SOAx", "EEA"]
_NO_MJE_SUM = sum(WEIGHTS[k] for k in _NO_MJE_KEYS)
WEIGHTS_NO_MJE = {k: WEIGHTS[k] / _NO_MJE_SUM for k in _NO_MJE_KEYS}


# ═══════════════════════════════════════════════════════════════
#  Data loading
# ═══════════════════════════════════════════════════════════════

def load_timeseries(eval_subdir):
    """
    Load per-timestep metrics from an eval_demo/ or eval_human/ folder.
    Returns dict with keys like 'raw_HJL', 'm_HJL', ... and 'unified'.
    """
    ts_path = os.path.join(eval_subdir, "time_step_metrics.csv")
    uni_path = os.path.join(eval_subdir, "time_step_unified.csv")

    data = {}
    # time_step_metrics.csv: t, raw_HJL, raw_MJE, ..., m_HJL, m_MJE, ...
    with open(ts_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for col in rows[0]:
        if col == "t":
            continue
        data[col] = np.array([float(r[col]) for r in rows])

    # time_step_unified.csv: t, unified_score
    with open(uni_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    data["unified"] = np.array([float(r["unified_score"]) for r in rows])

    # Compute unified_noMJE from normalised per-metric columns
    T = len(data["unified"])
    noMJE = np.zeros(T)
    for k, w in WEIGHTS_NO_MJE.items():
        col = f"m_{k}"
        if col in data:
            noMJE += w * data[col]
    data["unified_noMJE"] = noMJE

    return data


def load_averages(eval_subdir):
    """
    Load average metric scores from average_metrics.txt and average_unified.txt.
    Returns dict: {'HJL': (raw_avg, norm_avg), ..., 'unified': float}
    """
    result = {}

    # average_metrics.txt lines like:
    #   m_HJL = 0.805581   (raw_avg=0.224129  x0=0.48)
    avg_path = os.path.join(eval_subdir, "average_metrics.txt")
    with open(avg_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            # parse: m_KEY = norm   (raw_avg=raw  x0=...)
            m = re.match(
                r"m_(\w+)\s*=\s*([\d.eE+-]+)\s+\(raw_avg=([\d.eE+-]+)", line
            )
            if m:
                key = m.group(1)
                norm_avg = float(m.group(2))
                raw_avg = float(m.group(3))
                result[key] = (raw_avg, norm_avg)

    # average_unified.txt:  unified_score = 0.146506
    uni_path = os.path.join(eval_subdir, "average_unified.txt")
    with open(uni_path, "r") as f:
        for line in f:
            if "unified_noMJE" in line:
                val = float(line.split("=")[1].strip())
                result["unified_noMJE"] = val
            elif "unified_score" in line:
                val = float(line.split("=")[1].strip())
                result["unified"] = val

    # Fallback: compute noMJE from per-metric averages if not in file
    if "unified_noMJE" not in result:
        s = 0.0
        for k, w in WEIGHTS_NO_MJE.items():
            if k in result and isinstance(result[k], tuple):
                s += w * result[k][1]  # norm_avg
        result["unified_noMJE"] = s

    return result


# ═══════════════════════════════════════════════════════════════
#  Plotting
# ═══════════════════════════════════════════════════════════════

# Use a perceptually distinct color cycle
COLORS = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:gray",
    "tab:olive", "tab:cyan",
]


def plot_metric(ax, metric_key, series_list, labels, use_raw=False):
    """Plot one metric across all series on the given axes."""
    col_name = f"raw_{metric_key}" if use_raw else f"m_{metric_key}"
    for i, (ts_data, label) in enumerate(zip(series_list, labels)):
        color = COLORS[i % len(COLORS)]
        ax.plot(ts_data[col_name], linewidth=1.0, label=label,
                color=color, alpha=0.85)
    ax.set_xlabel("Time Step")
    prefix = "Raw" if use_raw else "Normalized"
    ax.set_ylabel(f"{prefix} {metric_key}")
    ax.set_title(f"{metric_key} — {prefix} Score")
    if not use_raw:
        ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_unified(ax, series_list, labels, use_noMJE=False):
    """Plot unified score across all series."""
    key = "unified_noMJE" if use_noMJE else "unified"
    suffix = " (no MJE)" if use_noMJE else ""
    for i, (ts_data, label) in enumerate(zip(series_list, labels)):
        color = COLORS[i % len(COLORS)]
        ax.plot(ts_data[key], linewidth=1.0, label=label,
                color=color, alpha=0.85)
    ax.set_xlabel("Time Step")
    ax.set_ylabel(f"Unified Score{suffix}")
    ax.set_title(f"Unified Human-likeness Score{suffix}")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Compare human-likeness evaluation results across versions."
    )
    ap.add_argument(
        "--dirs", nargs="+", required=True,
        help="Eval result directories (e.g. eval_results_v8 eval_results_v9)."
    )
    ap.add_argument(
        "--labels", nargs="+", default=None,
        help="Short labels for each directory (same order). "
             "If omitted, uses folder names."
    )
    ap.add_argument(
        "--include_demo", action="store_true", default=None,
        help="Include the original demo evaluation "
             "(from eval_demo/ of the first --dirs entry). "
             "Auto-enabled when only one --dirs is given."
    )
    ap.add_argument(
        "--no_demo", action="store_true",
        help="Explicitly exclude the original demo even with a single dir."
    )
    ap.add_argument(
        "--out_dir", type=str, default="compare_results",
        help="Output directory for comparison plots and summary."
    )
    ap.add_argument(
        "--no_noMJE", action="store_true",
        help="Omit the UNIFIED(no MJE) plot. Panel becomes 2x3 (6 plots) "
             "instead of 2x4 (8 slots)."
    )
    args = ap.parse_args()

    dirs = args.dirs
    labels = args.labels if args.labels else [os.path.basename(d) for d in dirs]

    if len(labels) != len(dirs):
        raise ValueError(
            f"--labels count ({len(labels)}) must match --dirs count ({len(dirs)})"
        )

    os.makedirs(args.out_dir, exist_ok=True)

    # Auto-include demo when only one dir is given (unless --no_demo)
    include_demo = args.include_demo
    if include_demo is None:
        include_demo = (len(dirs) == 1) and (not args.no_demo)
    if args.no_demo:
        include_demo = False

    # ── Collect all series ──
    all_ts = []       # per-timestep data dicts
    all_avg = []      # average data dicts
    all_labels = []

    # Optionally include demo from the first directory
    if include_demo:
        demo_dir = os.path.join(dirs[0], "eval_demo")
        if os.path.isdir(demo_dir):
            all_ts.append(load_timeseries(demo_dir))
            all_avg.append(load_averages(demo_dir))
            all_labels.append("Original Demo")
            print(f"[OK] Loaded demo from {demo_dir}")
        else:
            print(f"[WARN] eval_demo/ not found in {dirs[0]}, skipping demo")

    # Load humanized results from each directory
    for d, label in zip(dirs, labels):
        human_dir = os.path.join(d, "eval_human")
        if not os.path.isdir(human_dir):
            print(f"[WARN] {human_dir} not found, skipping")
            continue
        all_ts.append(load_timeseries(human_dir))
        all_avg.append(load_averages(human_dir))
        all_labels.append(label)
        print(f"[OK] Loaded {label} from {human_dir}")

    if len(all_ts) < 1:
        print("[ERROR] No valid data loaded.")
        return

    print(f"\n[Info] Comparing {len(all_ts)} series: {all_labels}\n")

    # ── Per-metric normalized plots (individual) ──
    for metric in METRIC_KEYS:
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_metric(ax, metric, all_ts, all_labels, use_raw=False)
        fig.tight_layout()
        fp = os.path.join(args.out_dir, f"compare_{metric}.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")

    # ── Unified plot ──
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_unified(ax, all_ts, all_labels)
    fig.tight_layout()
    fp = os.path.join(args.out_dir, "compare_unified.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # ── Unified (no MJE) plot ──
    if not args.no_noMJE:
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_unified(ax, all_ts, all_labels, use_noMJE=True)
        fig.tight_layout()
        fp = os.path.join(args.out_dir, "compare_unified_noMJE.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")

    # ── All-in-one panel figure ──
    if args.no_noMJE:
        # 2×3 layout: 5 metrics + unified (no noMJE)
        fig, axes = plt.subplots(2, 3, figsize=(18, 9))
        for idx, metric in enumerate(METRIC_KEYS):
            row, col = divmod(idx, 3)
            plot_metric(axes[row, col], metric, all_ts, all_labels, use_raw=False)
        plot_unified(axes[1, 2], all_ts, all_labels)
        fig.suptitle("Human-likeness Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fp = os.path.join(args.out_dir, "compare_all_6panel.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")
    else:
        # 2×4 layout: 5 metrics + unified + noMJE + blank
        fig, axes = plt.subplots(2, 4, figsize=(24, 9))
        for idx, metric in enumerate(METRIC_KEYS):
            row, col = divmod(idx, 4)
            plot_metric(axes[row, col], metric, all_ts, all_labels, use_raw=False)
        plot_unified(axes[1, 1], all_ts, all_labels)
        plot_unified(axes[1, 2], all_ts, all_labels, use_noMJE=True)
        axes[1, 3].axis("off")
        fig.suptitle("Human-likeness Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fp = os.path.join(args.out_dir, "compare_all_panel.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")

    # ── Bar chart of average scores ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: per-metric bars
    ax = axes[0]
    x = np.arange(len(METRIC_KEYS))
    n_series = len(all_avg)
    bar_width = 0.8 / max(n_series, 1)
    for i, (avg, label) in enumerate(zip(all_avg, all_labels)):
        vals = [avg.get(k, (0, 0))[1] if isinstance(avg.get(k), tuple)
                else 0.0 for k in METRIC_KEYS]
        offset = (i - (n_series - 1) / 2) * bar_width
        ax.bar(x + offset, vals, bar_width * 0.9, label=label,
               color=COLORS[i % len(COLORS)], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_KEYS)
    ax.set_ylabel("Normalized Score (avg)")
    ax.set_title("Per-Metric Average Scores")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Right: unified bars
    ax = axes[1]
    uni_vals = [avg.get("unified", 0.0) for avg in all_avg]
    noMJE_vals = [avg.get("unified_noMJE", 0.0) for avg in all_avg]
    x = np.arange(len(all_labels))
    bw = 0.35
    bars1 = ax.bar(x - bw/2, uni_vals, bw, label="UNIFIED",
                   color=[COLORS[i % len(COLORS)] for i in range(len(all_labels))],
                   alpha=0.85)
    bars2 = ax.bar(x + bw/2, noMJE_vals, bw, label="noMJE",
                   color=[COLORS[i % len(COLORS)] for i in range(len(all_labels))],
                   alpha=0.50, hatch='//')
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=15, ha="right")
    ax.set_ylabel("Score (avg)")
    ax.set_title("Unified Human-likeness Score")
    ax.set_ylim(0, max(max(uni_vals), max(noMJE_vals)) * 1.3 if uni_vals else 1.0)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    # Add value labels on bars
    for bar, val in zip(bars1, uni_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars2, noMJE_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fp = os.path.join(args.out_dir, "compare_bar_chart.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # ── Summary table (console + TXT + CSV) ──
    header_labels = "  ".join(f"{lbl:>12}" for lbl in all_labels)

    lines = []
    lines.append("# Human-likeness Comparison Summary")
    lines.append(f"# Series: {', '.join(all_labels)}")
    lines.append("")

    # Table header
    col_hdr = f"{'Metric':<7} {'Wt':>5} {'x0':>8}"
    for lbl in all_labels:
        col_hdr += f"  {'Raw':>10} {'Norm':>8}"
    lines.append(col_hdr)
    lines.append("-" * len(col_hdr))

    for key in METRIC_KEYS:
        row = f"{key:<7} {WEIGHTS[key]:>5.2f} {X0[key]:>8.4f}"
        for avg in all_avg:
            if key in avg and isinstance(avg[key], tuple):
                raw_v, norm_v = avg[key]
            else:
                raw_v, norm_v = 0.0, 0.0
            row += f"  {raw_v:>10.5f} {norm_v:>8.4f}"
        lines.append(row)

    lines.append("-" * len(col_hdr))

    # Unified row
    row = f"{'UNIFIED':<7} {'':>5} {'':>8}"
    for avg in all_avg:
        u = avg.get("unified", 0.0)
        row += f"  {'':>10} {u:>8.4f}"
    lines.append(row)

    row = f"{'noMJE':<7} {'':>5} {'':>8}"
    for avg in all_avg:
        u = avg.get("unified_noMJE", 0.0)
        row += f"  {'':>10} {u:>8.4f}"
    lines.append(row)
    lines.append("")

    # Delta table (relative to first series)
    if len(all_avg) > 1:
        lines.append("")
        lines.append("# Delta relative to first series "
                      f"({all_labels[0]})")
        delta_hdr = f"{'Metric':<7}"
        for lbl in all_labels[1:]:
            delta_hdr += f"  {'D(' + lbl + ')':>14}"
        lines.append(delta_hdr)
        lines.append("-" * len(delta_hdr))

        base = all_avg[0]
        for key in METRIC_KEYS:
            row = f"{key:<7}"
            base_norm = base[key][1] if isinstance(base.get(key), tuple) else 0.0
            for avg in all_avg[1:]:
                norm_v = avg[key][1] if isinstance(avg.get(key), tuple) else 0.0
                d = norm_v - base_norm
                sign = "+" if d >= 0 else ""
                row += f"  {sign}{d:>13.4f}"
            lines.append(row)

        lines.append("-" * len(delta_hdr))
        row = f"{'UNIFIED':<7}"
        base_u = base.get("unified", 0.0)
        for avg in all_avg[1:]:
            d = avg.get("unified", 0.0) - base_u
            sign = "+" if d >= 0 else ""
            row += f"  {sign}{d:>13.4f}"
        lines.append(row)

        row = f"{'noMJE':<7}"
        base_u2 = base.get("unified_noMJE", 0.0)
        for avg in all_avg[1:]:
            d = avg.get("unified_noMJE", 0.0) - base_u2
            sign = "+" if d >= 0 else ""
            row += f"  {sign}{d:>13.4f}"
        lines.append(row)

    # Print to console
    print("\n" + "=" * 78)
    for line in lines:
        print(f"  {line}")
    print("=" * 78)

    # Write TXT
    txt_path = os.path.join(args.out_dir, "comparison_summary.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[OK] {txt_path}")

    # Write CSV
    csv_path = os.path.join(args.out_dir, "comparison_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["metric", "weight", "x0"]
        for lbl in all_labels:
            header += [f"raw_{lbl}", f"norm_{lbl}"]
        writer.writerow(header)

        for key in METRIC_KEYS:
            row = [key, WEIGHTS[key], X0[key]]
            for avg in all_avg:
                if key in avg and isinstance(avg[key], tuple):
                    raw_v, norm_v = avg[key]
                else:
                    raw_v, norm_v = 0.0, 0.0
                row += [f"{raw_v:.6f}", f"{norm_v:.6f}"]
            writer.writerow(row)

        row = ["UNIFIED", "", ""]
        for avg in all_avg:
            u = avg.get("unified", 0.0)
            row += ["", f"{u:.6f}"]
        writer.writerow(row)

        row = ["noMJE", "", ""]
        for avg in all_avg:
            u = avg.get("unified_noMJE", 0.0)
            row += ["", f"{u:.6f}"]
        writer.writerow(row)
    print(f"[OK] {csv_path}")

    print(f"\n[Done] All outputs in {args.out_dir}/")
    print(f"  ├── compare_HJL.png ... compare_EEA.png  (individual)")
    print(f"  ├── compare_unified.png")
    print(f"  ├── compare_all_6panel.png  (all metrics in one figure)")
    print(f"  ├── compare_bar_chart.png   (average scores bar chart)")
    print(f"  ├── comparison_summary.txt")
    print(f"  └── comparison_summary.csv")


if __name__ == "__main__":
    main()
