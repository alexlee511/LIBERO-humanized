#!/usr/bin/env python3
"""
A_compare_cycle_tests.py
========================
Compare two or more cycle test results side-by-side.

For each test directory, loads cycle_test_results.json and extracts
success rates at the specified retry thresholds.

Output:
  1. overall_compare.png  — Overall avg SR bar per test, with range (min–max across cycles)
  2. per_task_compare.png — Per-task avg SR bar per test, with range
  3. compare_report.txt   — Text summary

Usage:
  # Compare original vs humanized at retry thresholds 3 and 10
  python A_compare_cycle_tests.py \
      --dirs result/cycle_test_orig result/cycle_test_humanized \
      --labels Original Humanized \
      --thresholds 3 10 \
      --output_dir result/compare_orig_vs_humanized

  # Compare three variants at threshold 5
  python A_compare_cycle_tests.py \
      --dirs result/cycle_test_orig result/cycle_test_v14 result/cycle_test_v22 \
      --labels Original V14 V22 \
      --thresholds 5
"""

import argparse
import json
import os
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

ALL_TASKS = ["KS3", "KS4", "KS6", "KS8", "LR1", "LR2a", "LR2b", "LR5", "LR6", "SS1"]


def load_results(result_dir):
    """Load cycle_test_results.json from a directory."""
    path = os.path.join(result_dir, "cycle_test_results.json")
    if not os.path.isfile(path):
        print(f"[ERROR] Not found: {path}")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def get_report(data, threshold):
    """Get report for a given threshold. Returns the report dict or None."""
    reports = data.get("reports", {})
    key = str(threshold)
    return reports.get(key)


def plot_overall_compare(entries, thresholds, output_dir):
    """Bar chart comparing overall SR across tests, with range bars (min–max across cycles)."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping overall compare plot")
        return

    for K in thresholds:
        fig, ax = plt.subplots(figsize=(max(5, len(entries) * 1.5), 5))
        labels = []
        means = []
        mins = []
        maxs = []

        for label, data in entries:
            r = get_report(data, K)
            if r is None:
                print(f"  [WARN] No report at threshold {K} for {label}")
                continue
            ovr = r["overall"]
            sr_mean = ovr["mean_sr"] * 100
            cycle_srs = [s * 100 for s in ovr["per_cycle_sr"]]
            labels.append(label)
            means.append(sr_mean)
            mins.append(min(cycle_srs) if cycle_srs else sr_mean)
            maxs.append(max(cycle_srs) if cycle_srs else sr_mean)

        if not labels:
            continue

        x = np.arange(len(labels))
        err_low = [m - mn for m, mn in zip(means, mins)]
        err_high = [mx - m for m, mx in zip(means, maxs)]
        colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))

        ax.bar(x, means, yerr=[err_low, err_high], capsize=6,
               color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"Overall Success Rate (≤{K} retries)")
        ax.set_ylim(0, 105)
        for i, (m, lo, hi) in enumerate(zip(means, err_low, err_high)):
            ax.text(i, m + hi + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        path = os.path.join(output_dir, f"overall_compare_retry{K}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")


def plot_per_task_compare(entries, thresholds, output_dir):
    """Grouped bar chart: per-task SR comparison across tests, with range bars."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping per-task compare plot")
        return

    for K in thresholds:
        # Collect data
        valid_entries = []
        for label, data in entries:
            r = get_report(data, K)
            if r is None:
                continue
            valid_entries.append((label, r))

        if not valid_entries:
            continue

        n_tests = len(valid_entries)
        n_tasks = len(ALL_TASKS)

        fig, ax = plt.subplots(figsize=(max(12, n_tasks * n_tests * 0.5), 6))
        x = np.arange(n_tasks)
        width = 0.8 / n_tests
        colors = plt.cm.Set2(np.linspace(0, 1, n_tests))

        for i, (label, report) in enumerate(valid_entries):
            means = []
            err_low = []
            err_high = []
            for t in ALL_TASKS:
                ts = report["per_task"][t]
                sr_mean = ts["mean_sr"] * 100
                cycle_srs = [s * 100 for s in ts["per_cycle_sr"]]
                means.append(sr_mean)
                err_low.append(max(0, sr_mean - (min(cycle_srs) if cycle_srs else sr_mean)))
                err_high.append(max(0, (max(cycle_srs) if cycle_srs else sr_mean) - sr_mean))

            offset = (i - (n_tests - 1) / 2) * width
            bars = ax.bar(x + offset, means, width, yerr=[err_low, err_high],
                   capsize=2, label=label, color=colors[i],
                   edgecolor="black", linewidth=0.3, alpha=0.85)
            for bar, m in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f"{m:.1f}", ha="center", va="bottom", fontsize=6, rotation=45)

        ax.set_xticks(x)
        ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
        ax.set_xlabel("Task")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"Per-Task Success Rate (≤{K} retries)")
        ax.set_ylim(0, 105)
        ax.legend(title="Test")
        fig.tight_layout()
        path = os.path.join(output_dir, f"per_task_compare_retry{K}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")


def write_compare_report(entries, thresholds, output_dir):
    """Write text comparison report."""
    lines = []
    lines.append("=" * 80)
    lines.append("CYCLE TEST COMPARISON")
    lines.append("=" * 80)
    lines.append("")

    for K in thresholds:
        lines.append(f"--- ≤{K} retries ---")
        lines.append("")

        # Overall table
        has_hl = False
        has_combined = False
        for label, data in entries:
            r = get_report(data, K)
            if r and "hl_unified" in r["overall"]:
                has_hl = True
            if r and "combined_score" in r["overall"]:
                has_combined = True

        header = f"{'Test':<25} {'Mean SR':>10} {'Std':>8} {'Min':>8} {'Max':>8}"
        if has_hl:
            header += f" {'HL_UNI':>10}"
        if has_combined:
            header += f" {'COMBINED':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for label, data in entries:
            r = get_report(data, K)
            if r is None:
                lines.append(f"{label:<25} {'N/A':>10}")
                continue
            ovr = r["overall"]
            sr = ovr["mean_sr"] * 100
            std = ovr["std_sr"] * 100
            cycle_srs = [s * 100 for s in ovr["per_cycle_sr"]]
            mn = min(cycle_srs) if cycle_srs else sr
            mx = max(cycle_srs) if cycle_srs else sr
            row = f"{label:<25} {sr:>9.1f}% {std:>7.1f}% {mn:>7.1f}% {mx:>7.1f}%"
            if has_hl:
                uni = ovr.get("hl_unified", 0)
                row += f" {uni:>10.4f}"
            if has_combined:
                comb = ovr.get("combined_score", 0)
                row += f" {comb:>10.4f}"
            lines.append(row)

        lines.append("")

        # Per-task table
        lines.append(f"Per-task SR (≤{K} retries):")
        task_header = f"{'Task':<8}"
        for label, _ in entries:
            task_header += f" {label:>14}"
        lines.append(task_header)
        lines.append("-" * len(task_header))

        for t in ALL_TASKS:
            row = f"{t:<8}"
            for label, data in entries:
                r = get_report(data, K)
                if r is None:
                    row += f" {'N/A':>14}"
                else:
                    ts = r["per_task"][t]
                    sr = ts["mean_sr"] * 100
                    std = ts["std_sr"] * 100
                    row += f" {sr:>6.1f}±{std:>4.1f}%"
            lines.append(row)

        # Per-task HL + COMBINED table (if available)
        if has_hl:
            lines.append("")
            lines.append(f"Per-task HL & COMBINED (≤{K} retries):")
            task_header2 = f"{'Task':<8}"
            for label, _ in entries:
                task_header2 += f" {label+' UNI':>14} {label+' COMB':>14}"
            lines.append(task_header2)
            lines.append("-" * len(task_header2))

            for t in ALL_TASKS:
                row = f"{t:<8}"
                for label, data in entries:
                    r = get_report(data, K)
                    if r is None:
                        row += f" {'N/A':>14} {'N/A':>14}"
                    else:
                        ts = r["per_task"][t]
                        uni = ts.get("hl_metrics", {}).get("unified_score", 0)
                        comb = ts.get("combined_score", ts["mean_sr"] * uni)
                        row += f" {uni:>14.4f} {comb:>14.4f}"
                lines.append(row)

        lines.append("")

    txt = "\n".join(lines)
    path = os.path.join(output_dir, "compare_report.txt")
    with open(path, "w") as f:
        f.write(txt)
    print(f"  Saved: {path}")
    print(txt)


def plot_hl_compare(entries, output_dir, filename="hl_compare.png"):
    """Per-task UNIFIED (HL) comparison across tests at max available threshold."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping HL compare plot")
        return

    # For each entry, pick the highest threshold
    valid_entries = []
    for label, data in entries:
        reports = data.get("reports", {})
        if not reports:
            continue
        max_K = str(max(int(k) for k in reports.keys()))
        r = reports[max_K]
        valid_entries.append((label, r, int(max_K)))

    if not valid_entries:
        return

    # Check any HL data exists
    any_hl = False
    for _, r, _ in valid_entries:
        for t in ALL_TASKS:
            if r["per_task"][t].get("hl_metrics", {}).get("unified_score", 0) != 0:
                any_hl = True
                break
        if any_hl:
            break
    if not any_hl:
        print("  [WARN] No HL data in any entry, skipping HL compare plot")
        return

    n_tests = len(valid_entries)
    n_tasks = len(ALL_TASKS)

    fig, ax = plt.subplots(figsize=(max(12, n_tasks * n_tests * 0.5), 6))
    x = np.arange(n_tasks)
    width = 0.8 / n_tests
    colors = plt.cm.Set2(np.linspace(0, 1, n_tests))

    for i, (label, r, mk) in enumerate(valid_entries):
        vals = [r["per_task"][t].get("hl_metrics", {}).get("unified_score", 0)
                for t in ALL_TASKS]
        offset = (i - (n_tests - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=f"{label})",
               color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("UNIFIED Score")
    ax.set_title("Per-Task Human-Likeness (UNIFIED) Comparison")
    ax.legend(title="Test")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def _get_combined_per_task(report):
    """Extract per-task COMBINED scores from a report dict."""
    vals = {}
    for t in ALL_TASKS:
        ts = report["per_task"][t]
        if "combined_score" in ts:
            vals[t] = ts["combined_score"]
        else:
            uni = ts.get("hl_metrics", {}).get("unified_score", 0)
            vals[t] = ts["mean_sr"] * uni
    return vals


def _get_combined_overall(report):
    """Get overall COMBINED from a report, computing if needed."""
    if "combined_score" in report["overall"]:
        return report["overall"]["combined_score"]
    per_task = _get_combined_per_task(report)
    vals = list(per_task.values())
    return float(np.mean(vals)) if vals else 0


def plot_combined_overall_compare(entries, thresholds, output_dir):
    """Overall COMBINED score comparison bar chart at each threshold."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping combined overall compare")
        return

    for K in thresholds:
        valid = []
        for label, data in entries:
            r = get_report(data, K)
            if r is None:
                continue
            comb = _get_combined_overall(r)
            valid.append((label, comb))

        if not valid:
            continue

        fig, ax = plt.subplots(figsize=(max(5, len(valid) * 1.5), 5))
        labels = [v[0] for v in valid]
        vals = [v[1] for v in valid]
        x = np.arange(len(labels))
        colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))

        ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("COMBINED Score")
        ax.set_title(f"Overall COMBINED Score (≤{K} retries)")
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        path = os.path.join(output_dir, f"combined_overall_retry{K}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")


def plot_per_task_combined_compare(entries, thresholds, output_dir):
    """Per-task COMBINED (SR * UNIFIED) comparison at each threshold."""
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping per-task combined compare")
        return

    for K in thresholds:
        valid_entries = []
        for label, data in entries:
            r = get_report(data, K)
            if r is None:
                continue
            valid_entries.append((label, r))

        if not valid_entries:
            continue

        n_tests = len(valid_entries)
        n_tasks = len(ALL_TASKS)

        fig, ax = plt.subplots(figsize=(max(12, n_tasks * n_tests * 0.5), 6))
        x = np.arange(n_tasks)
        width = 0.8 / n_tests
        colors = plt.cm.Set2(np.linspace(0, 1, n_tests))

        for i, (label, r) in enumerate(valid_entries):
            per_task = _get_combined_per_task(r)
            vals = [per_task[t] for t in ALL_TASKS]
            offset = (i - (n_tests - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=label,
                   color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

        ax.set_xticks(x)
        ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
        ax.set_xlabel("Task")
        ax.set_ylabel("COMBINED Score (SR × UNIFIED)")
        ax.set_title(f"Per-Task COMBINED Score (≤{K} retries)")
        ax.legend(title="Test")
        fig.tight_layout()
        path = os.path.join(output_dir, f"combined_per_task_retry{K}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")


def plot_custom_combined_overall(entries, custom_map, output_dir,
                                 filename="custom_combined_overall.png"):
    """Overall COMBINED comparison with different thresholds per test.

    custom_map: dict mapping label → threshold (e.g. {"Original": 3, "Humanized": 10})
    """
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping custom combined overall")
        return

    labels = []
    vals = []
    bar_labels = []
    for label, data in entries:
        K = custom_map.get(label)
        if K is None:
            continue
        r = get_report(data, K)
        if r is None:
            print(f"  [WARN] No report at threshold {K} for {label}")
            continue
        comb = _get_combined_overall(r)
        labels.append(label)
        vals.append(comb)
        bar_labels.append(f"{label}\n")

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.5), 5))
    x = np.arange(len(labels))
    colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))

    ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel("COMBINED Score")
    ax.set_title("Overall COMBINED Score")
    ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_custom_combined_per_task(entries, custom_map, output_dir,
                                  filename="custom_combined_per_task.png"):
    """Per-task COMBINED comparison with different thresholds per test.

    custom_map: dict mapping label → threshold
    """
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping custom combined per-task")
        return

    valid = []
    for label, data in entries:
        K = custom_map.get(label)
        if K is None:
            continue
        r = get_report(data, K)
        if r is None:
            continue
        valid.append((label, r, K))

    if not valid:
        return

    n_tests = len(valid)
    n_tasks = len(ALL_TASKS)

    fig, ax = plt.subplots(figsize=(max(12, n_tasks * n_tests * 0.5), 6))
    x = np.arange(n_tasks)
    width = 0.8 / n_tests
    colors = plt.cm.Set2(np.linspace(0, 1, n_tests))

    for i, (label, r, K) in enumerate(valid):
        per_task = _get_combined_per_task(r)
        vals = [per_task[t] for t in ALL_TASKS]
        offset = (i - (n_tests - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=f"{label}",
               color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("COMBINED Score (SR × UNIFIED)")
    ax.set_title("Per-Task COMBINED Score")
    ax.legend(title="Test")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_custom_sr_overall(entries, custom_map, output_dir,
                           filename="custom_sr_overall.png"):
    """Overall SR comparison with different thresholds per test.

    custom_map: dict mapping label → threshold (e.g. {"Original": 3, "Humanized": 10})
    """
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping custom SR overall")
        return

    labels = []
    means = []
    err_low = []
    err_high = []
    bar_labels = []
    for label, data in entries:
        K = custom_map.get(label)
        if K is None:
            continue
        r = get_report(data, K)
        if r is None:
            print(f"  [WARN] No report at threshold {K} for {label}")
            continue
        ovr = r["overall"]
        sr_mean = ovr["mean_sr"] * 100
        cycle_srs = [s * 100 for s in ovr["per_cycle_sr"]]
        labels.append(label)
        means.append(sr_mean)
        err_low.append(max(0, sr_mean - (min(cycle_srs) if cycle_srs else sr_mean)))
        err_high.append(max(0, (max(cycle_srs) if cycle_srs else sr_mean) - sr_mean))
        bar_labels.append(f"{label}\n")

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.5), 5))
    x = np.arange(len(labels))
    colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))

    ax.bar(x, means, yerr=[err_low, err_high], capsize=6,
           color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Overall Success Rate")
    ax.set_ylim(0, 105)
    for i, (m, hi) in enumerate(zip(means, err_high)):
        ax.text(i, m + hi + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_custom_sr_per_task(entries, custom_map, output_dir,
                            filename="custom_sr_per_task.png"):
    """Per-task SR comparison with different thresholds per test.

    custom_map: dict mapping label → threshold
    """
    if not HAS_MPL:
        print("  [WARN] matplotlib not available, skipping custom SR per-task")
        return

    valid = []
    for label, data in entries:
        K = custom_map.get(label)
        if K is None:
            continue
        r = get_report(data, K)
        if r is None:
            continue
        valid.append((label, r, K))

    if not valid:
        return

    n_tests = len(valid)
    n_tasks = len(ALL_TASKS)

    fig, ax = plt.subplots(figsize=(max(12, n_tasks * n_tests * 0.5), 6))
    x = np.arange(n_tasks)
    width = 0.8 / n_tests
    colors = plt.cm.Set2(np.linspace(0, 1, n_tests))

    for i, (label, r, K) in enumerate(valid):
        means = []
        errs_lo = []
        errs_hi = []
        for t in ALL_TASKS:
            ts = r["per_task"][t]
            sr_mean = ts["mean_sr"] * 100
            cycle_srs = [s * 100 for s in ts["per_cycle_sr"]]
            means.append(sr_mean)
            errs_lo.append(max(0, sr_mean - (min(cycle_srs) if cycle_srs else sr_mean)))
            errs_hi.append(max(0, (max(cycle_srs) if cycle_srs else sr_mean) - sr_mean))
        offset = (i - (n_tests - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=[errs_lo, errs_hi],
               capsize=2, label=f"{label}",
               color=colors[i], edgecolor="black", linewidth=0.3, alpha=0.85)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{m:.1f}", ha="center", va="bottom", fontsize=6, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_TASKS, rotation=45, ha="right")
    ax.set_xlabel("Task")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Per-Task Success Rate")
    ax.set_ylim(0, 105)
    ax.legend(title="Test")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    ap = argparse.ArgumentParser(
        description="Compare two or more cycle test results")
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="Cycle test output directories to compare")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Labels for each test (default: directory basenames)")
    ap.add_argument("--thresholds", type=int, nargs="+", default=[3, 5, 10],
                    help="Retry thresholds to compare (default: 3 5 10)")
    ap.add_argument("--custom", nargs="+", default=None,
                    help="Custom per-subject thresholds for COMBINED comparison. "
                         "Format: Label:K  (e.g. Original:3 Humanized:10). "
                         "Generates separate overall + per-task COMBINED plots "
                         "using different retry thresholds per subject.")
    ap.add_argument("--output_dir", default=None,
                    help="Output directory for comparison report/plots")
    args = ap.parse_args()

    if args.labels is None:
        args.labels = [os.path.basename(d.rstrip("/")) for d in args.dirs]
    if len(args.labels) != len(args.dirs):
        ap.error("Number of --labels must match number of --dirs")

    # Parse --custom into a dict
    custom_map = None
    if args.custom:
        custom_map = {}
        for item in args.custom:
            if ":" not in item:
                ap.error(f"--custom format must be Label:K, got '{item}'")
            label, k_str = item.rsplit(":", 1)
            try:
                custom_map[label] = int(k_str)
            except ValueError:
                ap.error(f"--custom threshold must be integer, got '{k_str}' in '{item}'")
        # Validate labels exist
        for cl in custom_map:
            if cl not in args.labels:
                ap.error(f"--custom label '{cl}' not in --labels {args.labels}")

    if args.output_dir is None:
        scripts_dir = os.path.dirname(os.path.abspath(__file__))
        args.output_dir = os.path.join(scripts_dir, "result", "cycle_compare")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load all results
    entries = []
    for label, d in zip(args.labels, args.dirs):
        data = load_results(d)
        entries.append((label, data))
        avail = sorted(int(k) for k in data.get("reports", {}).keys())
        print(f"  Loaded {label}: thresholds {avail}")

    # Validate thresholds
    for K in args.thresholds:
        for label, data in entries:
            if str(K) not in data.get("reports", {}):
                print(f"  [WARN] Threshold {K} not in {label}")

    print(f"\nComparing {len(entries)} tests at thresholds {args.thresholds}")
    print(f"Output: {args.output_dir}\n")

    # Generate outputs
    write_compare_report(entries, args.thresholds, args.output_dir)
    plot_overall_compare(entries, args.thresholds, args.output_dir)
    plot_per_task_compare(entries, args.thresholds, args.output_dir)
    plot_hl_compare(entries, args.output_dir)
    plot_combined_overall_compare(entries, args.thresholds, args.output_dir)
    plot_per_task_combined_compare(entries, args.thresholds, args.output_dir)

    # Custom threshold comparison
    if custom_map:
        print(f"\nCustom threshold comparison: {custom_map}")
        plot_custom_sr_overall(entries, custom_map, args.output_dir)
        plot_custom_sr_per_task(entries, custom_map, args.output_dir)
        plot_custom_combined_overall(entries, custom_map, args.output_dir)
        plot_custom_combined_per_task(entries, custom_map, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
