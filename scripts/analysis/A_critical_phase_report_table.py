#!/usr/bin/env python3
"""Generate compact comparison tables from A_critical_phase_comparison bin sweep outputs."""

from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict


SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_OUT_DIR = os.path.join(SCRIPTS_DIR, "result", "libero_10_p27_vs_p28_comparison")
DEFAULT_REPORT_DIRNAME = "report"
DEFAULT_COMPUTE_DIRNAME = "compute"

METHOD_ORDER = ["2-Stage Jacobian NS", "SLSQP Optimization"]
SOURCE_ORDER = ["projector", "final"]
SOURCE_LABEL = {
    "projector": "Projector output",
    "final": "Final trajectory",
}
RANGES = [
    ("Overall", 0.0, 1.0),
    ("0.00-0.70", 0.0, 0.70),
    ("0.70-1.00", 0.70, 1.0),
]


def parse_args():
    ap = argparse.ArgumentParser(description="Generate report tables from critical-phase bin sweep CSV")
    ap.add_argument("--suite", default="libero_10_p27_vs_p28", help="Prefix namespace used when inferring file names")
    ap.add_argument("--out_prefix", default="libero_10_p27_vs_p28_critical_001", help="Existing comparison output prefix")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="Directory containing the existing comparison CSV outputs")
    ap.add_argument("--bin_sweep_csv_path", default=None, help="Optional explicit path to the existing bin sweep CSV")
    ap.add_argument("--report_dir", default=None, help="Optional explicit report output directory")
    ap.add_argument("--weighting_mode", choices=["weighted", "equal_bin"], default="weighted",
                    help="Use total_bin_frames weighting or give each bin one vote.")
    return ap.parse_args()


def resolve_bin_sweep_csv_path(args):
    if args.bin_sweep_csv_path:
        return args.bin_sweep_csv_path
    exact_root = os.path.join(args.out_dir, f"{args.out_prefix}_bin_sweep.csv")
    if os.path.exists(exact_root):
        return exact_root
    expected = os.path.join(args.out_dir, DEFAULT_COMPUTE_DIRNAME, f"{args.out_prefix}_bin_sweep.csv")
    if os.path.exists(expected):
        return expected
    candidates = sorted(glob.glob(os.path.join(args.out_dir, DEFAULT_COMPUTE_DIRNAME, "*_bin_sweep.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_bin_sweep.csv")))
    if not candidates:
        raise SystemExit(f"No bin sweep CSV found in out_dir={args.out_dir}")
    if len(candidates) > 1:
        raise SystemExit("Multiple bin sweep CSV files found. Provide --bin_sweep_csv_path or --out_prefix.")
    return candidates[0]


def read_csv_dicts(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def in_range(threshold: float, range_name: str, lower: float, upper: float) -> bool:
    if range_name == "Overall":
        return True
    if upper >= 1.0:
        return lower <= threshold <= upper + 1e-12
    return lower <= threshold < upper - 1e-12


def bin_average(rows, key: str, weighting_mode: str) -> float:
    if weighting_mode == "equal_bin":
        values = [float(row[key]) for row in rows]
        return sum(values) / len(values) if values else float("nan")

    total_weight = 0.0
    total_value = 0.0
    for row in rows:
        weight = float(row["total_bin_frames"])
        value = float(row[key])
        total_weight += weight
        total_value += weight * value
    return total_value / total_weight if total_weight else float("nan")


def format_value(value: float) -> str:
    return f"{value:.5f}"


def build_summary_rows(rows, weighting_mode: str):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["label"], row["trajectory_source"])].append(row)

    summary_rows = []
    diff_rows = []
    for range_name, lower, upper in RANGES:
        lookup = {}
        for method in METHOD_ORDER:
            for source in SOURCE_ORDER:
                items = grouped[(method, source)]
                selected = [row for row in items if in_range(float(row["threshold"]), range_name, lower, upper)]
                total_frames = sum(int(row["total_bin_frames"]) for row in selected)
                avg_pos = bin_average(selected, "frame_weighted_mean_pos_bin_mm", weighting_mode)
                avg_ori = bin_average(selected, "frame_weighted_mean_ori_bin_deg", weighting_mode)
                record = {
                    "range": range_name,
                    "stage": SOURCE_LABEL[source],
                    "method": method,
                    "total_bin_frames": str(total_frames),
                    "avg_position_error_mm": format_value(avg_pos),
                    "avg_orientation_excess_deg": format_value(avg_ori),
                }
                summary_rows.append(record)
                lookup[(method, source)] = (avg_pos, avg_ori, total_frames)

        for source in SOURCE_ORDER:
            first_pos, first_ori, total_frames = lookup[(METHOD_ORDER[0], source)]
            second_pos, second_ori, _ = lookup[(METHOD_ORDER[1], source)]
            diff_rows.append({
                "range": range_name,
                "stage": SOURCE_LABEL[source],
                "comparison": f"{METHOD_ORDER[0]} - {METHOD_ORDER[1]}",
                "total_bin_frames": str(total_frames),
                "position_error_diff_mm": format_value(first_pos - second_pos),
                "orientation_excess_diff_deg": format_value(first_ori - second_ori),
            })
    return summary_rows, diff_rows


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(fieldnames, rows):
    header = "| " + " | ".join(fieldnames) + " |"
    sep = "| " + " | ".join(["---"] * len(fieldnames)) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row[name]) for name in fieldnames) + " |")
    return "\n".join(lines)


def write_txt(path, summary_rows, diff_rows, source_csv_path, weighting_mode: str):
    summary_fields = [
        "range", "stage", "method", "total_bin_frames", "avg_position_error_mm", "avg_orientation_excess_deg",
    ]
    diff_fields = [
        "range", "stage", "comparison", "total_bin_frames", "position_error_diff_mm", "orientation_excess_diff_deg",
    ]
    with open(path, "w") as f:
        f.write("# Critical-Phase Comparison Report\n")
        f.write(f"source_csv: {source_csv_path}\n")
        f.write(f"weighting_mode: {weighting_mode}\n")
        f.write("\n")
        if weighting_mode == "weighted":
            f.write("Values are frame-weighted across bin rows: each row is weighted by total_bin_frames, so bins containing more frames contribute more to the final average.\n")
        else:
            f.write("Values are equal-bin averages: each bin contributes one vote, regardless of total_bin_frames.\n")
        f.write("\n")
        f.write("## Summary Table\n")
        f.write(markdown_table(summary_fields, summary_rows))
        f.write("\n\n")
        f.write("## Method Difference Table\n")
        f.write(markdown_table(diff_fields, diff_rows))
        f.write("\n")


def main():
    args = parse_args()
    csv_path = resolve_bin_sweep_csv_path(args)
    rows = read_csv_dicts(csv_path)
    if not rows:
        raise SystemExit(f"No rows found in {csv_path}")

    report_dir = args.report_dir or os.path.join(args.out_dir, DEFAULT_REPORT_DIRNAME)
    if not os.path.isabs(report_dir):
        report_dir = os.path.abspath(os.path.join(args.out_dir, report_dir))
    os.makedirs(report_dir, exist_ok=True)

    summary_rows, diff_rows = build_summary_rows(rows, args.weighting_mode)

    mode_tag = "weighted" if args.weighting_mode == "weighted" else "equal_bin"
    suffix = "report" if args.weighting_mode == "weighted" else f"{mode_tag}_report"

    summary_csv = os.path.join(report_dir, f"{args.out_prefix}_{suffix}_summary.csv")
    diff_csv = os.path.join(report_dir, f"{args.out_prefix}_{suffix}_diff.csv")
    report_txt = os.path.join(report_dir, f"{args.out_prefix}_{suffix}.txt")

    write_csv(
        summary_csv,
        ["range", "stage", "method", "total_bin_frames", "avg_position_error_mm", "avg_orientation_excess_deg"],
        summary_rows,
    )
    write_csv(
        diff_csv,
        ["range", "stage", "comparison", "total_bin_frames", "position_error_diff_mm", "orientation_excess_diff_deg"],
        diff_rows,
    )
    write_txt(report_txt, summary_rows, diff_rows, csv_path, args.weighting_mode)

    print(f"[OK] Wrote {summary_csv}")
    print(f"[OK] Wrote {diff_csv}")
    print(f"[OK] Wrote {report_txt}")


if __name__ == "__main__":
    main()