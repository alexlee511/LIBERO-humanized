#!/usr/bin/env python3
"""Generate per-task text summaries for humanized and original result roots.

For each directory under scripts/result/humanized_npz that contains
aggregate/all_scores.csv, this script writes:
  - task_eval.txt
  - task_eval_original.txt

Each file contains one row per task with:
  success_rate, HJL, MJE, SOAq, SOAx, EEA, noMJE, UNIFIED, COMBINED(=OVERALL)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List


SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from A_find_demo import get_task_map


DEFAULT_HUMANIZED_ROOT = os.path.join(SCRIPTS_DIR, "result", "humanized_npz")
DEFAULT_ORIGINAL_ROOT = os.path.join(SCRIPTS_DIR, "result", "original_npz")

METRIC_COLUMNS = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "noMJE", "UNIFIED", "OVERALL"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humanized_root", default=DEFAULT_HUMANIZED_ROOT)
    parser.add_argument("--original_root", default=DEFAULT_ORIGINAL_ROOT)
    return parser.parse_args()


def infer_suite_from_root_name(root_name: str) -> str | None:
    for suite in ["libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial"]:
        if root_name.startswith(f"{suite}_humanized"):
            return suite
    return None


def normalize_task_name(task: str, suite: str) -> str:
    task_map = get_task_map(suite)
    if task in task_map:
        return task_map[task]
    return task


def read_csv_rows(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            row: Dict[str, object] = {}
            for key, value in raw_row.items():
                if value is None:
                    row[key] = value
                    continue
                try:
                    row[key] = int(value)
                    continue
                except ValueError:
                    pass
                try:
                    row[key] = float(value)
                    continue
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


def aggregate_per_task(rows: List[Dict[str, object]], suite: str) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        task = normalize_task_name(str(row["task"]), suite)
        grouped[task].append(row)

    aggregated: List[Dict[str, object]] = []
    for task_name in sorted(grouped):
        task_rows = grouped[task_name]
        entry: Dict[str, object] = {
            "task": task_name,
            "n_demos": len(task_rows),
            "success_rate_pct": 100.0 * sum(float(row.get("success", 0.0)) for row in task_rows) / max(len(task_rows), 1),
        }
        for metric in METRIC_COLUMNS:
            values = [float(row.get(metric, 0.0)) for row in task_rows]
            entry[metric] = sum(values) / max(len(values), 1)
        aggregated.append(entry)
    return aggregated


def write_task_eval(path: str, title: str, suite: str, rows: List[Dict[str, object]]) -> None:
    headers = ["task", "success_rate_pct", "HJL", "MJE", "SOAq", "SOAx", "EEA", "noMJE", "UNIFIED", "COMBINED", "n_demos"]
    display_rows = []
    for row in rows:
        display_rows.append({
            "task": row["task"],
            "success_rate_pct": f"{row['success_rate_pct']:.1f}",
            "HJL": f"{row['HJL']:.6f}",
            "MJE": f"{row['MJE']:.6f}",
            "SOAq": f"{row['SOAq']:.6f}",
            "SOAx": f"{row['SOAx']:.6f}",
            "EEA": f"{row['EEA']:.6f}",
            "noMJE": f"{row['noMJE']:.6f}",
            "UNIFIED": f"{row['UNIFIED']:.6f}",
            "COMBINED": f"{row['OVERALL']:.6f}",
            "n_demos": str(row["n_demos"]),
        })

    widths = {header: len(header) for header in headers}
    for row in display_rows:
        for header in headers:
            widths[header] = max(widths[header], len(str(row[header])))

    lines = [
        title,
        f"suite={suite}",
        "",
        " ".join(header.ljust(widths[header]) for header in headers),
        " ".join("-" * widths[header] for header in headers),
    ]
    for row in display_rows:
        lines.append(" ".join(str(row[header]).ljust(widths[header]) for header in headers))

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_task_eval_compare(
    path: str,
    title: str,
    suite: str,
    humanized_rows: List[Dict[str, object]],
    original_rows: List[Dict[str, object]],
) -> None:
    original_by_task = {str(row["task"]): row for row in original_rows}
    headers = [
        "task",
        "human_sr_pct",
        "orig_sr_pct",
        "delta_sr_pct",
        "human_UNIFIED",
        "orig_UNIFIED",
        "delta_UNIFIED",
        "human_noMJE",
        "orig_noMJE",
        "delta_noMJE",
        "human_COMBINED",
        "orig_COMBINED",
        "delta_COMBINED",
        "human_HJL",
        "orig_HJL",
        "human_MJE",
        "orig_MJE",
        "human_SOAq",
        "orig_SOAq",
        "human_SOAx",
        "orig_SOAx",
        "human_EEA",
        "orig_EEA",
        "n_demos",
    ]

    display_rows = []
    for human_row in humanized_rows:
        task = str(human_row["task"])
        original_row = original_by_task.get(task)
        if original_row is None:
            continue
        display_rows.append({
            "task": task,
            "human_sr_pct": f"{human_row['success_rate_pct']:.1f}",
            "orig_sr_pct": f"{original_row['success_rate_pct']:.1f}",
            "delta_sr_pct": f"{human_row['success_rate_pct'] - original_row['success_rate_pct']:+.1f}",
            "human_UNIFIED": f"{human_row['UNIFIED']:.6f}",
            "orig_UNIFIED": f"{original_row['UNIFIED']:.6f}",
            "delta_UNIFIED": f"{human_row['UNIFIED'] - original_row['UNIFIED']:+.6f}",
            "human_noMJE": f"{human_row['noMJE']:.6f}",
            "orig_noMJE": f"{original_row['noMJE']:.6f}",
            "delta_noMJE": f"{human_row['noMJE'] - original_row['noMJE']:+.6f}",
            "human_COMBINED": f"{human_row['OVERALL']:.6f}",
            "orig_COMBINED": f"{original_row['OVERALL']:.6f}",
            "delta_COMBINED": f"{human_row['OVERALL'] - original_row['OVERALL']:+.6f}",
            "human_HJL": f"{human_row['HJL']:.6f}",
            "orig_HJL": f"{original_row['HJL']:.6f}",
            "human_MJE": f"{human_row['MJE']:.6f}",
            "orig_MJE": f"{original_row['MJE']:.6f}",
            "human_SOAq": f"{human_row['SOAq']:.6f}",
            "orig_SOAq": f"{original_row['SOAq']:.6f}",
            "human_SOAx": f"{human_row['SOAx']:.6f}",
            "orig_SOAx": f"{original_row['SOAx']:.6f}",
            "human_EEA": f"{human_row['EEA']:.6f}",
            "orig_EEA": f"{original_row['EEA']:.6f}",
            "n_demos": str(human_row["n_demos"]),
        })

    widths = {header: len(header) for header in headers}
    for row in display_rows:
        for header in headers:
            widths[header] = max(widths[header], len(str(row[header])))

    lines = [
        title,
        f"suite={suite}",
        "",
        " ".join(header.ljust(widths[header]) for header in headers),
        " ".join("-" * widths[header] for header in headers),
    ]
    for row in display_rows:
        lines.append(" ".join(str(row[header]).ljust(widths[header]) for header in headers))

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def process_result_root(root_path: str, original_root: str) -> None:
    root_name = os.path.basename(root_path)
    suite = infer_suite_from_root_name(root_name)
    if suite is None:
        return

    aggregate_csv = os.path.join(root_path, "aggregate", "all_scores.csv")
    if not os.path.isfile(aggregate_csv):
        return

    rows = read_csv_rows(aggregate_csv)
    if not rows:
        return

    humanized_task_rows = aggregate_per_task(rows, suite)
    write_task_eval(
        os.path.join(root_path, "task_eval.txt"),
        title=f"Task Evaluation Summary ({root_name})",
        suite=suite,
        rows=humanized_task_rows,
    )

    original_csv = os.path.join(original_root, suite, "aggregate", "all_scores.csv")
    original_task_eval_path = os.path.join(root_path, "task_eval_original.txt")
    if os.path.isfile(original_csv):
        original_rows = read_csv_rows(original_csv)
        original_task_rows = aggregate_per_task(original_rows, suite)
        write_task_eval(
            original_task_eval_path,
            title=f"Original Task Evaluation Summary ({suite})",
            suite=suite,
            rows=original_task_rows,
        )
        write_task_eval_compare(
            os.path.join(root_path, "task_eval_compare.txt"),
            title=f"Humanized vs Original Task Evaluation Summary ({root_name})",
            suite=suite,
            humanized_rows=humanized_task_rows,
            original_rows=original_task_rows,
        )
    else:
        with open(original_task_eval_path, "w", encoding="utf-8") as handle:
            handle.write(f"Original aggregate file not found for suite={suite}: {original_csv}\n")


def main() -> None:
    args = parse_args()
    for name in sorted(os.listdir(args.humanized_root)):
        root_path = os.path.join(args.humanized_root, name)
        if not os.path.isdir(root_path):
            continue
        process_result_root(root_path, args.original_root)
    print(f"Generated task_eval summaries under: {args.humanized_root}")


if __name__ == "__main__":
    main()