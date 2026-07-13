#!/usr/bin/env python3

import argparse
import math
import re
from pathlib import Path


FRAME_COUNT_RE = re.compile(r"\[Info\] Demo: (\d+) frames")
FRAME_PROGRESS_RE = re.compile(r"t=(\d+)/(\d+).*frame_time=([0-9.]+)ms")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List preprocess-timeout demos with estimated total runtime."
    )
    parser.add_argument(
        "--suite",
        default="result/humanized_npz/libero_90_humanized_v17p25",
        help="Suite root containing the logs directory.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=900.0,
        help="Timeout threshold used by preprocess jobs.",
    )
    parser.add_argument(
        "--sort",
        choices=("name", "longest"),
        default="name",
        help="Sort output alphabetically or by estimated total runtime descending.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite = Path(args.suite)
    logs_dir = suite / "logs"
    rows = []

    for path in sorted(logs_dir.glob("*.log")):
        lines = path.read_text(errors="ignore").splitlines()
        if "PREPROCESS TIMEOUT" not in "\n".join(lines):
            continue

        task, demo_str = path.stem.rsplit("_d", 1)
        demo_idx = int(demo_str)
        frame_total = None
        last_t = None
        last_total = None
        last_ms = None

        for line in lines:
            match = FRAME_COUNT_RE.search(line)
            if match:
                frame_total = int(match.group(1))
            match = FRAME_PROGRESS_RE.search(line)
            if match:
                last_t = int(match.group(1))
                last_total = int(match.group(2))
                last_ms = float(match.group(3))

        if frame_total and last_t is not None and last_total:
            progress = max((last_t + 1) / last_total, 1e-6)
            est_total = args.timeout_seconds / progress
            extra_needed = est_total - args.timeout_seconds
        else:
            est_total = math.nan
            extra_needed = math.nan

        rows.append(
            (task, demo_idx, frame_total, last_t, last_total, last_ms, est_total, extra_needed)
        )

    if args.sort == "longest":
        rows.sort(key=lambda row: row[6] if not math.isnan(row[6]) else float("-inf"), reverse=True)

    for task, demo_idx, frame_total, last_t, last_total, last_ms, est_total, extra_needed in rows:
        print(
            f"{task}_d{demo_idx:02d} "
            f"frames={frame_total} last_t={last_t}/{last_total} last_ms={last_ms} "
            f"est_total_s={est_total:.1f} extra_needed_s={extra_needed:.1f}"
        )

    valid_rows = [row for row in rows if not math.isnan(row[6])]
    if valid_rows:
        avg_est = sum(row[6] for row in valid_rows) / len(valid_rows)
        longest = max(valid_rows, key=lambda row: row[6])

        print("\n============================================================")
        print(f"timeout_demo_count={len(valid_rows)}")
        print(f"average_est_total_s={avg_est:.1f}")
        print(f"average_est_total_min={avg_est / 60.0:.2f}")
        print(
            f"longest_est_total_s={longest[6]:.1f} "
            f"longest_est_total_min={longest[6] / 60.0:.2f} "
            f"demo={longest[0]}_d{longest[1]:02d} "
            f"frames={longest[2]} last_t={longest[3]}/{longest[4]} last_ms={longest[5]}"
        )


if __name__ == "__main__":
    main()