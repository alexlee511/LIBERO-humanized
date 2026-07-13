#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from A_humanized_libero_90 import TASK_MAP_REV, discover_timeout_failed_jobs


def run_text(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return ""
    except subprocess.CalledProcessError:
        return ""


def fmt_duration(seconds: int | float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_bool(text: str) -> bool | None:
    value = text.strip()
    if value in {"True", "true", "1", "yes"}:
        return True
    if value in {"False", "false", "0", "no"}:
        return False
    return None


def get_retry_master() -> tuple[str | None, int]:
    pid = run_text([
        "pgrep",
        "-o",
        "-f",
        "python A_humanized_libero_90.py .*--retry_timeout_failures_only",
    ]).strip()
    if not pid:
        return None, 0
    elapsed = run_text(["ps", "-p", pid, "-o", "etimes="]).strip()
    return pid, int(elapsed) if elapsed else 0


def get_stage_workers() -> tuple[int, int, int]:
    output = run_text(["ps", "-C", "python", "-o", "args="])
    preprocess = replay = evaluate = 0
    for line in output.splitlines():
        if "A_preprocess_human_demo_17.py" in line:
            preprocess += 1
        elif "A_libero_joint_replay.py" in line:
            replay += 1
        elif "A_human_likeness_evaluate.py" in line:
            evaluate += 1
    return preprocess, replay, evaluate


def get_worker_resource_stats() -> tuple[int, float, float, float]:
    output = run_text(["ps", "-C", "python", "-o", "%cpu=,rss=,args="])
    active = 0
    total_cpu = 0.0
    total_rss_kb = 0.0
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        cpu_str, rss_str, args = parts
        if not any(
            token in args
            for token in (
                "A_preprocess_human_demo_17.py",
                "A_libero_joint_replay.py",
                "A_human_likeness_evaluate.py",
            )
        ):
            continue
        active += 1
        total_cpu += float(cpu_str)
        total_rss_kb += float(rss_str)
    total_rss_gb = total_rss_kb / 1024.0 / 1024.0
    avg_rss_gb = total_rss_gb / active if active else 0.0
    return active, total_cpu, total_rss_gb, avg_rss_gb


def parse_success_file(path: Path) -> tuple[bool | None, bool | None]:
    task_success = None
    demo_replay_success = None
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("task_success="):
            task_success = parse_bool(line.split("=", 1)[1])
        elif line.startswith("demo_replay_success="):
            demo_replay_success = parse_bool(line.split("=", 1)[1])
    return task_success, demo_replay_success


def collect_suite_stats(suite: Path):
    stats = defaultdict(lambda: [0, 0, 0, 0])
    global_completed = 0
    global_success = 0
    global_fail = 0
    global_orig_completed = 0
    global_orig_success = 0

    for path in suite.rglob("success_demo_*.txt"):
        rel = path.relative_to(suite)
        if rel.parts[0] == "logs":
            continue
        if any(part.startswith("_tmp_") for part in rel.parts):
            continue

        task_dir = rel.parts[0]
        task = task_dir[:-5] if task_dir.endswith("_demo") else task_dir
        task_success, demo_replay_success = parse_success_file(path)

        if task_success is not None:
            stats[task][0] += 1
            stats[task][1] += int(task_success)
            global_completed += 1
            global_success += int(task_success)
            global_fail += int(not task_success)

        if demo_replay_success is not None:
            stats[task][2] += 1
            stats[task][3] += int(demo_replay_success)
            global_orig_completed += 1
            global_orig_success += int(demo_replay_success)

    global_orig_fail = global_orig_completed - global_orig_success
    return (
        stats,
        global_completed,
        global_success,
        global_fail,
        global_orig_completed,
        global_orig_success,
        global_orig_fail,
    )


def compute_sim_metrics(suite: Path) -> tuple[float | None, float | None]:
    csv_path = suite / "aggregate" / "all_scores.csv"
    if not csv_path.exists():
        return None, None

    unified_values = []
    combined_values = []
    with csv_path.open(newline="", errors="ignore") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                sim_unified = float(row["sim_unified_score"])
            except (KeyError, TypeError, ValueError):
                continue
            success_val = parse_bool(str(row.get("success", "")))
            if success_val is None:
                try:
                    success_val = bool(int(float(str(row.get("success", "0")))))
                except ValueError:
                    success_val = False
            unified_values.append(sim_unified)
            combined_values.append(sim_unified * float(success_val))

    if not unified_values:
        return None, None
    return sum(unified_values) / len(unified_values), sum(combined_values) / len(combined_values)


def load_state(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def save_state(path: Path, now_epoch: int, remaining: int) -> None:
    path.write_text(json.dumps({"now_epoch": now_epoch, "remaining": remaining}))


def print_rows(stats: dict[str, list[int]]) -> None:
    rows = []
    total_h_done = total_h_succ = total_o_done = total_o_succ = 0
    for task, (h_done, h_succ, o_done, o_succ) in stats.items():
        h_rate = 100.0 * h_succ / h_done if h_done else 0.0
        o_rate = 100.0 * o_succ / o_done if o_done else 0.0
        total_h_done += h_done
        total_h_succ += h_succ
        total_o_done += o_done
        total_o_succ += o_succ
        rows.append((
            TASK_MAP_REV.get(task, "????"),
            task,
            h_done,
            h_succ,
            h_rate,
            o_done,
            o_succ,
            o_rate,
            h_rate - o_rate,
        ))

    rows.sort(key=lambda row: (-max(row[2], row[5]), row[0], row[1]))
    task_width = 58
    header = (
        f"{'short':<6} {'task':<{task_width}} "
        f"{'hum_done':>8} {'hum_succ':>8} {'hum_rate':>9} "
        f"{'orig_done':>9} {'orig_succ':>9} {'orig_rate':>10} "
        f"{'delta':>8}"
    )
    print(header)
    print("-" * len(header))
    for short, task, h_done, h_succ, h_rate, o_done, o_succ, o_rate, delta in rows:
        if len(task) > task_width:
            task = task[: task_width - 3] + "..."
        print(
            f"{short:<6} {task:<{task_width}} "
            f"{h_done:8d} {h_succ:8d} {h_rate:8.2f}% "
            f"{o_done:9d} {o_succ:9d} {o_rate:9.2f}% "
            f"{delta:7.2f}%"
        )

    total_h_rate = 100.0 * total_h_succ / total_h_done if total_h_done else 0.0
    total_o_rate = 100.0 * total_o_succ / total_o_done if total_o_done else 0.0
    print("-" * len(header))
    print(
        f"{'TOTAL':<6} {'ALL TASKS':<{task_width}} "
        f"{total_h_done:8d} {total_h_succ:8d} {total_h_rate:8.2f}% "
        f"{total_o_done:9d} {total_o_succ:9d} {total_o_rate:9.2f}% "
        f"{(total_h_rate - total_o_rate):7.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--total-demos", type=int, default=4500)
    parser.add_argument("--state-file", default="/tmp/libero90_retry_monitor_state.json")
    parser.add_argument("--log", default="result/libero_90_v17p25_run.log")
    parser.add_argument("--timeout-signatures", type=int, default=20)
    args = parser.parse_args()

    suite = Path(args.suite)
    state_file = Path(args.state_file)
    now_epoch = int(datetime.now().timestamp())

    print("=" * 120)
    print(datetime.now().strftime("%F %T %Z"))

    pid, retry_elapsed_sec = get_retry_master()
    print(f"retry_master_pid={pid or 'none'}")

    preprocess, replay, evaluate = get_stage_workers()
    print(f"stage_workers: preprocess={preprocess} replay={replay} evaluate={evaluate}")

    uptime_text = run_text(["uptime"]).strip()
    if uptime_text:
        print(uptime_text)
    free_text = run_text(["free", "-h"]).rstrip()
    if free_text:
        print(free_text)

    active, total_cpu, total_rss_gb, avg_rss_gb = get_worker_resource_stats()
    print(
        f"active_workers={active} total_cpu_pct={total_cpu:.1f} "
        f"total_rss_gb={total_rss_gb:.1f} avg_rss_gb={avg_rss_gb:.2f}"
    )

    timeout_remaining = len(discover_timeout_failed_jobs(str(suite)))
    prev = load_state(state_file)
    save_state(state_file, now_epoch, timeout_remaining)

    retry_cleared = "n/a"
    retry_rate = "n/a"
    retry_eta = "unavailable"
    retry_finish = "unavailable"
    if prev is not None:
        dt = now_epoch - int(prev.get("now_epoch", now_epoch))
        cleared = int(prev.get("remaining", timeout_remaining)) - timeout_remaining
        retry_cleared = str(max(cleared, 0))
        if dt > 0 and cleared > 0:
            jobs_per_hour = cleared * 3600.0 / dt
            eta_seconds = timeout_remaining / jobs_per_hour * 3600.0
            retry_rate = f"{jobs_per_hour:.2f}"
            retry_eta = fmt_duration(eta_seconds)
            retry_finish = datetime.fromtimestamp(now_epoch + int(eta_seconds)).strftime("%Y-%m-%d %H:%M:%S")

    print(
        f"retry_elapsed={fmt_duration(retry_elapsed_sec)} retry_remaining={timeout_remaining} "
        f"retry_cleared_last_window={retry_cleared} retry_jobs_per_hour={retry_rate} "
        f"retry_eta={retry_eta} retry_predicted_finish={retry_finish}"
    )

    (
        stats,
        global_completed,
        global_success,
        global_fail,
        global_orig_completed,
        global_orig_success,
        global_orig_fail,
    ) = collect_suite_stats(suite)
    success_rate = (100.0 * global_success / global_completed) if global_completed else 0.0
    orig_success_rate = (100.0 * global_orig_success / global_orig_completed) if global_orig_completed else 0.0
    print(
        f"global_completed={global_completed}/{args.total_demos} global_success={global_success} "
        f"global_fail={global_fail} global_success_rate={success_rate:.2f}%"
    )
    print(
        f"global_original_completed={global_orig_completed}/{args.total_demos} "
        f"global_original_success={global_orig_success} global_original_fail={global_orig_fail} "
        f"global_original_success_rate={orig_success_rate:.2f}%"
    )

    sim_unified_avg, sim_combined_avg = compute_sim_metrics(suite)
    print(
        "current_sim_unified_avg="
        + (f"{sim_unified_avg:.4f}" if sim_unified_avg is not None else "unavailable")
    )
    print(
        "current_sim_combined_sxu_avg="
        + (f"{sim_combined_avg:.4f}" if sim_combined_avg is not None else "unavailable")
    )
    print("original_unified_avg=unavailable")
    print("original_combined_sxu_avg=unavailable")

    print_rows(stats)

    # print(f"-- timeout/crash signatures (first {args.timeout_signatures}) --")
    # log_pattern = "PREPROCESS TIMEOUT|REPLAY TIMEOUT|EVAL TIMEOUT|FAIL \\(retries=0, UNI=0\\.0000\\)|TIMEOUT|Traceback|ERROR"
    # sig_output = run_text([
    #     "rg",
    #     "-n",
    #     log_pattern,
    #     args.log,
    #     str(suite / "logs"),
    # ])
    # if not sig_output:
    #     sig_output = run_text([
    #         "grep",
    #         "-RInE",
    #         log_pattern,
    #         args.log,
    #         str(suite / "logs"),
    #     ])
    # for line in sig_output.splitlines()[: args.timeout_signatures]:
        # print(line)


if __name__ == "__main__":
    main()