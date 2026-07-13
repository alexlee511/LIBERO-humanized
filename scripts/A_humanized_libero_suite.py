#!/usr/bin/env python3
"""
A_humanized_libero_suite.py
═══════════════════════════════════════════════════════════════
Run A_run_batch_demo.py for every task in a LIBERO suite, then
aggregate results across all tasks.

Usage:
    # Full suite processing
    python A_humanized_libero_suite.py --suite libero_10

    # Only aggregate (all tasks already processed)
    python A_humanized_libero_suite.py --suite libero_10 --steps aggregate

    # With explicit projector
    python A_humanized_libero_suite.py --suite libero_10 --projector 16

Folder structure:
    result/humanized_npz/{suite}_humanized/   ← suite root (default)
    ├── {task_name}_demo/              ← per-task root
    │   ├── humanized_demo/
    │   ├── eval/
    │   └── video/
    │       ├── video_humanized/       ← humanized replay mp4s
    │       └── video_original/        ← original demo replay mp4s
    ├── video_compare/                 ← side-by-side comparison mp4s
    └── aggregate/                     ← suite-level aggregate
        ├── all_scores.csv
        ├── summary.txt
        ├── success_record.txt
        ├── avg_score_bar.png
        ├── avg_score_bar_compare.png
        ├── score_distribution.png
        ├── overall_compare_bar.png
        ├── per_task_unified.png
        ├── per_task_success.png
        ├── per_task_overall.png
        ├── per_task_metric_scatter_panel.png
        └── per_task_metric_scatter/   (6 individual)
"""

import argparse
import csv
import glob
import os
import shlex
import subprocess
import sys
import time

import numpy as np

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR_DEFAULT = os.path.join(os.path.dirname(SCRIPTS_DIR), "libero", "datasets")

# Human-readable method name for a (preprocessor_version, projector) pair,
# used to build output directory names (e.g. "..._th-ik" instead of
# "..._v19p27"). Returns None for combinations with no named method
# (falls back to the old "v{pv}p{proj}" naming at the call site).
_BASE_PROJECTOR_METHODS = {23: "pure-ik", 21: "liu-ik", 22: "hrr-ik"}
_TH_IK_PROJECTOR_METHODS = {27: "th-ik", 28: "th-ik-jacobian"}


def method_label(pv, proj):
    pv = str(pv)
    if pv == "base":
        return _BASE_PROJECTOR_METHODS.get(proj)
    if pv in ("19", "20"):
        return _TH_IK_PROJECTOR_METHODS.get(proj)
    return None

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]
WEIGHTS = {"HJL": 0.16, "MJE": 0.48, "SOAq": 0.12, "SOAx": 0.12, "EEA": 0.12}

VALID_SUITES = ["libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial"]
PHASE_DETECT_CHOICES = ("gripper", "object", "articulation")
CONTROL_SMOOTH_CHOICES = ("cap", "smooth")


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def infer_task_name(hdf5_path: str) -> str:
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[: -len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[: -len(".hdf5")]
    return base


def get_task_root(suite_root: str, task_name: str, projector_explicit: bool = False, projector: int = 20) -> str:
    """Return the per-task root dir inside the suite root.
    Always uses {task_name}_demo — no version suffix.
    """
    return os.path.join(suite_root, f"{task_name}_demo")


def discover_tasks(suite: str, datasets_dir: str) -> list:
    """Return sorted list of HDF5 paths for a suite."""
    suite_dir = os.path.join(datasets_dir, suite)
    if not os.path.isdir(suite_dir):
        print(f"[ERROR] Suite directory not found: {suite_dir}")
        sys.exit(1)
    hdf5s = sorted(glob.glob(os.path.join(suite_dir, "*_demo.hdf5")))
    if not hdf5s:
        print(f"[ERROR] No *_demo.hdf5 files in {suite_dir}")
        sys.exit(1)
    return hdf5s


def short_task_name(task_name: str, max_len: int = 40) -> str:
    """Abbreviate long task names for plot labels."""
    if len(task_name) <= max_len:
        return task_name
    return task_name[:max_len - 3] + "..."


def format_success_label(value) -> str:
    if value is True or value == 1:
        return "SUCCESS"
    if value is False or value == 0:
        return "FAIL"
    return "UNKNOWN"


def format_failed_demo_list(demo_indices) -> str:
    if not demo_indices:
        return "None"
    return ", ".join(f"demo_{idx:02d}" for idx in demo_indices)


def _normalize_multi_choice_args(values, valid_choices, arg_name):
    if values is None:
        return None

    if values == []:
        return []

    normalized = []
    seen = set()
    for raw in values:
        for part in str(raw).split(","):
            item = part.strip().lower()
            if not item:
                continue
            if item not in valid_choices:
                raise ValueError(
                    f"{arg_name}: invalid choice '{item}'. Valid choices: {', '.join(valid_choices)}"
                )
            if item not in seen:
                normalized.append(item)
                seen.add(item)

    if not normalized:
        raise ValueError(f"{arg_name}: at least one choice is required")
    return normalized


def _compose_preprocess_args_string(preprocess_args, phase_detect, control_smooth):
    parts = shlex.split(preprocess_args) if preprocess_args else []
    if phase_detect:
        parts += ["--phase_detect"] + phase_detect
    if control_smooth == []:
        parts += ["--no_control_smooth"]
    elif control_smooth:
        parts += ["--control_smooth"] + control_smooth
    return shlex.join(parts) if parts else ""


def _build_output_name_suffix(phase_detect, control_smooth):
    parts = []
    if phase_detect:
        parts.append(f"pd-{'-'.join(phase_detect)}")
    if control_smooth == []:
        parts.append("cs-none")
    elif control_smooth:
        parts.append(f"cs-{'-'.join(control_smooth)}")
    return f"_{'_'.join(parts)}" if parts else ""


# ═══════════════════════════════════════════════════════════════
#  Per-task parsers (same as A_run_batch_demo.py)
# ═══════════════════════════════════════════════════════════════

def parse_average_metrics(filepath):
    metrics = {}
    if not os.path.exists(filepath):
        return None
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            parts = line.split("=")
            if len(parts) >= 2:
                name = parts[0].strip()
                val_str = parts[1].strip().split()[0]
                try:
                    metrics[name] = float(val_str)
                except ValueError:
                    pass
    return metrics


def parse_average_unified(filepath):
    unified = noMJE = None
    if not os.path.exists(filepath):
        return None, None
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith("unified_score"):
                unified = float(line.split("=")[1].strip())
            elif line.startswith("unified_noMJE"):
                noMJE = float(line.split("=")[1].strip())
    return unified, noMJE


def parse_success(filepath):
    result = {
        'success': None, 'success_step': None, 'total_steps': None,
        'demo_replay_success': None, 'demo_replay_success_step': None,
        'demo_replay_total_steps': None,
        'hum_replay_attempts': None, 'hum_replay_final_success': None,
        'orig_replay_attempts': None, 'orig_replay_final_success': None,
    }
    if not os.path.exists(filepath):
        return result
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith("task_success="):
                result['success'] = line.split("=", 1)[1].strip() == "True"
            elif line.startswith("task_success_step="):
                val = line.split("=", 1)[1].strip()
                result['success_step'] = int(val) if val not in ("None", "-1") else None
            elif line.startswith("total_steps="):
                result['total_steps'] = int(line.split("=", 1)[1].strip())
            elif line.startswith("demo_replay_success="):
                result['demo_replay_success'] = line.split("=", 1)[1].strip() == "True"
            elif line.startswith("demo_replay_success_step="):
                val = line.split("=", 1)[1].strip()
                result['demo_replay_success_step'] = int(val) if val not in ("None", "-1") else None
            elif line.startswith("demo_replay_total_steps="):
                result['demo_replay_total_steps'] = int(line.split("=", 1)[1].strip())
            elif line.startswith("hum_replay_attempts="):
                try:
                    result['hum_replay_attempts'] = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("hum_replay_final_success="):
                result['hum_replay_final_success'] = line.split("=", 1)[1].strip() == "True"
            elif line.startswith("orig_replay_attempts="):
                try:
                    result['orig_replay_attempts'] = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("orig_replay_final_success="):
                result['orig_replay_final_success'] = line.split("=", 1)[1].strip() == "True"
    return result


# ═══════════════════════════════════════════════════════════════
#  STEP: PIPELINE — run suite-specific script or A_run_batch_demo.py per task
# ═══════════════════════════════════════════════════════════════

def _suite_script_name(suite):
    """Return the suite-specific script name, e.g. A_humanized_libero_10.py."""
    suffix = suite.replace("libero_", "")  # "10", "90", "goal", etc.
    return f"A_humanized_libero_{suffix}.py"


def step_pipeline(args, hdf5_list):
    """Run the suite-specific script (if it exists) or fall back to
    running A_run_batch_demo.py for each task sequentially."""

    suite_script = _suite_script_name(args.suite)
    suite_script_path = os.path.join(SCRIPTS_DIR, suite_script)

    # ── Dispatch to suite-specific script if it exists ──
    if os.path.isfile(suite_script_path):
        print(f"\n[Suite] Dispatching to {suite_script}")
        # Suite-specific scripts (e.g. A_humanized_libero_10.py) expect
        # datasets_dir to point at the suite subdirectory directly.
        suite_datasets_dir = os.path.join(args.datasets_dir, args.suite)
        if not os.path.isdir(suite_datasets_dir):
            suite_datasets_dir = args.datasets_dir   # fallback
        cmd = [
            PYTHON, suite_script_path,
            "--suite_root", args.suite_root,
            "--datasets_dir", suite_datasets_dir,
            "--num_demos", str(args.num_demos),
            "--replay_mode", args.replay_mode,
            "--max_replay_retries", str(args.max_replay_retries),
            "--max_reprocess_cycles", str(args.max_reprocess_cycles),
            "--preprocessor_version", str(args.preprocessor_version),
        ]
        if args.projector is not None:
            cmd += ["--projector", str(args.projector)]
        if args.no_save_views or not args.save_views:
            cmd.append("--no_save_views")
        elif args.save_views:
            cmd += ["--save_views"] + args.save_views
        if args.collect_obs:
            cmd.append("--collect_obs")
        else:
            cmd.append("--no_collect_obs")
        if args.humanized_frontview_obs:
            cmd.append("--humanized_frontview_obs")
        if args.no_original_sim_npz:
            cmd.append("--no_original_sim_npz")
        else:
            cmd.append("--write_original_sim_npz")
        if args.no_humanized_sim_npz:
            cmd.append("--no_humanized_sim_npz")
        if args.forward_preprocess_args:
            cmd.append(f"--preprocess_args={args.forward_preprocess_args}")
        # Forward alternate humanization method flags
        if args.method != "preprocessor":
            cmd += ["--method", args.method]
        # Forward task filtering to sub-script.
        # "--task all" means run everything → don't pass --task (sub-script default).
        if args.task and not (len(args.task) == 1 and args.task[0].lower() == "all"):
            cmd += ["--task"] + args.task
        elif not args.task:
            # Forward only the filtered (non-skipped) task list
            task_names = [infer_task_name(h) for h in hdf5_list]
            if task_names:
                cmd += ["--task"] + task_names
        if args.demo is not None:
            cmd += ["--demo"] + [str(d) for d in args.demo]
        if args.start is not None:
            cmd += ["--start", str(args.start)]
        if args.end is not None:
            cmd += ["--end", str(args.end)]
        if args.parallel is not None:
            cmd += ["--parallel", str(args.parallel)]
        if args.parallel_lr2 is not None:
            cmd += ["--parallel_lr2", str(args.parallel_lr2)]

        # Pass orig_root for loading original demo data
        orig_root = os.path.join(SCRIPTS_DIR, "result", "orig", args.suite)
        if not os.path.isdir(orig_root):
            orig_root = os.path.join(SCRIPTS_DIR, "result", "original_npz", args.suite)
        if os.path.isdir(orig_root):
            cmd += ["--orig_root", orig_root]

        # If user only wants video_compare, skip the heavy pipeline + report
        only_video = (set(args.pipeline_steps) == {"video_compare"})
        if only_video:
            cmd += ["--only_video_compare", "--all_compare_videos"]

        print(f"  $ {' '.join(cmd)}\n")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                bufsize=1, env=env)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
        if proc.returncode != 0:
            print(f"[FAIL] {suite_script} exited with code {proc.returncode}")
        else:
            print(f"[OK] {suite_script} completed.")
        return

    # ── Fallback: run A_run_batch_demo.py per task sequentially ──
    print(f"[Suite] No suite-specific script ({suite_script}), "
          f"falling back to A_run_batch_demo.py per task.")

    def _fmt_duration(s):
        if s < 60:
            return f"{s:.0f}s"
        elif s < 3600:
            return f"{s/60:.1f}min"
        else:
            return f"{s/3600:.1f}h"

    n_tasks = len(hdf5_list)
    log_path = os.path.join(args.suite_root, "suite_log.txt")
    log_file = open(log_path, "a")
    log_file.write(f"\n{'='*60}\n")
    log_file.write(f"  Suite pipeline: {args.suite} ({n_tasks} tasks)\n")
    log_file.write(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_file.write(f"{'='*60}\n")
    log_file.flush()

    results = []
    total_time = 0.0

    for task_i, hdf5 in enumerate(hdf5_list, start=1):
        task_name = infer_task_name(hdf5)
        task_root = get_task_root(args.suite_root, task_name,
                                  args.projector is not None, args.projector or 18)

        print(f"\n{'='*60}")
        print(f"  Task {task_i}/{n_tasks}: {task_name}")
        print(f"  HDF5: {hdf5}")
        print(f"  Root: {task_root}")
        print(f"{'='*60}\n")

        # ── Build base command (without --start/--end) ──
        base_cmd = [
            PYTHON, os.path.join(SCRIPTS_DIR, "helpers", "A_run_batch_demo.py"),
            "--hdf5", hdf5,
            "--suite", args.suite,
            "--root_dir", task_root,
            "--num_demos", str(args.num_demos),
            "--replay_mode", args.replay_mode,
            "--steps",
        ] + args.batch_steps

        base_cmd += ["--pipeline_steps"] + args.pipeline_steps

        if args.projector is not None:
            base_cmd += ["--projector", str(args.projector)]
        if args.no_save_views or not args.save_views:
            base_cmd.append("--no_save_views")
        elif args.save_views:
            base_cmd += ["--save_views"] + args.save_views
        if args.collect_obs:
            base_cmd.append("--collect_obs")
        else:
            base_cmd.append("--no_collect_obs")
        if args.humanized_frontview_obs:
            base_cmd.append("--humanized_frontview_obs")
        if args.no_original_sim_npz:
            base_cmd.append("--no_original_sim_npz")
        else:
            base_cmd.append("--write_original_sim_npz")
        if args.no_humanized_sim_npz:
            base_cmd.append("--no_humanized_sim_npz")
        base_cmd += ["--max_replay_retries", str(args.max_replay_retries),
                     "--max_reprocess_cycles", str(args.max_reprocess_cycles),
                     "--preprocessor_version", str(args.preprocessor_version)]
        if args.forward_preprocess_args:
            base_cmd.append(f"--preprocess_args={args.forward_preprocess_args}")

        # ── Build list of (cmd, label) to run for this task ──
        cmds_to_run = []
        if args.demo is not None:
            demo_indices = sorted(set(args.demo))
            # Contiguous → single call
            if demo_indices == list(range(demo_indices[0], demo_indices[-1] + 1)):
                cmd = base_cmd + ["--start", str(demo_indices[0]),
                                  "--end", str(demo_indices[-1] + 1)]
                cmds_to_run.append(cmd)
            else:
                # Sparse → one call per demo index
                for di in demo_indices:
                    cmd = base_cmd + ["--start", str(di), "--end", str(di + 1)]
                    cmds_to_run.append(cmd)
        else:
            cmd = list(base_cmd)
            if args.start is not None:
                cmd += ["--start", str(args.start)]
            if args.end is not None:
                cmd += ["--end", str(args.end)]
            cmds_to_run.append(cmd)

        # ── Execute command(s) for this task ──
        task_ok = True
        task_elapsed = 0.0
        for ci, run_cmd in enumerate(cmds_to_run):
            if len(cmds_to_run) > 1:
                header = f"  $ ({ci+1}/{len(cmds_to_run)}) {' '.join(run_cmd)}\n"
            else:
                header = f"  $ {' '.join(run_cmd)}\n"
            print(header, end="")
            log_file.write(header)
            log_file.flush()

            t0 = time.time()
            try:
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(
                    run_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,          # line-buffered
                    env=env,
                )
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                proc.wait(timeout=72000)
                elapsed_cmd = time.time() - t0
                if proc.returncode != 0:
                    task_ok = False
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                elapsed_cmd = time.time() - t0
                task_ok = False
            task_elapsed += elapsed_cmd

            if not task_ok:
                break  # stop remaining sub-calls for this task

        total_time += task_elapsed
        status = "OK" if task_ok else "FAIL"
        results.append((task_name, task_ok, task_elapsed))

        # ── ETA estimate ──
        avg_per_task = total_time / task_i
        remaining = n_tasks - task_i
        eta_sec = avg_per_task * remaining

        msg = (f"\n[{status}] Task {task_i}/{n_tasks}: {task_name} "
               f"({_fmt_duration(task_elapsed)}) — "
               f"elapsed {_fmt_duration(total_time)}, "
               f"ETA {_fmt_duration(eta_sec)} ({remaining} tasks left)\n")
        print(msg)
        log_file.write(msg)
        log_file.flush()

    n_ok = sum(1 for _, ok, _ in results if ok)
    summary = (f"\n{'='*60}\n"
               f"  Suite pipeline complete: {n_ok}/{n_tasks} tasks OK\n"
               f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)\n"
               f"  Avg per task: {total_time/max(n_tasks,1):.0f}s "
               f"({total_time/max(n_tasks,1)/60:.1f} min)\n"
               f"{'='*60}\n")
    print(summary)
    log_file.write(summary)
    log_file.close()


# ═══════════════════════════════════════════════════════════════
#  STEP: AGGREGATE — suite-level
# ═══════════════════════════════════════════════════════════════

def step_aggregate(args, hdf5_list):
    """Collect per-task results and aggregate across the entire suite."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    suite_root = args.suite_root
    agg_dir = os.path.join(suite_root, "aggregate")
    os.makedirs(agg_dir, exist_ok=True)
    scatter_dir = os.path.join(agg_dir, "per_task_metric_scatter")
    os.makedirs(scatter_dir, exist_ok=True)

    COLORS = {
        "HJL": "#4e79a7", "MJE": "#f28e2b", "SOAq": "#e15759",
        "SOAx": "#76b7b2", "EEA": "#59a14f", "UNIFIED": "#edc948",
    }

    # ── Collect data across all tasks ──
    all_human_rows = []    # every demo across all tasks
    all_demo_rows = []
    all_sim_rows = []      # sim replay scores (humanized_sim)
    task_summaries = []    # per-task summary

    for hdf5 in hdf5_list:
        task_name = infer_task_name(hdf5)
        task_root = get_task_root(suite_root, task_name,
                                  args.projector is not None, args.projector or 18)

        human_rows = []
        demo_rows = []
        sim_rows = []
        per_demo_statuses = []

        for demo_idx in range(args.num_demos):
            tag = f"demo_{demo_idx:02d}"
            eval_dir = os.path.join(task_root, "eval", tag)
            humanized_dir = os.path.join(task_root, "humanized_demo", tag)

            eval_human = os.path.join(eval_dir, "eval_human", "eval_human")
            metrics_h = parse_average_metrics(os.path.join(eval_human, "average_metrics.txt"))
            unified_h, noMJE_h = parse_average_unified(os.path.join(eval_human, "average_unified.txt"))

            eval_demo = os.path.join(eval_dir, "eval_human", "eval_demo")
            metrics_d = parse_average_metrics(os.path.join(eval_demo, "average_metrics.txt"))
            unified_d, noMJE_d = parse_average_unified(os.path.join(eval_demo, "average_unified.txt"))

            success_file = os.path.join(humanized_dir, f"success_demo_{demo_idx}.txt")
            sinfo = parse_success(success_file)
            success = sinfo['success']
            demo_success = sinfo['demo_replay_success']

            if (success is not None or demo_success is not None or
                    metrics_h is not None or (metrics_d and unified_d is not None)):
                per_demo_statuses.append({
                    "demo_idx": demo_idx,
                    "humanized_success": success,
                    "demo_success": demo_success,
                })

            if metrics_h is None or unified_h is None:
                continue

            row_h = {"task": task_name, "demo_idx": demo_idx}
            for key in METRIC_KEYS:
                row_h[key] = metrics_h.get(f"m_{key}", np.nan)
            row_h["UNIFIED"] = unified_h
            row_h["noMJE"] = noMJE_h if noMJE_h else np.nan
            row_h["success"] = 1 if success else (0 if success is not None else np.nan)
            row_h["OVERALL"] = (1.0 if success else 0.0) * unified_h if success is not None else np.nan
            # Attempt tracking
            row_h["hum_replay_attempts"] = sinfo.get("hum_replay_attempts")
            row_h["orig_replay_attempts"] = sinfo.get("orig_replay_attempts")
            row_h["orig_replay_final_success"] = sinfo.get("orig_replay_final_success")
            human_rows.append(row_h)

            if metrics_d and unified_d is not None:
                row_d = {"task": task_name, "demo_idx": demo_idx}
                for key in METRIC_KEYS:
                    row_d[key] = metrics_d.get(f"m_{key}", np.nan)
                row_d["UNIFIED"] = unified_d
                row_d["noMJE"] = noMJE_d if noMJE_d else np.nan
                if demo_success is not None:
                    row_d["success"] = 1 if demo_success else 0
                    row_d["OVERALL"] = (1.0 if demo_success else 0.0) * unified_d
                else:
                    row_d["success"] = 1
                    row_d["OVERALL"] = 1.0 * unified_d
                demo_rows.append(row_d)

            # Sim scores (humanized_sim — replay through controller)
            eval_sim = os.path.join(eval_dir, "eval_sim", "eval_sim")
            metrics_s = parse_average_metrics(os.path.join(eval_sim, "average_metrics.txt"))
            unified_s, noMJE_s = parse_average_unified(os.path.join(eval_sim, "average_unified.txt"))
            if metrics_s and unified_s is not None:
                row_s = {"task": task_name, "demo_idx": demo_idx}
                for key in METRIC_KEYS:
                    row_s[key] = metrics_s.get(f"m_{key}", np.nan)
                row_s["UNIFIED"] = unified_s
                row_s["noMJE"] = noMJE_s if noMJE_s else np.nan
                # Sim replay uses same success as humanized
                if success is not None:
                    row_s["success"] = 1 if success else 0
                    row_s["OVERALL"] = (1.0 if success else 0.0) * unified_s
                else:
                    row_s["success"] = np.nan
                    row_s["OVERALL"] = np.nan
                sim_rows.append(row_s)

        n_h = len(human_rows)
        if n_h == 0:
            print(f"[SKIP] {task_name}: no evaluation results")
            continue

        n_success = sum(1 for r in human_rows if r["success"] == 1)
        n_d = len(demo_rows)
        n_d_success = sum(1 for r in demo_rows if r.get("success", 1) == 1)
        n_s = len(sim_rows)

        task_summary = {
            "task": task_name,
            "n_demos": n_h,
            "n_success": n_success,
            "success_rate": n_success / n_h * 100,
            "n_demo_total": n_d,
            "n_demo_success": n_d_success,
            "demo_success_rate": (n_d_success / n_d * 100) if n_d else 0.0,
            "n_sim": n_s,
            "per_demo_statuses": per_demo_statuses,
            "humanized_failed_demos": [
                item["demo_idx"] for item in per_demo_statuses
                if item["humanized_success"] is False
            ],
            "demo_failed_demos": [
                item["demo_idx"] for item in per_demo_statuses
                if item["demo_success"] is False
            ],
        }
        # Attempt tracking per task
        hum_attempts = [r["hum_replay_attempts"] for r in human_rows if r.get("hum_replay_attempts") is not None]
        orig_attempts = [r["orig_replay_attempts"] for r in human_rows if r.get("orig_replay_attempts") is not None]
        task_summary["hum_first_try_success"] = sum(1 for r in human_rows
                                                     if r["success"] == 1 and r.get("hum_replay_attempts") == 1)
        task_summary["hum_total_attempts"] = sum(hum_attempts) if hum_attempts else 0
        task_summary["hum_avg_attempts"] = (sum(hum_attempts) / len(hum_attempts)) if hum_attempts else 0.0
        task_summary["orig_first_try_success"] = sum(1 for r in human_rows
                                                      if r.get("orig_replay_final_success") is True
                                                      and r.get("orig_replay_attempts") == 1)
        task_summary["orig_total_attempts"] = sum(orig_attempts) if orig_attempts else 0
        task_summary["orig_avg_attempts"] = (sum(orig_attempts) / len(orig_attempts)) if orig_attempts else 0.0
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = [r[key] for r in human_rows if not np.isnan(r[key])]
            task_summary[f"mean_{key}"] = np.mean(vals) if vals else np.nan
            task_summary[f"std_{key}"] = np.std(vals) if vals else np.nan
        # Demo means
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = [r.get(key, np.nan) for r in demo_rows]
            vals = [v for v in vals if not np.isnan(v)]
            task_summary[f"demo_mean_{key}"] = np.mean(vals) if vals else np.nan
        # Sim means
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = [r.get(key, np.nan) for r in sim_rows]
            vals = [v for v in vals if not np.isnan(v)]
            task_summary[f"sim_mean_{key}"] = np.mean(vals) if vals else np.nan

        task_summaries.append(task_summary)
        all_human_rows.extend(human_rows)
        all_demo_rows.extend(demo_rows)
        all_sim_rows.extend(sim_rows)
        print(f"[OK] {task_name}: {n_h} demos, {n_success}/{n_h} success ({n_success/n_h*100:.1f}%)")

    N_tasks = len(task_summaries)
    N_total = len(all_human_rows)
    N_success = sum(1 for r in all_human_rows if r["success"] == 1)
    if N_tasks == 0:
        print("[WARN] No task results found to aggregate.")
        return

    success_rate = N_success / N_total * 100
    N_demo_total = len(all_demo_rows)
    N_demo_success = sum(1 for r in all_demo_rows if r.get("success", 1) == 1)
    demo_sr = (N_demo_success / N_demo_total * 100) if N_demo_total else 0.0

    print(f"\n[Suite Aggregate] {N_tasks} tasks, {N_total} demos total")
    print(f"  Humanized success: {N_success}/{N_total} ({success_rate:.1f}%)")
    if all_demo_rows:
        print(f"  Demo replay success: {N_demo_success}/{N_demo_total} ({demo_sr:.1f}%)")
    if all_sim_rows:
        print(f"  Sim rows: {len(all_sim_rows)}")

    # ═══════════════════════════════════════════════════════════
    #  1. all_scores.csv (every demo across all tasks)
    # ═══════════════════════════════════════════════════════════
    csv_path = os.path.join(agg_dir, "all_scores.csv")
    fieldnames = (["task", "demo_idx"] + METRIC_KEYS +
                  ["UNIFIED", "noMJE", "success", "OVERALL"])
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_human_rows:
            writer.writerow({
                k: (f"{row[k]:.6f}" if isinstance(row[k], float) and not np.isnan(row[k])
                    else str(row[k]) if row[k] is not None else "")
                for k in fieldnames
            })
    print(f"[OK] {csv_path}")

    # ═══════════════════════════════════════════════════════════
    #  2. success_record.txt
    # ═══════════════════════════════════════════════════════════
    sr_path = os.path.join(agg_dir, "success_record.txt")
    with open(sr_path, "w") as f:
        f.write(f"# Suite Success Record: {args.suite}\n")
        f.write(f"# Tasks: {N_tasks}, Total Demos: {N_total}\n")
        f.write(f"# Humanized: {N_success}/{N_total} ({success_rate:.1f}%)\n")
        if all_demo_rows:
            f.write(f"# Demo Replay: {N_demo_success}/{N_demo_total} ({demo_sr:.1f}%)\n")
        f.write(f"\n")
        f.write("=== FAILED DEMO SUMMARY BY TASK ===\n")
        for ts in task_summaries:
            h_s = f"{ts['n_success']}/{ts['n_demos']} ({ts['success_rate']:.1f}%)"
            if ts["n_demo_total"]:
                d_s = f"{ts['n_demo_success']}/{ts['n_demo_total']} ({ts['demo_success_rate']:.1f}%)"
            else:
                d_s = "-"
            f.write(f"Task: {ts['task']}\n")
            f.write(f"  Humanized success rate: {h_s}\n")
            f.write(f"  Demo replay success rate: {d_s}\n")
            f.write(f"  Humanized failed demos: {format_failed_demo_list(ts['humanized_failed_demos'])}\n")
            if ts["n_demo_total"]:
                f.write(f"  Demo replay failed demos: {format_failed_demo_list(ts['demo_failed_demos'])}\n")
            else:
                f.write("  Demo replay failed demos: None\n")
        f.write("\n=== SUCCESS RATE SUMMARY ===\n")
        f.write(f"{'Task':<90} {'H_Succ':>8} {'H_Rate':>8} {'D_Succ':>8} {'D_Rate':>8}\n")
        f.write("-" * 126 + "\n")
        for ts in task_summaries:
            h_s = f"{ts['n_success']}/{ts['n_demos']}"
            h_r = f"{ts['success_rate']:.1f}%"
            if ts["n_demo_total"]:
                d_s = f"{ts['n_demo_success']}/{ts['n_demo_total']}"
                d_r = f"{ts['demo_success_rate']:.1f}%"
            else:
                d_s = "-"
                d_r = "-"
            f.write(f"{ts['task']:<90} {h_s:>8} {h_r:>8} {d_s:>8} {d_r:>8}\n")
        f.write("-" * 126 + "\n")
        f.write(f"{'TOTAL':<90} {N_success}/{N_total:>4} {success_rate:>7.1f}%")
        if all_demo_rows:
            f.write(f" {N_demo_success}/{N_demo_total:>4} {demo_sr:>7.1f}%")
        f.write("\n")

        f.write("\n=== PER-TASK DEMO SUCCESS DETAILS ===\n")
        for ts in task_summaries:
            f.write(f"\nTask: {ts['task']}\n")
            for item in ts["per_demo_statuses"]:
                demo_tag = f"demo_{item['demo_idx']:02d}"
                humanized_label = format_success_label(item["humanized_success"])
                demo_label = format_success_label(item["demo_success"])
                f.write(f"  {demo_tag}: humanized={humanized_label}, demo_replay={demo_label}\n")
    print(f"[OK] {sr_path}")

    # ═══════════════════════════════════════════════════════════
    #  2b. success_rate_with_attempts.txt
    # ═══════════════════════════════════════════════════════════
    att_path = os.path.join(agg_dir, "success_rate_with_attempts.txt")
    with open(att_path, "w") as f:
        f.write(f"# Suite Success Rate with Attempt Details: {args.suite}\n")
        f.write(f"# Tasks: {N_tasks}, Total Demos: {N_total}\n")
        f.write(f"# Humanized final success: {N_success}/{N_total} ({success_rate:.1f}%)\n")
        # First-try success across the suite
        all_hum_1st = sum(ts.get("hum_first_try_success", 0) for ts in task_summaries)
        all_hum_att = sum(ts.get("hum_total_attempts", 0) for ts in task_summaries)
        all_orig_1st = sum(ts.get("orig_first_try_success", 0) for ts in task_summaries)
        all_orig_att = sum(ts.get("orig_total_attempts", 0) for ts in task_summaries)
        f.write(f"# Humanized 1st-try success: {all_hum_1st}/{N_total} "
                f"({all_hum_1st/N_total*100:.1f}%)\n")
        f.write(f"# Humanized total replay attempts: {all_hum_att} "
                f"(avg {all_hum_att/max(N_total,1):.1f}/demo)\n")
        if all_demo_rows:
            f.write(f"# Demo replay final success: {N_demo_success}/{N_demo_total} ({demo_sr:.1f}%)\n")
            f.write(f"# Demo replay 1st-try success: {all_orig_1st}/{N_demo_total} "
                    f"({all_orig_1st/max(N_demo_total,1)*100:.1f}%)\n")
            f.write(f"# Demo replay total attempts: {all_orig_att} "
                    f"(avg {all_orig_att/max(N_demo_total,1):.1f}/demo)\n")
        f.write(f"\n")

        hdr = (f"{'Task':<45} "
               f"{'H_Final':>8} {'H_1stTry':>9} {'H_Rate':>7} {'H_AvgAtt':>9} "
               f"{'D_Final':>8} {'D_1stTry':>9} {'D_AvgAtt':>9}\n")
        f.write(hdr)
        f.write("-" * len(hdr.rstrip()) + "\n")
        for ts in task_summaries:
            tn = short_task_name(ts["task"], 43)
            h_final = f"{ts['n_success']}/{ts['n_demos']}"
            h_1st = f"{ts.get('hum_first_try_success', 0)}/{ts['n_demos']}"
            h_rate = f"{ts['success_rate']:.1f}%"
            h_avg = f"{ts.get('hum_avg_attempts', 0):.1f}"
            if ts["n_demo_total"]:
                d_final = f"{ts['n_demo_success']}/{ts['n_demo_total']}"
                d_1st = f"{ts.get('orig_first_try_success', 0)}/{ts['n_demo_total']}"
                d_avg = f"{ts.get('orig_avg_attempts', 0):.1f}"
            else:
                d_final = d_1st = d_avg = "-"
            f.write(f"{tn:<45} {h_final:>8} {h_1st:>9} {h_rate:>7} {h_avg:>9} "
                    f"{d_final:>8} {d_1st:>9} {d_avg:>9}\n")
        f.write("-" * len(hdr.rstrip()) + "\n")
        tot_h_final = f"{N_success}/{N_total}"
        tot_h_1st = f"{all_hum_1st}/{N_total}"
        tot_h_rate = f"{success_rate:.1f}%"
        tot_h_avg = f"{all_hum_att/max(N_total,1):.1f}"
        if all_demo_rows:
            tot_d_final = f"{N_demo_success}/{N_demo_total}"
            tot_d_1st = f"{all_orig_1st}/{N_demo_total}"
            tot_d_avg = f"{all_orig_att/max(N_demo_total,1):.1f}"
        else:
            tot_d_final = tot_d_1st = tot_d_avg = "-"
        f.write(f"{'TOTAL':<45} {tot_h_final:>8} {tot_h_1st:>9} {tot_h_rate:>7} {tot_h_avg:>9} "
                f"{tot_d_final:>8} {tot_d_1st:>9} {tot_d_avg:>9}\n")
    print(f"[OK] {att_path}")

    # ═══════════════════════════════════════════════════════════
    #  3. summary.txt
    # ═══════════════════════════════════════════════════════════
    summary_path = os.path.join(agg_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"# Suite Aggregate Results: {args.suite}\n")
        f.write(f"# Tasks: {N_tasks}, Total Demos: {N_total}\n")
        f.write(f"# Humanized Success: {N_success}/{N_total} ({success_rate:.1f}%)\n")
        if all_demo_rows:
            f.write(f"# Demo Replay Success: {N_demo_success}/{N_demo_total} ({demo_sr:.1f}%)\n")
        f.write(f"\n")

        f.write("=== HUMANIZED (all demos) ===\n")
        f.write(f"{'Metric':<10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}\n")
        f.write("-" * 52 + "\n")
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = np.array([r[key] for r in all_human_rows if not np.isnan(r[key])])
            if len(vals):
                f.write(f"{key:<10} {np.mean(vals):>10.4f} {np.std(vals):>10.4f} "
                        f"{np.min(vals):>10.4f} {np.max(vals):>10.4f}\n")
        f.write("-" * 52 + "\n")

        if all_demo_rows:
            f.write("\n=== ORIGINAL DEMO (baseline, all demos) ===\n")
            f.write(f"{'Metric':<10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}\n")
            f.write("-" * 52 + "\n")
            for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
                vals = np.array([r.get(key, np.nan) for r in all_demo_rows])
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    f.write(f"{key:<10} {np.mean(vals):>10.4f} {np.std(vals):>10.4f} "
                            f"{np.min(vals):>10.4f} {np.max(vals):>10.4f}\n")
            f.write("-" * 52 + "\n")

        if all_sim_rows:
            f.write("\n=== HUMANIZED SIM (after replay, all demos) ===\n")
            f.write(f"{'Metric':<10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}\n")
            f.write("-" * 52 + "\n")
            for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
                vals = np.array([r.get(key, np.nan) for r in all_sim_rows])
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    f.write(f"{key:<10} {np.mean(vals):>10.4f} {np.std(vals):>10.4f} "
                            f"{np.min(vals):>10.4f} {np.max(vals):>10.4f}\n")
            f.write("-" * 52 + "\n")

        # Per-task breakdown
        f.write(f"\n\n{'='*60}\n")
        f.write("PER-TASK BREAKDOWN\n")
        f.write(f"{'='*60}\n\n")
        for ts in task_summaries:
            f.write(f"--- {ts['task']} ---\n")
            f.write(f"  Demos: {ts['n_demos']}, Success: {ts['n_success']}/{ts['n_demos']} "
                    f"({ts['success_rate']:.1f}%)\n")
            for key in METRIC_KEYS + ["UNIFIED", "OVERALL"]:
                m = ts.get(f"mean_{key}", np.nan)
                s = ts.get(f"std_{key}", np.nan)
                if not np.isnan(m):
                    f.write(f"  {key:<10} {m:.4f} ± {s:.4f}\n")
            f.write("\n")
    print(f"[OK] {summary_path}")

    # ═══════════════════════════════════════════════════════════
    #  4. avg_score_bar.png (humanized, all demos across suite)
    # ═══════════════════════════════════════════════════════════
    bar_labels = METRIC_KEYS + ["UNIFIED", "noMJE"]
    means_h = [np.mean([r[k] for r in all_human_rows]) for k in bar_labels]
    stds_h = [np.std([r[k] for r in all_human_rows]) for k in bar_labels]
    bar_colors = [COLORS.get(k, "#999999") for k in bar_labels]
    bar_colors[-1] = "#b07aa1"

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(bar_labels, means_h, yerr=stds_h, capsize=4,
                  color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, m, s in zip(bars, means_h, stds_h):
        y_top = bar.get_height() + s + 0.03
        ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                f"{m:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Suite Average Scores — {args.suite} ({N_tasks} tasks, {N_total} demos)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "avg_score_bar.png"), dpi=150)
    plt.close(fig)
    print("[OK] avg_score_bar.png")

    # ═══════════════════════════════════════════════════════════
    #  4b. avg_score_bar_sim.png (sim replay only)
    # ═══════════════════════════════════════════════════════════
    if all_sim_rows:
        means_s = [np.mean([r.get(k, np.nan) for r in all_sim_rows]) for k in bar_labels]
        stds_s = [np.std([r.get(k, np.nan) for r in all_sim_rows]) for k in bar_labels]

        fig, ax = plt.subplots(figsize=(10, 5))
        sim_colors = [COLORS.get(k, "#999999") for k in bar_labels]
        sim_colors[-1] = "#b07aa1"
        bars = ax.bar(bar_labels, means_s, yerr=stds_s, capsize=4,
                      color=sim_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
        for bar, m, s in zip(bars, means_s, stds_s):
            y_top = bar.get_height() + s + 0.03
            ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                    f"{m:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(f"Suite Average Scores — Sim Replay ({len(all_sim_rows)} demos)", fontsize=13)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(agg_dir, "avg_score_bar_sim.png"), dpi=150)
        plt.close(fig)
        print("[OK] avg_score_bar_sim.png")

    # ═══════════════════════════════════════════════════════════
    #  5. avg_score_bar_compare.png (demo vs humanized vs sim)
    # ═══════════════════════════════════════════════════════════
    if all_demo_rows:
        means_d = [np.mean([r.get(k, np.nan) for r in all_demo_rows]) for k in bar_labels]
        stds_d = [np.std([r.get(k, np.nan) for r in all_demo_rows]) for k in bar_labels]
        has_sim = bool(all_sim_rows)
        if has_sim:
            means_s = [np.mean([r.get(k, np.nan) for r in all_sim_rows]) for k in bar_labels]
            stds_s = [np.std([r.get(k, np.nan) for r in all_sim_rows]) for k in bar_labels]

        fig, ax = plt.subplots(figsize=(14, 6))
        x = np.arange(len(bar_labels))
        n_bars = 3 if has_sim else 2
        width = 0.8 / n_bars

        bars_d = ax.bar(x - width * (n_bars - 1) / 2, means_d, width, yerr=stds_d, capsize=3,
                        label="Original Demo", color="#aec7e8", edgecolor="black",
                        linewidth=0.5, alpha=0.8)
        bars_h = ax.bar(x - width * (n_bars - 1) / 2 + width, means_h, width, yerr=stds_h, capsize=3,
                        label="Humanized", color="#4e79a7", edgecolor="black",
                        linewidth=0.5)
        if has_sim:
            bars_s = ax.bar(x - width * (n_bars - 1) / 2 + 2 * width, means_s, width, yerr=stds_s, capsize=3,
                            label="Humanized Sim", color="#1b4f72", edgecolor="black",
                            linewidth=0.5)

        for bar, m, s in zip(bars_d, means_d, stds_d):
            y_top = bar.get_height() + s + 0.03
            ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                    f"{m:.4f}", ha="center", va="bottom", fontsize=6, color="grey")
        for bar, m, s in zip(bars_h, means_h, stds_h):
            y_top = bar.get_height() + s + 0.03
            ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                    f"{m:.4f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
        if has_sim:
            for bar, m, s in zip(bars_s, means_s, stds_s):
                y_top = bar.get_height() + s + 0.03
                ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                        f"{m:.4f}", ha="center", va="bottom", fontsize=6, color="#1b4f72")

        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, fontsize=10)
        ax.set_ylabel("Score", fontsize=12)
        title = f"Original vs Humanized"
        if has_sim:
            title += " vs Sim"
        ax.set_title(f"{title} — {args.suite} ({N_total} demos)", fontsize=13)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(agg_dir, "avg_score_bar_compare.png"), dpi=150)
        plt.close(fig)
        print("[OK] avg_score_bar_compare.png")

    # ═══════════════════════════════════════════════════════════
    #  6. score_distribution.png (box plot, all demos)
    # ═══════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(12, 6))
    box_keys = METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]
    box_data = [[r[k] for r in all_human_rows if not np.isnan(r[k])] for k in box_keys]
    bp = ax.boxplot(box_data, tick_labels=box_keys, patch_artist=True, widths=0.5,
                    showmeans=False, showfliers=False)
    box_colors = [COLORS.get(k, "#999999") for k in box_keys]
    box_colors[-3] = "#edc948"
    box_colors[-2] = "#b07aa1"
    box_colors[-1] = "#ff9da7"
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    for i, vals in enumerate(box_data):
        if not vals:
            continue
        arr = np.array(vals)
        med = np.median(arr)
        mn, mx = np.min(arr), np.max(arr)
        ax.text(i + 1.28, med, f"med={med:.3f}", ha="left", va="center", fontsize=6.5, color="black")
        ax.text(i + 1, mn - 0.025, f"{mn:.3f}", ha="center", va="top", fontsize=6, color="grey")
        ax.text(i + 1, mx + 0.015, f"{mx:.3f}", ha="center", va="bottom", fontsize=6, color="grey")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Score Distribution — {args.suite} "
                 f"({N_total} demos, success={N_success}/{N_total}={success_rate:.1f}%)", fontsize=13)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "score_distribution.png"), dpi=150)
    plt.close(fig)
    print("[OK] score_distribution.png")

    # ═══════════════════════════════════════════════════════════
    #  7. overall_compare_bar.png
    #     Overall = Success × UNIFIED  vs  Demo Overall
    #     + Sim replay bars when available
    # ═══════════════════════════════════════════════════════════
    if all_demo_rows:
        mean_overall_h = np.nanmean([r["OVERALL"] for r in all_human_rows])
        mean_overall_d = np.nanmean([r["OVERALL"] for r in all_demo_rows])
        # Average UNIFIED of success-only humanized demos
        success_unified_vals = [r["UNIFIED"] for r in all_human_rows if r["success"] == 1]
        mean_su = np.mean(success_unified_vals) if success_unified_vals else 0.0

        # Sim replay scores
        has_sim = bool(all_sim_rows)
        if has_sim:
            mean_overall_s = np.nanmean([r["OVERALL"] for r in all_sim_rows if not np.isnan(r["OVERALL"])])
            sim_success_unified_vals = [r["UNIFIED"] for r in all_sim_rows if r["success"] == 1]
            mean_sim_su = np.mean(sim_success_unified_vals) if sim_success_unified_vals else 0.0

        n_bars = 5 if has_sim else 3
        fig, ax = plt.subplots(figsize=(12 if has_sim else 8, 5))
        x = np.arange(n_bars)
        vals = [mean_overall_d, mean_overall_h, mean_su]
        colors_b = ["#aec7e8", "#4e79a7", "#59a14f"]
        labels_b = ["Original Demo\n(Success×UNIFIED)",
                    "Humanized\n(Success×UNIFIED)",
                    "Humanized Success\n(avg UNIFIED)"]
        if has_sim:
            vals += [mean_overall_s, mean_sim_su]
            colors_b += ["#1b4f72", "#2d7d2d"]
            labels_b += ["Humanized Sim\n(Success×UNIFIED)",
                         "Humanized Sim Success\n(avg UNIFIED)"]

        bars = ax.bar(x, vals, color=colors_b, edgecolor="black", linewidth=0.8, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels_b, fontsize=9)
        ax.set_ylabel("Overall Score", fontsize=12)
        ax.set_title(f"Overall — {args.suite} (D_SR={demo_sr:.1f}%, H_SR={success_rate:.1f}%)", fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(agg_dir, "overall_compare_bar.png"), dpi=150)
        plt.close(fig)
        print("[OK] overall_compare_bar.png")

    # ═══════════════════════════════════════════════════════════
    #  8. per_task_unified.png (UNIFIED per task, original + humanized + sim)
    # ═══════════════════════════════════════════════════════════
    task_names = [ts["task"] for ts in task_summaries]
    task_labels = [short_task_name(tn, 30) for tn in task_names]

    unified_means = [ts["mean_UNIFIED"] for ts in task_summaries]
    overall_means = [ts["mean_OVERALL"] for ts in task_summaries]
    sr_vals = [ts["success_rate"] for ts in task_summaries]
    bar_c = ["#59a14f" if sr >= 50 else "#edc948" if sr >= 20 else "#e15759" for sr in sr_vals]
    has_sim_tasks = any(ts.get("n_sim", 0) > 0 for ts in task_summaries)

    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    x = np.arange(N_tasks)
    n_bars = 3 if (all_demo_rows and has_sim_tasks) else (2 if all_demo_rows else 1)
    width = 0.8 / n_bars
    # Left: Original demo UNIFIED
    if all_demo_rows:
        demo_unified_means = [ts["demo_mean_UNIFIED"] for ts in task_summaries]
        bars_d = ax.bar(x - width * (n_bars - 1) / 2, demo_unified_means, width, color="#aec7e8",
                        edgecolor="black", linewidth=0.3, alpha=0.85, label="Original Demo")
        for bar, v in zip(bars_d, demo_unified_means):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=5, color="grey")
    # Middle (or right if no sim): Humanized UNIFIED
    bar_offset_h = -width * (n_bars - 1) / 2 + width if all_demo_rows else 0
    bars_h = ax.bar(x + bar_offset_h, unified_means, width,
                    color="#4e79a7", edgecolor="black", linewidth=0.3, alpha=0.85,
                    label="Humanized")
    for bar, v in zip(bars_h, unified_means):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=5, fontweight="bold")
    # Right: Sim UNIFIED
    if has_sim_tasks:
        sim_unified_means = [ts.get("sim_mean_UNIFIED", np.nan) for ts in task_summaries]
        bars_s = ax.bar(x - width * (n_bars - 1) / 2 + 2 * width, sim_unified_means, width,
                        color="#1b4f72", edgecolor="black", linewidth=0.3, alpha=0.85,
                        label="Humanized Sim")
        for bar, v in zip(bars_s, sim_unified_means):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=5, color="#1b4f72")
    mean_u_all = np.nanmean(unified_means)
    ax.axhline(mean_u_all, color="blue", linestyle="--", linewidth=1.2,
               label=f"humanized unified mean={mean_u_all:.4f}")
    if all_demo_rows:
        demo_u = np.nanmean(demo_unified_means)
        ax.axhline(demo_u, color="grey", linestyle="--", linewidth=1,
                   label=f"demo unified mean={demo_u:.4f}")
    if has_sim_tasks:
        sim_u = np.nanmean(sim_unified_means)
        ax.axhline(sim_u, color="#1b4f72", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"sim unified mean={sim_u:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("UNIFIED Score", fontsize=11)
    ax.set_title(f"Per-Task UNIFIED Score — {args.suite} ({N_tasks} tasks)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_unified.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_unified.png")

    # ═══════════════════════════════════════════════════════════
    #  9. per_task_success.png (success rate per task, original + humanized)
    # ═══════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    sr_bars = [ts["success_rate"] for ts in task_summaries]
    x = np.arange(N_tasks)
    width = 0.35
    # Left: Original demo success rate
    if all_demo_rows:
        demo_sr_bars = [ts["demo_success_rate"] for ts in task_summaries]
        bars_d = ax.bar(x - width / 2, demo_sr_bars, width, color="#aec7e8",
                        edgecolor="black", linewidth=0.3, alpha=0.85, label="Original Demo")
        for bar, ts in zip(bars_d, task_summaries):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{ts['n_demo_success']}/{ts['n_demo_total']}", ha="center", va="bottom", fontsize=6, color="grey")
    # Right: Humanized success rate
    bars_h = ax.bar(x + width / 2 if all_demo_rows else x, sr_bars, width,
                    color="#4e79a7", edgecolor="black", linewidth=0.3, alpha=0.85,
                    label="Humanized")
    for bar, ts in zip(bars_h, task_summaries):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{ts['n_success']}/{ts['n_demos']}", ha="center", va="bottom", fontsize=6, fontweight="bold")
    mean_sr = np.mean(sr_bars)
    ax.axhline(mean_sr, color="blue", linestyle="--", linewidth=1,
               label=f"H mean SR={mean_sr:.1f}%")
    if all_demo_rows:
        mean_demo_sr = np.mean(demo_sr_bars)
        ax.axhline(mean_demo_sr, color="grey", linestyle="--", linewidth=1,
                   label=f"D mean SR={mean_demo_sr:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"Task Success Rate — {args.suite} "
                 f"(D: {N_demo_success}/{N_demo_total}={demo_sr:.1f}%, "
                 f"H: {N_success}/{N_total}={success_rate:.1f}%)", fontsize=13)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_success.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_success.png")

    # ═══════════════════════════════════════════════════════════
    #  10. per_task_overall.png (OVERALL = Success×UNIFIED, original + humanized + sim)
    # ═══════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    x = np.arange(N_tasks)
    n_bars_ov = 3 if (all_demo_rows and has_sim_tasks) else (2 if all_demo_rows else 1)
    width_ov = 0.8 / n_bars_ov
    # Left: Original demo OVERALL
    if all_demo_rows:
        demo_overall_means = [ts["demo_mean_OVERALL"] for ts in task_summaries]
        bars_d = ax.bar(x - width_ov * (n_bars_ov - 1) / 2, demo_overall_means, width_ov, color="#aec7e8",
                        edgecolor="black", linewidth=0.3, alpha=0.85, label="Original Demo")
        for bar, v in zip(bars_d, demo_overall_means):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=5, color="grey")
    # Middle: Humanized OVERALL
    bar_offset_ov_h = -width_ov * (n_bars_ov - 1) / 2 + width_ov if all_demo_rows else 0
    bars_h = ax.bar(x + bar_offset_ov_h, overall_means, width_ov,
                    color="#4e79a7", edgecolor="black", linewidth=0.3, alpha=0.85,
                    label="Humanized")
    for bar, v in zip(bars_h, overall_means):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=5, fontweight="bold")
    # Right: Sim OVERALL
    if has_sim_tasks:
        sim_overall_means = [ts.get("sim_mean_OVERALL", np.nan) for ts in task_summaries]
        bars_s = ax.bar(x - width_ov * (n_bars_ov - 1) / 2 + 2 * width_ov, sim_overall_means, width_ov,
                        color="#1b4f72", edgecolor="black", linewidth=0.3, alpha=0.85,
                        label="Humanized Sim")
        for bar, v in zip(bars_s, sim_overall_means):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=5, color="#1b4f72")
    # Yellow dashed: avg UNIFIED of success-only humanized demos (across suite)
    success_unified_vals = [r["UNIFIED"] for r in all_human_rows if r["success"] == 1]
    if success_unified_vals:
        mean_su_all = np.mean(success_unified_vals) if success_unified_vals else 0.0
        ax.axhline(mean_su_all, color="#edc948", linestyle="--", linewidth=1.2,
                   label=f"H-success unified mean={mean_su_all:.4f}")
    # Green dashed: avg UNIFIED of success-only original demos (across suite)
    if all_demo_rows:
        demo_success_unified_vals = [r["UNIFIED"] for r in all_demo_rows if r.get("success", 1) == 1]
        if demo_success_unified_vals:
            mean_dsu = np.mean(demo_success_unified_vals)
            ax.axhline(mean_dsu, color="#a9c854ea", linestyle="--", linewidth=1.2,
                       label=f"D-success unified mean={mean_dsu:.4f}")
    # Blue dashed: avg OVERALL of all humanized demos (across suite)
    mean_ov_h = np.nanmean(overall_means)
    ax.axhline(mean_ov_h, color="blue", linestyle="--", linewidth=1,
               label=f"humanized overall mean={mean_ov_h:.4f}")
    if all_demo_rows:
        demo_ov = np.nanmean(demo_overall_means)
        ax.axhline(demo_ov, color="grey", linestyle="--", linewidth=1,
                   label=f"demo overall mean={demo_ov:.4f}")
    if has_sim_tasks:
        sim_ov = np.nanmean(sim_overall_means)
        ax.axhline(sim_ov, color="#1b4f72", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"sim overall mean={sim_ov:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("Overall (Success × UNIFIED)", fontsize=11)
    ax.set_title(f"Per-Task Overall Score — {args.suite} "
                 f"({N_tasks} tasks, D_SR={demo_sr:.1f}%, H_SR={success_rate:.1f}%)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_overall.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_overall.png")

    # ═══════════════════════════════════════════════════════════
    #  11. per_task_metric_scatter/ — 6 individual + panel
    # ═══════════════════════════════════════════════════════════
    scatter_keys = METRIC_KEYS + ["UNIFIED"]
    task_x = np.arange(N_tasks)

    for key in scatter_keys:
        fig, ax = plt.subplots(figsize=(max(12, N_tasks * 1.0), 4))
        vals_h = [ts[f"mean_{key}"] for ts in task_summaries]
        ax.scatter(task_x, vals_h, s=30, alpha=0.7, color=COLORS.get(key, "#999"),
                   edgecolors="black", linewidths=0.3, label="humanized", zorder=3)
        mean_v = np.nanmean(vals_h)
        ax.axhline(mean_v, color="blue", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"mean={mean_v:.4f}")
        if all_demo_rows:
            vals_d = [ts[f"demo_mean_{key}"] for ts in task_summaries]
            ax.scatter(task_x, vals_d, s=18, alpha=0.3, color="grey",
                       marker="x", label="demo", zorder=2)
            ax.axhline(np.nanmean(vals_d), color="grey", linestyle="--", linewidth=1, alpha=0.5,
                       label=f"demo mean={np.nanmean(vals_d):.4f}")
        if has_sim_tasks:
            vals_s = [ts.get(f"sim_mean_{key}", np.nan) for ts in task_summaries]
            ax.scatter(task_x, vals_s, s=18, alpha=0.5, color="#1b4f72",
                       marker="D", label="sim", zorder=2)
            ax.axhline(np.nanmean(vals_s), color="#1b4f72", linestyle="--", linewidth=1, alpha=0.5,
                       label=f"sim mean={np.nanmean(vals_s):.4f}")
        ax.set_xticks(task_x)
        ax.set_xticklabels(task_labels, rotation=45, fontsize=6, ha="right")
        ax.set_ylabel(key, fontsize=11)
        ax.set_title(f"{key}: μ={mean_v:.4f}±{np.nanstd(vals_h):.4f} ({N_tasks} tasks)", fontsize=12)
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(scatter_dir, f"{key}.png"), dpi=150)
        plt.close(fig)

    # Panel: 6 subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()
    for idx, key in enumerate(scatter_keys):
        ax = axes[idx]
        vals_h = [ts[f"mean_{key}"] for ts in task_summaries]
        ax.scatter(task_x, vals_h, s=20, alpha=0.7, color=COLORS.get(key, "#999"),
                   edgecolors="black", linewidths=0.3, label="humanized", zorder=3)
        mean_v = np.nanmean(vals_h)
        ax.axhline(mean_v, color="blue", linestyle="--", linewidth=1, alpha=0.7)
        if all_demo_rows:
            vals_d = [ts[f"demo_mean_{key}"] for ts in task_summaries]
            ax.scatter(task_x, vals_d, s=12, alpha=0.3, color="grey",
                       marker="x", label="demo", zorder=2)
            ax.axhline(np.nanmean(vals_d), color="grey", linestyle="--", linewidth=1, alpha=0.5)
        if has_sim_tasks:
            vals_s = [ts.get(f"sim_mean_{key}", np.nan) for ts in task_summaries]
            ax.scatter(task_x, vals_s, s=12, alpha=0.5, color="#1b4f72",
                       marker="D", label="sim", zorder=2)
            ax.axhline(np.nanmean(vals_s), color="#1b4f72", linestyle="--", linewidth=1, alpha=0.5)
        ax.set_xticks(task_x)
        ax.set_xticklabels(task_labels, rotation=45, fontsize=5, ha="right")
        ax.set_ylabel(key, fontsize=9)
        ax.set_title(f"{key}: μ={mean_v:.3f}±{np.nanstd(vals_h):.3f}", fontsize=10)
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=6, loc="lower right")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Per-Task Metric Scatter — {args.suite} ({N_tasks} tasks)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_metric_scatter_panel.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] per_task_metric_scatter_panel.png + {len(scatter_keys)} individual")

    # ═══════════════════════════════════════════════════════════
    #  Done
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  SUITE AGGREGATE COMPLETE — {agg_dir}/")
    print(f"  Suite: {args.suite}")
    print(f"  Tasks: {N_tasks}, Demos: {N_total}")
    print(f"  Success: {N_success}/{N_total} ({success_rate:.1f}%)")
    unified_all = [r["UNIFIED"] for r in all_human_rows]
    overall_all = [r["OVERALL"] for r in all_human_rows]
    print(f"  Mean UNIFIED: {np.nanmean(unified_all):.4f}")
    print(f"  Mean OVERALL: {np.nanmean(overall_all):.4f}")
    if all_sim_rows:
        sim_unified_all = [r["UNIFIED"] for r in all_sim_rows]
        sim_overall_all = [r["OVERALL"] for r in all_sim_rows]
        print(f"  Sim Mean UNIFIED: {np.nanmean(sim_unified_all):.4f}")
        print(f"  Sim Mean OVERALL: {np.nanmean(sim_overall_all):.4f}")
    print(f"{'='*60}\n")

    # ═══════════════════════════════════════════════════════════
    #  NPZ collection — copy humanized .npz files to output dir
    # ═══════════════════════════════════════════════════════════
    import shutil
    npz_dir = getattr(args, "npz_output_dir", None)
    if npz_dir:
        npz_dir = os.path.abspath(npz_dir)
        os.makedirs(npz_dir, exist_ok=True)
        n_copied = 0
        n_missing = 0
        for hdf5 in hdf5_list:
            task_name = infer_task_name(hdf5)
            task_root = get_task_root(suite_root, task_name,
                                      args.projector is not None, args.projector or 18)
            task_out = os.path.join(npz_dir, task_name)
            os.makedirs(task_out, exist_ok=True)
            for demo_idx in range(args.num_demos):
                tag = f"demo_{demo_idx:02d}"
                src = os.path.join(task_root, "humanized_demo", tag, "humanized.npz")
                dst = os.path.join(task_out, f"{tag}.npz")
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                    n_copied += 1
                else:
                    n_missing += 1
        print(f"[NPZ] Copied {n_copied} files to {npz_dir}")
        if n_missing:
            print(f"[NPZ] {n_missing} humanized.npz files not found (skipped)")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Run A_run_batch_demo.py for every task in a LIBERO suite, then aggregate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--suite", type=str, required=True,
                    choices=VALID_SUITES,
                    help="LIBERO suite to process (required).")
    ap.add_argument("--projector", type=int, default=None,
                    help="Projector version. If set, appends _v{N} to task root dirs.")
    ap.add_argument("--num_demos", type=int, default=50,
                    help="Number of demos per task. Default: 50.")
    ap.add_argument(
        "--steps", nargs="+",
        default=["pipeline", "aggregate"],
        choices=["pipeline", "aggregate"],
        help="'pipeline' = run A_run_batch_demo.py per task, "
             "'aggregate' = suite-level aggregation. Default: both.",
    )
    ap.add_argument(
        "--batch_steps", nargs="+",
        default=["pipeline", "aggregate"],
        choices=["pipeline", "aggregate", "reprocess"],
        help="Steps passed to A_run_batch_demo.py per task. Default: pipeline aggregate.",
    )
    ap.add_argument(
        "--pipeline_steps", nargs="+",
        default=["preprocess", "replay", "sim_view", "eval", "video_compare"],
        choices=["preprocess", "replay", "sim_view", "snapshot", "eval", "video_compare"],
        help="Steps passed to A_run_pipeline.py per demo. Default: preprocess replay sim_view eval video_compare.",
    )
    ap.add_argument(
        "--replay_mode",
        default="both",
        choices=["humanized", "original", "both"],
        help="Which replay(s) to run. Default: both.",
    )
    ap.add_argument(
        "--save_views", nargs="*",
        default=[],
        choices=["agentview", "eye_in_hand", "front_view"],
        help="Camera views to save. Default: none.",
    )
    ap.add_argument("--no_save_views", action="store_true",
                    help="Disable saving view frames.")
    ap.add_argument("--collect_obs", action="store_true", default=False,
                    help="Collect full observations during replay. Default: False.")
    ap.add_argument("--no_collect_obs", dest="collect_obs", action="store_false",
                    help="Disable observation collection during replay.")
    ap.add_argument("--humanized_frontview_obs", action="store_true", default=False,
                    help="Include frontview_rgb in humanized_sim.npz. Default: False.")
    ap.set_defaults(no_original_sim_npz=True)
    ap.add_argument("--no_original_sim_npz", dest="no_original_sim_npz", action="store_true",
                    help="Skip writing original_sim.npz during original replay. Default: True.")
    ap.add_argument("--write_original_sim_npz", dest="no_original_sim_npz", action="store_false",
                    help="Write original_sim.npz during original replay.")
    ap.add_argument("--no_humanized_sim_npz", action="store_true",
                    help="Run humanized replay normally but skip writing humanized_sim.npz.")
    ap.add_argument(
        "--task", nargs="+", default=None,
        help="Task name(s) to process. Use 'all' to force-run every task "
             "(no skipping). If omitted, runs all tasks but skips those "
             "whose folder already exists in the suite root.",
    )
    ap.add_argument(
        "--demo", nargs="+", type=int, default=None,
        help="Specific demo index(es) to process within each task "
             "(e.g. --demo 0 5 10). If omitted, processes demos "
             "from --start to --end.",
    )
    ap.add_argument("--start", type=int, default=None,
                    help="Start demo index (inclusive). Passed to A_run_batch_demo.py.")
    ap.add_argument("--end", type=int, default=None,
                    help="End demo index (exclusive). Passed to A_run_batch_demo.py.")
    ap.add_argument("--datasets_dir", type=str, default=DATASETS_DIR_DEFAULT,
                    help=f"Path to LIBERO datasets directory. Default: {DATASETS_DIR_DEFAULT}")
    ap.add_argument("--suite_root", type=str, default=None,
                    help="Override suite root directory. Default: {suite}_humanized/")
    ap.add_argument("--max_replay_retries", type=int, default=10,
                    help="Max replay retries per cycle (default: 10). Passed to sub-scripts.")
    ap.add_argument("--max_reprocess_cycles", type=int, default=3,
                    help="Max reprocess cycles for humanized replay (default: 3). Passed to A_run_batch_demo.py.")
    ap.add_argument("--preprocess_args", type=str, default="",
                    help="Extra CLI args forwarded all the way to the preprocessor, "
                         "e.g. '--no_skip_ema --no_smooth_jerk'.")
    ap.add_argument("--phase_detect", nargs="+", default=None,
                    help="Preprocessor phase detectors to enable: gripper, object, articulation. "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--control_smooth", nargs="+", default=None,
                    help="Preprocessor control stages to enable: cap (Phase 2), smooth (Phase 3). "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--no_control_smooth", dest="control_smooth",
                    action="store_const", const=[],
                    help="Disable both preprocessor control stages and label outputs with cs-none.")
    ap.add_argument("--preprocessor_version", type=str, default="19",
                    help="Preprocessor version. Default: 19. Also supports 'base'.")
    ap.add_argument("--method", default="preprocessor",
                    choices=["preprocessor"],
                    help="Humanization method (only 'preprocessor' is supported).")
    ap.add_argument("--parallel", type=int, default=10,
                    help="Number of global parallel workers for suite-specific scripts "
                        "(e.g. A_humanized_libero_10.py). Default: 10.")
    ap.add_argument("--parallel_lr2", type=int, default=None,
                    help="Number of parallel workers for LR2a/LR2b tasks "
                         "(default: same as main parallelism). Lower values "
                         "reduce CPU contention for these long SLSQP-heavy demos.")
    ap.add_argument("--npz_output_dir", type=str, default=None,
                    help="If set, copy all humanized .npz files into this directory "
                         "during the aggregate step, organised as "
                         "{npz_output_dir}/{task_name}/demo_{idx}.npz. "
                         "E.g. --npz_output_dir /path/to/humanized_npz/libero_10_humanized")
    args = ap.parse_args()
    try:
        args.phase_detect = _normalize_multi_choice_args(
            args.phase_detect, PHASE_DETECT_CHOICES, "--phase_detect"
        )
        args.control_smooth = _normalize_multi_choice_args(
            args.control_smooth, CONTROL_SMOOTH_CHOICES, "--control_smooth"
        )
    except ValueError as exc:
        ap.error(str(exc))
    args.forward_preprocess_args = _compose_preprocess_args_string(
        args.preprocess_args,
        args.phase_detect,
        args.control_smooth,
    )

    # Discover tasks
    all_hdf5_list = discover_tasks(args.suite, args.datasets_dir)

    # Suite root — auto-compute from preprocessor/projector version if not given
    if args.suite_root:
        args.suite_root = os.path.abspath(args.suite_root)
    else:
        output_name_suffix = _build_output_name_suffix(
            args.phase_detect,
            args.control_smooth,
        )
        pv = args.preprocessor_version
        proj = args.projector if args.projector is not None else 20
        if str(pv) == "14" and proj == 20:
            suite_name = f"{args.suite}_humanized"
        else:
            method = method_label(pv, proj)
            suite_name = f"{args.suite}_humanized_{method}" if method else f"{args.suite}_humanized_v{pv}p{proj}"
        suite_name = f"{suite_name}{output_name_suffix}"
        args.suite_root = os.path.join(SCRIPTS_DIR, "result", "humanized_npz", suite_name)
    os.makedirs(args.suite_root, exist_ok=True)

    # ── Resolve --task filtering ──
    force_all = False
    if args.task is not None:
        if len(args.task) == 1 and args.task[0].lower() == "all":
            # --task all  →  run every task, never skip
            force_all = True
            hdf5_list = list(all_hdf5_list)
        else:
            # --task TASK1 TASK2 …  →  only those tasks, never skip
            force_all = True
            requested = set(args.task)
            available = {infer_task_name(h): h for h in all_hdf5_list}
            missing = requested - set(available.keys())
            if missing:
                print(f"[ERROR] These tasks were not found in suite {args.suite}:")
                for m in sorted(missing):
                    print(f"  {m}")
                print(f"Available tasks:")
                for n in sorted(available.keys()):
                    print(f"  {n}")
                sys.exit(1)
            hdf5_list = [available[t] for t in args.task if t in available]
    else:
        hdf5_list = list(all_hdf5_list)

    # ── Skip tasks whose folder already exists (unless --task given) ──
    pipeline_hdf5_list = list(hdf5_list)  # for pipeline step (may be pruned)
    if not force_all and "pipeline" in args.steps:
        skipped = []
        kept = []
        for hdf5 in hdf5_list:
            task_name = infer_task_name(hdf5)
            task_root = get_task_root(args.suite_root, task_name,
                                      args.projector is not None, args.projector or 18)
            if os.path.isdir(task_root):
                skipped.append(task_name)
            else:
                kept.append(hdf5)
        pipeline_hdf5_list = kept
        if skipped:
            print(f"[Skip] {len(skipped)} task(s) already have folders (use --task all to force):")
            for tn in skipped:
                print(f"  ↳ {tn}")
            print()

    n_tasks = len(hdf5_list)
    n_pipeline = len(pipeline_hdf5_list)

    print(f"{'='*60}")
    print(f"  LIBERO Suite Processing")
    print(f"  Suite      : {args.suite}")
    print(f"  Suite root : {args.suite_root}")
    print(f"  Tasks      : {n_tasks} total, {n_pipeline} to run")
    print(f"  Demos/task : {args.num_demos}")
    if args.demo is not None:
        print(f"  --demo     : {args.demo}")
    elif args.start is not None or args.end is not None:
        s = args.start if args.start is not None else 0
        e = args.end if args.end is not None else args.num_demos
        print(f"  Demo range : {s} → {e}")
    print(f"  Steps      : {args.steps}")
    print(f"  Batch steps: {args.batch_steps}")
    if args.task:
        print(f"  --task     : {args.task}")
    print(f"{'='*60}")
    for i, h in enumerate(hdf5_list):
        tn = infer_task_name(h)
        marker = "  " if h in pipeline_hdf5_list else "⏭ "
        print(f"  [{i+1:2d}] {marker}{tn}")
    print()

    if "pipeline" in args.steps:
        step_pipeline(args, pipeline_hdf5_list)

    if "aggregate" in args.steps:
        # Aggregate always uses the full hdf5_list (all tasks in scope)
        step_aggregate(args, hdf5_list)


if __name__ == "__main__":
    main()
