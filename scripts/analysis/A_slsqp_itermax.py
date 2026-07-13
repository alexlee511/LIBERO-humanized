#!/usr/bin/env python3
"""Measure per-frame SLSQP iteration counts for projector 27 on LIBERO demos.

This script re-runs the phase-0/phase-1 slice of the v19 preprocessor using
projector 27 and intercepts scipy.optimize.minimize(...) calls inside
A_elbow_projector_27.py to collect SLSQP iteration counts (result.nit) for each
frame.

Why rerun? Existing humanized.npz files do not store optimizer iteration data.

Examples:
    python A_slsqp_itermax.py --suite libero_10

    python A_slsqp_itermax.py --suite libero_10 --task KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it --demo 0 1 2

    python A_slsqp_itermax.py --existing_root scripts/result/humanized_npz/libero_10_humanized
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import warnings

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import mujoco
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv

import A_preprocess_human_demo_19 as pp19


DATASETS_DIR_DEFAULT = os.path.join(REPO_ROOT, "libero", "datasets")
DEFAULT_OUT_DIR = os.path.join(SCRIPTS_DIR, "result", "analysis")
DEFAULT_ROOT = os.path.join(SCRIPTS_DIR, "result", "humanized_npz", "libero_10_humanized")


def default_existing_root_for_suite(suite: str) -> str:
    return os.path.join(SCRIPTS_DIR, "result", "humanized_npz", f"{suite}_humanized")


def parse_args():
    ap = argparse.ArgumentParser(description="Collect SLSQP iteration counts for projector 27")
    ap.add_argument("--suite", default="libero_10", help="LIBERO suite name (default: libero_10)")
    ap.add_argument("--datasets_dir", default=DATASETS_DIR_DEFAULT,
                    help="Path to LIBERO datasets root")
    ap.add_argument("--existing_root", default=None,
                    help="Existing humanized suite root. If set, infer which task/demo pairs to rerun from existing humanized.npz files.")
    ap.add_argument("--task", nargs="+", default=None,
                    help="Optional task names to include")
    ap.add_argument("--demo", nargs="+", type=int, default=None,
                    help="Optional explicit demo indices")
    ap.add_argument("--start", type=int, default=None,
                    help="Start demo index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="End demo index (exclusive)")
    ap.add_argument("--num_demos", type=int, default=50,
                    help="Number of demos per task when no explicit demo filter is given")
    ap.add_argument("--critical_threshold", type=float, default=1.0,
                    help="Blend threshold used to select frames for iteration statistics")
    ap.add_argument("--error_critical_threshold", type=float, default=1.0,
                    help="Blend threshold used to select frames for orientation tolerance-excess summaries")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                    help="Directory to write CSV/TXT summaries")
    ap.add_argument("--out_prefix", default=None,
                    help="Optional output file prefix")
    ap.add_argument("--csv_only", action="store_true",
                    help="Run analysis and write CSV/TXT outputs only, without generating plots.")
    ap.add_argument("--plots_only", action="store_true",
                    help="Skip rerun and generate plots/TXT from existing CSV files.")
    ap.add_argument("--use_existing_csv", action="store_true",
                    help="Backward-compatible alias for --plots_only.")
    ap.add_argument("--csv_path", default=None,
                    help="Existing demo-level CSV path used with --plots_only")
    ap.add_argument("--task_csv_path", default=None,
                    help="Existing per-task CSV path used with --plots_only")
    ap.add_argument("--hist_csv_path", default=None,
                    help="Existing iteration histogram CSV path used with --plots_only")
    ap.add_argument("--frame_csv_path", default=None,
                    help="Existing per-frame error CSV path used with --plots_only")
    ap.add_argument("--parallel_tasks", action="store_true",
                    help="Process tasks in parallel. Each worker handles one task and its selected demos.")
    ap.add_argument("--num_workers", type=int, default=10,
                    help="Maximum number of task workers when --parallel_tasks is enabled")
    args = ap.parse_args()
    if args.use_existing_csv:
        args.plots_only = True
    if args.csv_only and args.plots_only:
        raise SystemExit("Choose only one of --csv_only or --plots_only")
    if args.existing_root is None:
        default_root = default_existing_root_for_suite(args.suite)
        if os.path.isdir(default_root):
            args.existing_root = default_root
    return args


def infer_task_name(hdf5_path: str) -> str:
    base = os.path.basename(hdf5_path)
    return base[:-len("_demo.hdf5")] if base.endswith("_demo.hdf5") else base


def discover_hdf5s(suite: str, datasets_dir: str, tasks: list[str] | None):
    suite_dir = os.path.join(datasets_dir, suite)
    hdf5s = sorted(glob.glob(os.path.join(suite_dir, "*_demo.hdf5")))
    if tasks:
        task_set = set(tasks)
        hdf5s = [path for path in hdf5s if infer_task_name(path) in task_set]
    return hdf5s


def discover_existing_demo_pairs(existing_root: str, tasks: list[str] | None):
    pairs = defaultdict(set)
    for npz_path in glob.glob(os.path.join(existing_root, "*_demo", "humanized_demo", "demo_*", "humanized.npz")):
        task_root = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(npz_path))))
        task_name = task_root[:-len("_demo")] if task_root.endswith("_demo") else task_root
        if tasks and task_name not in set(tasks):
            continue
        demo_dir = os.path.basename(os.path.dirname(npz_path))
        demo_idx = int(demo_dir.split("_")[-1])
        pairs[task_name].add(demo_idx)
    return {task: sorted(indices) for task, indices in pairs.items()}


def choose_demo_indices(args, task_name: str, inferred_pairs: dict[str, list[int]] | None):
    if inferred_pairs is not None:
        indices = inferred_pairs.get(task_name, [])
    elif args.demo is not None:
        indices = sorted(set(args.demo))
    else:
        start = 0 if args.start is None else args.start
        end = args.num_demos if args.end is None else args.end
        indices = list(range(start, end))

    if args.start is not None or args.end is not None:
        start = 0 if args.start is None else args.start
        end = (max(indices) + 1 if indices else 0) if args.end is None else args.end
        indices = [idx for idx in indices if start <= idx < end]
    return indices


def build_task_plans(args, hdf5s, inferred_pairs):
    plans = []
    for hdf5_path in hdf5s:
        task_name = infer_task_name(hdf5_path)
        demo_indices = choose_demo_indices(args, task_name, inferred_pairs)
        if not demo_indices:
            continue
        plans.append({
            "suite": args.suite,
            "hdf5_path": hdf5_path,
            "task_name": task_name,
            "demo_indices": demo_indices,
            "critical_threshold": args.critical_threshold,
            "error_critical_threshold": args.error_critical_threshold,
        })
    return plans


def load_demo_inputs(hdf5_path: str, demo_idx: int):
    q_demo = pp19.load_demo_joints(hdf5_path, demo_idx)
    with h5py.File(hdf5_path, "r") as f:
        demo_grp = f["data"][f"demo_{demo_idx}"]
        actions = np.array(demo_grp["actions"], dtype=np.float32)
        gripper_cmds = actions[:, 6]
        sim_states = None
        if "states" in demo_grp:
            sim_states = np.array(demo_grp["states"], dtype=np.float32)
        elif "sim_states" in demo_grp:
            sim_states = np.array(demo_grp["sim_states"], dtype=np.float32)
    return q_demo, gripper_cmds, sim_states


def build_tcp_positions(model, data, tcp_id, q_demo):
    T = q_demo.shape[0]
    tcp_positions = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()
    return tcp_positions


def rotation_angle_deg(R1, R2):
    R_err = R1 @ R2.T
    trace = np.clip(R_err.trace(), -1.0, 3.0)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(angle))


def compute_ori_tolerance_deg_from_blend(blend, ori_tol_max_deg: float = 180.0,
                                        hill_beta0: float = 0.55, hill_p: float = 8.0):
    blend = np.asarray(blend, dtype=np.float64)
    clipped = np.clip(blend, 0.0, 1.0)
    numerator = clipped ** hill_p
    denominator = numerator + (hill_beta0 ** hill_p)
    alpha = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    alpha = np.where(clipped >= 1.0, 1.0, alpha)
    alpha = np.where(clipped <= 0.0, 0.0, alpha)
    return ori_tol_max_deg * (1.0 - alpha)


def fk_tcp_series(model, data, tcp_id, q_seq):
    T = q_seq.shape[0]
    pos = np.zeros((T, 3), dtype=np.float64)
    ori = np.zeros((T, 3, 3), dtype=np.float64)
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_seq[t]
        mujoco.mj_fwdPosition(model, data)
        pos[t] = data.xpos[tcp_id].copy()
        ori[t] = data.xmat[tcp_id].reshape(3, 3).copy()
    return pos, ori


def install_slsqp_recorder(projector27_module):
    records = []
    original = projector27_module.scipy_minimize

    def wrapped_minimize(*args, **kwargs):
        result = original(*args, **kwargs)
        records.append({
            "nit": int(getattr(result, "nit", -1)),
            "nfev": int(getattr(result, "nfev", -1)),
            "njev": int(getattr(result, "njev", -1)),
            "success": bool(getattr(result, "success", False)),
            "status": int(getattr(result, "status", -1)),
            "message": str(getattr(result, "message", "")),
        })
        return result

    projector27_module.scipy_minimize = wrapped_minimize
    return original, records


def analyze_demo(projector, model, data, tcp_id, q_demo, gripper_cmds, sim_states,
                 critical_threshold, error_critical_threshold, slsqp_records):
    tcp_positions = build_tcp_positions(model, data, tcp_id, q_demo)
    approach_blend, _ = pp19.compute_approach_blend(
        tcp_positions,
        gripper_cmds,
        sim_states=sim_states,
        robot_nq=9,
    )

    q_human = np.zeros_like(q_demo)
    slsqp_records.clear()
    for t in range(q_demo.shape[0]):
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        qpos_new, _ = projector.project((model, data), qpos_in=q_demo[t], return_debug=True, approach_blend=approach_blend[t])
        q_human[t] = qpos_new[:7].astype(np.float32)

    if len(slsqp_records) != q_demo.shape[0]:
        raise RuntimeError(f"Expected {q_demo.shape[0]} SLSQP solves, got {len(slsqp_records)}")

    nit = np.array([item["nit"] for item in slsqp_records], dtype=np.int32)
    success = np.array([item["success"] for item in slsqp_records], dtype=bool)
    critical_mask = approach_blend >= critical_threshold
    error_critical_mask = approach_blend >= error_critical_threshold

    demo_pos, demo_ori = fk_tcp_series(model, data, tcp_id, q_demo)
    human_pos, human_ori = fk_tcp_series(model, data, tcp_id, q_human)
    pos_err_mm = np.linalg.norm(demo_pos - human_pos, axis=1) * 1000.0
    ori_err_deg = np.array([
        rotation_angle_deg(demo_ori[t], human_ori[t]) for t in range(q_demo.shape[0])
    ], dtype=np.float64)
    ori_tol_deg = compute_ori_tolerance_deg_from_blend(approach_blend)
    ori_excess_deg = np.maximum(ori_err_deg - ori_tol_deg, 0.0)
    within_tol = ori_err_deg <= (ori_tol_deg + 1e-6)
    violation = np.logical_not(within_tol)

    return {
        "nit": nit,
        "success": success,
        "approach_blend": approach_blend,
        "critical_mask": critical_mask,
        "error_critical_mask": error_critical_mask,
        "avg_nit": float(np.mean(nit)),
        "max_nit": int(np.max(nit)),
        "avg_nit_critical": float(np.mean(nit[critical_mask])) if critical_mask.any() else 0.0,
        "max_nit_critical": int(np.max(nit[critical_mask])) if critical_mask.any() else 0,
        "hit_max_count": int(np.sum(nit >= projector.slsqp_maxiter)),
        "non_hit_max_ratio": float(np.mean(nit < projector.slsqp_maxiter)),
        "frame_success_rate": float(np.mean(success)),
        "n_frames": int(q_demo.shape[0]),
        "n_critical": int(np.sum(critical_mask)),
        "n_error_critical": int(np.sum(error_critical_mask)),
        "pos_all_mean_mm": float(np.mean(pos_err_mm)),
        "pos_all_max_mm": float(np.max(pos_err_mm)),
        "ori_within_tol_ratio_all": float(np.mean(within_tol)),
        "ori_violation_ratio_all": float(np.mean(violation)),
        "ori_excess_all_mean_deg": float(np.mean(ori_excess_deg)),
        "ori_within_tol_ratio_critical": float(np.mean(within_tol[error_critical_mask])) if error_critical_mask.any() else 0.0,
        "ori_violation_ratio_critical": float(np.mean(violation[error_critical_mask])) if error_critical_mask.any() else 0.0,
        "ori_excess_error_critical_mean_deg": float(np.mean(ori_excess_deg[error_critical_mask])) if error_critical_mask.any() else 0.0,
        "ori_excess_error_critical_max_deg": float(np.max(ori_excess_deg[error_critical_mask])) if error_critical_mask.any() else 0.0,
        "pos_err_mm": pos_err_mm.astype(np.float32),
        "ori_err_deg": ori_err_deg.astype(np.float32),
        "ori_excess_deg": ori_excess_deg.astype(np.float32),
    }


def short_task_name(task_name: str, max_len: int = 18) -> str:
    if len(task_name) <= max_len:
        return task_name
    return task_name[:max_len - 3] + "..."


def build_task_aggregate_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_name"]].append(row)

    task_rows = []
    for task_name in sorted(grouped):
        task_items = grouped[task_name]
        task_rows.append({
            "task_name": task_name,
            "n_demos": len(task_items),
            "avg_nit_mean": float(np.mean([r["avg_nit"] for r in task_items])),
            "avg_nit_critical_mean": float(np.mean([r["avg_nit_critical"] for r in task_items if r["n_critical"] > 0])) if any(r["n_critical"] > 0 for r in task_items) else 0.0,
            "hit_max_ratio_mean": float(np.mean([r["hit_max_ratio"] for r in task_items])),
            "non_hit_max_ratio_mean": float(np.mean([r["non_hit_max_ratio"] for r in task_items])),
            "pos_all_mean_mm": float(np.mean([r["pos_all_mean_mm"] for r in task_items])),
            "ori_within_tol_ratio_all_mean": float(np.mean([r["ori_within_tol_ratio_all"] for r in task_items])),
            "ori_violation_ratio_all_mean": float(np.mean([r["ori_violation_ratio_all"] for r in task_items])),
            "ori_excess_all_mean_deg": float(np.mean([r["ori_excess_all_mean_deg"] for r in task_items])),
            "ori_within_tol_ratio_critical_mean": float(np.mean([r["ori_within_tol_ratio_critical"] for r in task_items if r["n_error_critical"] > 0])) if any(r["n_error_critical"] > 0 for r in task_items) else 0.0,
            "ori_violation_ratio_critical_mean": float(np.mean([r["ori_violation_ratio_critical"] for r in task_items if r["n_error_critical"] > 0])) if any(r["n_error_critical"] > 0 for r in task_items) else 0.0,
            "ori_excess_error_critical_mean_deg": float(np.mean([r["ori_excess_error_critical_mean_deg"] for r in task_items if r["n_error_critical"] > 0])) if any(r["n_error_critical"] > 0 for r in task_items) else 0.0,
        })
    return task_rows


def build_iteration_histogram(slsqp_maxiter: int, hist_counts: np.ndarray):
    return [
        {
            "iteration": iteration,
            "frame_count": int(hist_counts[iteration]),
            "frame_ratio": float(hist_counts[iteration] / max(np.sum(hist_counts[1:]), 1)),
        }
        for iteration in range(1, slsqp_maxiter + 1)
    ]



def _safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value, default=0):
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def read_csv_dicts(path, numeric=True):
    if not path or not os.path.isfile(path):
        return []
    with open(path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not numeric:
        return rows
    for row in rows:
        for key, value in list(row.items()):
            if key == "task_name":
                continue
            if value is None or value == "":
                row[key] = 0
                continue
            try:
                fv = float(value)
                row[key] = int(fv) if fv.is_integer() and key not in {"avg_nit", "pos_all_mean_mm", "pos_all_max_mm", "ori_excess_all_mean_deg", "ori_excess_error_critical_mean_deg", "ori_excess_error_critical_max_deg", "frame_ratio", "pos_err_mm", "ori_err_deg", "ori_excess_deg"} else fv
            except Exception:
                pass
    return rows


def _weighted_mean_from_hist(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or np.sum(y) <= 0:
        return 0.0
    return float(np.sum(x * y) / np.sum(y))


def _format_stat_value(value, unit=None):
    value = float(value)
    abs_value = abs(value)
    if value == 0.0:
        text = "0.0000"
    elif abs_value < 1e-4:
        text = f"{value:.3e}"
    else:
        text = f"{value:.4f}"
    return f"{text} {unit}" if unit else text


def _format_stat_lines(stat_items):
    labels = [label for label, _ in stat_items]
    label_width = max((len(label) for label in labels), default=0)
    return "\n".join(f"{label.ljust(label_width)}: {value}" for label, value in stat_items)


def _hist_demo_ratio(ax, vals, title, xlabel, average_label, max_label=None, unit=None):
    vals = np.asarray(vals, dtype=np.float64)
    weights = np.ones_like(vals) / max(len(vals), 1)
    ax.hist(vals, bins=min(20, max(5, len(vals) // 5)), weights=weights, alpha=0.85)
    mean_val = float(np.mean(vals)) if len(vals) else 0.0
    max_val = float(np.max(vals)) if len(vals) else 0.0
    ax.axvline(mean_val, linestyle="--", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Demo ratio")
    lines = [(average_label, _format_stat_value(mean_val, unit))]
    if max_label:
        lines.append((max_label, _format_stat_value(max_val, unit)))
    ax.text(0.98, 0.95, _format_stat_lines(lines), transform=ax.transAxes,
            ha="right", va="top", multialignment="left", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.grid(True, alpha=0.25)


def _bar_per_task(ax, task_rows, key, title, ylabel, average_label, max_label=None, unit=None):
    task_labels = [short_task_name(row["task_name"], 16) for row in task_rows]
    x = np.arange(len(task_rows))
    vals = np.asarray([_safe_float(row.get(key, 0.0)) for row in task_rows], dtype=np.float64)
    ax.bar(x, vals, alpha=0.85)
    average_val = float(np.mean(vals)) if len(vals) else 0.0
    max_val = float(np.max(vals)) if len(vals) else 0.0
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, ha="right")
    lines = [(average_label, _format_stat_value(average_val, unit))]
    if max_label:
        lines.append((max_label, _format_stat_value(max_val, unit)))
    ax.text(0.98, 0.95, _format_stat_lines(lines), transform=ax.transAxes,
            ha="right", va="top", multialignment="left", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.grid(True, axis="y", alpha=0.25)


def write_plots(rows, task_rows, hist_rows, frame_rows, args, prefix):
    if plt is None or not rows:
        if plt is None:
            warnings.warn("matplotlib not available, skipping A_slsqp_itermax plots")
        return []

    os.makedirs(args.out_dir, exist_ok=True)
    plot_paths = []

    overview_specs = [
        ("avg_nit", "Demo Distribution of Average SLSQP Iteration", "Average SLSQP iteration", "Average iteration", "Max demo-avg. iteration", None, "overview_avg_iteration"),
        ("pos_all_mean_mm", "Demo Distribution of Average Position Error", "Average position error (mm)", "Average position error", "Max demo-avg. position error", "mm", "overview_avg_position_error"),
        ("ori_excess_all_mean_deg", "Demo Distribution of Average Orientation Excess", "Average orientation excess (deg)", "Average orientation excess", "Max demo-avg. orientation excess", "deg", "overview_avg_orientation_excess"),
    ]
    for key, title, xlabel, average_label, max_label, unit, suffix in overview_specs:
        fig, ax = plt.subplots(figsize=(8, 5))
        _hist_demo_ratio(
            ax,
            [_safe_float(row.get(key, 0.0)) for row in rows],
            title,
            xlabel,
            average_label,
            max_label=max_label,
            unit=unit,
        )
        fig.tight_layout()
        path = os.path.join(args.out_dir, f"{prefix}_{suffix}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    if hist_rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.asarray([_safe_int(row.get("iteration", 0)) for row in hist_rows], dtype=np.int32)
        y = np.asarray([_safe_float(row.get("frame_ratio", 0.0)) for row in hist_rows], dtype=np.float64)
        counts = np.asarray([_safe_float(row.get("frame_count", 0.0)) for row in hist_rows], dtype=np.float64)
        if not np.any(y) and np.sum(counts) > 0:
            y = counts / np.sum(counts)
        avg_iter = _weighted_mean_from_hist(x, y)
        max_iter = int(np.max(x)) if len(x) else 0
        max_ratio = float(y[x == max_iter][0]) if len(x) and np.any(x == max_iter) else 0.0
        ax.bar(x, y, alpha=0.85, width=0.9)
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Frame ratio")
        ax.set_title("Frame Ratio by Iteration Count")
        ax.set_xlim(0.5, max(x) + 0.5 if len(x) else 1.5)
        ax.text(
            0.98,
            0.95,
            _format_stat_lines([
                ("Average iteration", _format_stat_value(avg_iter)),
                ("Hit Max iteration (100)", f"{_format_stat_value(100.0 * max_ratio)} %"),
            ]),
            transform=ax.transAxes,
            ha="right",
            va="top",
            multialignment="left",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        path = os.path.join(args.out_dir, f"{prefix}_iteration_histogram.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    if task_rows:
        per_task_specs = [
            ("avg_nit_mean", "Average SLSQP Iteration Per Task", "Iterations", "Average iteration", "Max demo-avg. iteration", None, "per_task_avg_iteration"),
            ("pos_all_mean_mm", "Average Position Error Per Task", "TCP position error (mm)", "Average position error", "Max demo-avg. position error", "mm", "per_task_avg_position_error"),
            ("ori_excess_all_mean_deg", "Average Orientation Excess Per Task", "Orientation excess (deg)", "Average orientation excess", "Max demo-avg. orientation excess", "deg", "per_task_avg_orientation_excess"),
        ]
        for key, title, ylabel, average_label, max_label, unit, suffix in per_task_specs:
            fig, ax = plt.subplots(figsize=(max(10, len(task_rows) * 1.2), 5))
            _bar_per_task(ax, task_rows, key, title, ylabel, average_label, max_label=max_label, unit=unit)
            fig.tight_layout()
            path = os.path.join(args.out_dir, f"{prefix}_{suffix}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

    # Optional per-frame error plots. These require a new frame-level CSV generated by this patched script.
    if frame_rows:
        pos_vals = np.asarray([_safe_float(row.get("pos_err_mm", 0.0)) for row in frame_rows], dtype=np.float64)
        ori_vals = np.asarray([_safe_float(row.get("ori_excess_deg", 0.0)) for row in frame_rows], dtype=np.float64)
        if len(pos_vals):
            fig, ax = plt.subplots(figsize=(8, 5))
            weights = np.ones_like(pos_vals) / max(len(pos_vals), 1)
            ax.hist(pos_vals, bins=40, weights=weights, alpha=0.85)
            avg = float(np.mean(pos_vals))
            max_val = float(np.max(pos_vals))
            ax.axvline(avg, linestyle="--", linewidth=1.5)
            ax.set_title("Frame Ratio by Position Error")
            ax.set_xlabel("Position error (mm)")
            ax.set_ylabel("Frame ratio")
            ax.text(
                0.98,
                0.95,
                _format_stat_lines([
                    ("Avg. position error", _format_stat_value(avg, 'mm')),
                    ("Max position error", _format_stat_value(max_val, 'mm')),
                ]),
                transform=ax.transAxes,
                ha="right",
                va="top",
                multialignment="left",
                fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            path = os.path.join(args.out_dir, f"{prefix}_frame_ratio_position_error.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)
        if len(ori_vals):
            fig, ax = plt.subplots(figsize=(8, 5))
            weights = np.ones_like(ori_vals) / max(len(ori_vals), 1)
            ax.hist(ori_vals, bins=40, weights=weights, alpha=0.85)
            avg = float(np.mean(ori_vals))
            max_val = float(np.max(ori_vals))
            ax.axvline(avg, linestyle="--", linewidth=1.5)
            ax.set_title("Frame Ratio by Orientation Excess")
            ax.set_xlabel("Orientation excess (deg)")
            ax.set_ylabel("Frame ratio")
            ax.text(
                0.98,
                0.95,
                _format_stat_lines([
                    ("Avg. orientation excess", _format_stat_value(avg, 'deg')),
                    ("Max orientation excess", _format_stat_value(max_val, 'deg')),
                ]),
                transform=ax.transAxes,
                ha="right",
                va="top",
                multialignment="left",
                fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            path = os.path.join(args.out_dir, f"{prefix}_frame_ratio_orientation_excess.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

    return plot_paths


def write_summary(rows, hist_rows, args, prefix):
    txt_path = os.path.join(args.out_dir, f"{prefix}_summary.txt")
    with open(txt_path, "w") as f:
        f.write("# SLSQP Iteration Summary (projector 27, v19 phase-0/1 rerun)\n")
        f.write(f"# suite={args.suite}\n")
        f.write(f"# critical_threshold={args.critical_threshold}\n")
        f.write(f"# error_critical_threshold={args.error_critical_threshold}\n\n")
        if rows:
            avg_nit = float(np.mean([row["avg_nit"] for row in rows]))
            max_nit = int(np.max([row["max_nit"] for row in rows]))
            avg_crit = float(np.mean([row["avg_nit_critical"] for row in rows if row["n_critical"] > 0])) if any(row["n_critical"] > 0 for row in rows) else 0.0
            hit_ratio = float(np.mean([row["hit_max_ratio"] for row in rows]))
            non_hit_ratio = float(np.mean([row["non_hit_max_ratio"] for row in rows]))
            frame_success_rate = float(np.mean([row["frame_success_rate"] for row in rows]))
            pos_all_mean = float(np.mean([row["pos_all_mean_mm"] for row in rows]))
            ori_within_all_mean = float(np.mean([row["ori_within_tol_ratio_all"] for row in rows]))
            ori_violation_all_mean = float(np.mean([row["ori_violation_ratio_all"] for row in rows]))
            ori_excess_all_mean = float(np.mean([row["ori_excess_all_mean_deg"] for row in rows]))

            hit_max_frame_ratio = 0.0
            if hist_rows:
                hist_map = {
                    _safe_int(row.get("iteration", 0)): _safe_float(row.get("frame_ratio", 0.0))
                    for row in hist_rows
                }
                max_iter_hist = max(hist_map) if hist_map else 0
                hit_max_frame_ratio = float(hist_map.get(max_iter_hist, 0.0))

            f.write("[solver_usage]\n")
            f.write(f"demos={len(rows)}\n")
            f.write(f"avg_nit_mean={avg_nit:.6f}\n")
            f.write(f"avg_nit_critical_mean={avg_crit:.6f}\n")
            f.write(f"max_nit_global={max_nit}\n")
            f.write(f"hit_max_ratio_mean={hit_ratio:.6f}\n")
            f.write(f"non_hit_max_ratio_mean={non_hit_ratio:.6f}\n")
            f.write(f"frame_success_rate_mean={frame_success_rate:.6f}\n")
            f.write(f"hit_max_frame_ratio_global={hit_max_frame_ratio:.6f}\n")
            f.write(f"hit_max_frame_percent_global={100.0 * hit_max_frame_ratio:.4f}\n\n")

            f.write("[tracking_accuracy_all_frames]\n")
            f.write(f"whole_trajectory_pos_mean_mm={pos_all_mean:.6f}\n")
            f.write(f"all_frame_within_tolerance_ratio_mean={ori_within_all_mean:.6f}\n")
            f.write(f"all_frame_violation_ratio_mean={ori_violation_all_mean:.6f}\n")
            f.write(f"all_frame_orientation_excess_mean_deg={ori_excess_all_mean:.6f}\n\n")

            f.write("[threshold_usage]\n")
            f.write("critical_threshold controls only avg_nit_critical / max_nit_critical.\n")
            f.write("Orientation excess tolerance is computed for every frame, not only blend==1 or blend-selected frames.\n")
            f.write("Per-frame orientation excess = max(orientation_error - blend-dependent_tolerance, 0).\n")
        else:
            f.write("No rows written.\n")
    return txt_path


def write_error_report(rows, frame_rows, args, prefix):
    report_dir = os.path.join(args.out_dir, "report")
    os.makedirs(report_dir, exist_ok=True)
    report_csv_path = os.path.join(report_dir, f"{prefix}_error_report.csv")
    report_txt_path = os.path.join(report_dir, f"{prefix}_error_report.txt")

    pos_vals = np.asarray([_safe_float(row.get("pos_err_mm", 0.0)) for row in frame_rows], dtype=np.float64)
    ori_excess_vals = np.asarray([_safe_float(row.get("ori_excess_deg", 0.0)) for row in frame_rows], dtype=np.float64)

    if len(pos_vals) == 0 or len(ori_excess_vals) == 0:
        summary_row = {
            "n_demos": str(len(rows)),
            "n_frames": str(len(frame_rows)),
            "avg_tcp_position_error_mm": "0.00000",
            "max_tcp_position_error_mm": "0.00000",
            "avg_tcp_orientation_excess_deg": "0.00000",
            "max_tcp_orientation_excess_deg": "0.00000",
        }
    else:
        summary_row = {
            "n_demos": str(len(rows)),
            "n_frames": str(len(frame_rows)),
            "avg_tcp_position_error_mm": f"{float(np.mean(pos_vals)):.5f}",
            "max_tcp_position_error_mm": f"{float(np.max(pos_vals)):.5f}",
            "avg_tcp_orientation_excess_deg": f"{float(np.mean(ori_excess_vals)):.5f}",
            "max_tcp_orientation_excess_deg": f"{float(np.max(ori_excess_vals)):.5f}",
        }

    fieldnames = [
        "n_demos",
        "n_frames",
        "avg_tcp_position_error_mm",
        "max_tcp_position_error_mm",
        "avg_tcp_orientation_excess_deg",
        "max_tcp_orientation_excess_deg",
    ]
    with open(report_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(summary_row)

    with open(report_txt_path, "w") as f:
        f.write("# SLSQP Sufficiency Error Report\n")
        f.write(f"suite={args.suite}\n")
        f.write(f"n_demos={summary_row['n_demos']}\n")
        f.write(f"n_frames={summary_row['n_frames']}\n\n")
        f.write("[overall_tcp_error]\n")
        f.write(f"avg_tcp_position_error_mm={summary_row['avg_tcp_position_error_mm']}\n")
        f.write(f"max_tcp_position_error_mm={summary_row['max_tcp_position_error_mm']}\n")
        f.write(f"avg_tcp_orientation_excess_deg={summary_row['avg_tcp_orientation_excess_deg']}\n")
        f.write(f"max_tcp_orientation_excess_deg={summary_row['max_tcp_orientation_excess_deg']}\n")

    return report_csv_path, report_txt_path


def write_outputs(rows, hist_counts, slsqp_maxiter, args, frame_rows=None):
    frame_rows = frame_rows or []
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = args.out_prefix or f"{args.suite}_p27_slsqp_itermax"
    csv_path = os.path.join(args.out_dir, f"{prefix}.csv")
    task_csv_path = os.path.join(args.out_dir, f"{prefix}_per_task.csv")
    hist_csv_path = os.path.join(args.out_dir, f"{prefix}_iteration_histogram.csv")
    frame_csv_path = os.path.join(args.out_dir, f"{prefix}_frame_errors.csv")
    task_rows = build_task_aggregate_rows(rows)
    hist_rows = build_iteration_histogram(slsqp_maxiter, hist_counts)

    fieldnames = [
        "task_name", "demo_idx", "n_frames", "n_critical",
        "avg_nit", "max_nit", "avg_nit_critical", "max_nit_critical",
        "hit_max_count", "hit_max_ratio", "non_hit_max_ratio", "frame_success_rate",
        "n_error_critical", "pos_all_mean_mm", "pos_all_max_mm",
        "ori_within_tol_ratio_all", "ori_violation_ratio_all", "ori_excess_all_mean_deg",
        "ori_within_tol_ratio_critical", "ori_violation_ratio_critical",
        "ori_excess_error_critical_mean_deg", "ori_excess_error_critical_max_deg",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    task_fieldnames = [
        "task_name", "n_demos", "avg_nit_mean", "avg_nit_critical_mean",
        "hit_max_ratio_mean", "non_hit_max_ratio_mean", "pos_all_mean_mm",
        "ori_within_tol_ratio_all_mean", "ori_violation_ratio_all_mean", "ori_excess_all_mean_deg",
        "ori_within_tol_ratio_critical_mean", "ori_violation_ratio_critical_mean",
        "ori_excess_error_critical_mean_deg",
    ]
    with open(task_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=task_fieldnames)
        writer.writeheader()
        writer.writerows(task_rows)

    hist_fieldnames = ["iteration", "frame_count", "frame_ratio"]
    with open(hist_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=hist_fieldnames)
        writer.writeheader()
        writer.writerows(hist_rows)

    if frame_rows:
        frame_fieldnames = ["task_name", "demo_idx", "frame_idx", "pos_err_mm", "ori_err_deg", "ori_excess_deg"]
        with open(frame_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=frame_fieldnames)
            writer.writeheader()
            writer.writerows(frame_rows)

    txt_path = write_summary(rows, hist_rows, args, prefix)
    report_csv_path, report_txt_path = write_error_report(rows, frame_rows, args, prefix)
    plot_paths = [] if args.csv_only else write_plots(rows, task_rows, hist_rows, frame_rows, args, prefix)
    return csv_path, task_csv_path, hist_csv_path, frame_csv_path, txt_path, report_csv_path, report_txt_path, plot_paths


def write_outputs_from_existing_csv(args):
    prefix = args.out_prefix or f"{args.suite}_p27_slsqp_itermax"
    csv_path = args.csv_path or os.path.join(args.out_dir, f"{prefix}.csv")
    task_csv_path = args.task_csv_path or os.path.join(args.out_dir, f"{prefix}_per_task.csv")
    hist_csv_path = args.hist_csv_path or os.path.join(args.out_dir, f"{prefix}_iteration_histogram.csv")
    frame_csv_path = args.frame_csv_path or os.path.join(args.out_dir, f"{prefix}_frame_errors.csv")

    rows = read_csv_dicts(csv_path)
    task_rows = read_csv_dicts(task_csv_path)
    if not task_rows and rows:
        task_rows = build_task_aggregate_rows(rows)
    hist_rows = read_csv_dicts(hist_csv_path)
    frame_rows = read_csv_dicts(frame_csv_path)
    txt_path = write_summary(rows, hist_rows, args, prefix)
    report_csv_path, report_txt_path = write_error_report(rows, frame_rows, args, prefix)
    plot_paths = write_plots(rows, task_rows, hist_rows, frame_rows, args, prefix)
    return csv_path, task_csv_path, hist_csv_path, frame_csv_path, txt_path, report_csv_path, report_txt_path, plot_paths

def analyze_task_plan(plan):
    task_name = plan["task_name"]
    benchmark = get_benchmark(plan["suite"])()
    task_names = benchmark.get_task_names()
    task_idx = task_names.index(task_name)
    bddl_path = benchmark.get_task_bddl_file_path(task_idx)

    projector27_module = importlib.import_module("A_elbow_projector_27")
    original_minimize, slsqp_records = install_slsqp_recorder(projector27_module)

    rows = []
    frame_rows = []
    slsqp_maxiter = None
    hist_counts = None
    try:
        env = ControlEnv(
            bddl_file_name=bddl_path,
            robots=["Panda"],
            controller="JOINT_POSITION",
            has_renderer=False,
            use_camera_obs=False,
            horizon=1000,
            ignore_done=True,
            hard_reset=True,
        )
        sim = env.sim
        model, data = pp19.unwrap_mujoco(sim)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")

        Projector = pp19.load_projector_class(27)
        projector = Projector(
            arm_joint_names=[f"robot0_joint{i}" for i in range(1, 8)],
            shoulder_body="robot0_link2",
            elbow_body="robot0_link4",
            wrist_body="robot0_link6",
            w_temporal=30.0,
            w_ori=0.0,
            approach_ori_boost=14.0,
            approach_elbow_damp=0.95,
            w_elbow=36.0,
            w_link7=6.0,
            w_posture=0.05,
        )
        projector.bind(sim)
        slsqp_maxiter = int(projector.slsqp_maxiter)
        hist_counts = np.zeros(slsqp_maxiter + 1, dtype=np.int64)

        demo_indices = list(plan["demo_indices"])
        total_demos = len(demo_indices)
        logs = [f"[Task] {task_name} demos={demo_indices}"]
        print(f"[Start][Task] {task_name} demos={total_demos}", flush=True)
        for demo_pos, demo_idx in enumerate(demo_indices, start=1):
            print(f"[Progress][Task {task_name}] demo {demo_pos}/{total_demos} (demo_{demo_idx:02d})", flush=True)
            q_demo, gripper_cmds, sim_states = load_demo_inputs(plan["hdf5_path"], demo_idx)
            stats = analyze_demo(
                projector,
                model,
                data,
                tcp_id,
                q_demo,
                gripper_cmds,
                sim_states,
                plan["critical_threshold"],
                plan["error_critical_threshold"],
                slsqp_records,
            )
            hit_max_ratio = stats["hit_max_count"] / max(stats["n_frames"], 1)
            row = {
                "task_name": task_name,
                "demo_idx": demo_idx,
                "n_frames": stats["n_frames"],
                "n_critical": stats["n_critical"],
                "avg_nit": stats["avg_nit"],
                "max_nit": stats["max_nit"],
                "avg_nit_critical": stats["avg_nit_critical"],
                "max_nit_critical": stats["max_nit_critical"],
                "hit_max_count": stats["hit_max_count"],
                "hit_max_ratio": hit_max_ratio,
                "non_hit_max_ratio": stats["non_hit_max_ratio"],
                "frame_success_rate": stats["frame_success_rate"],
                "n_error_critical": stats["n_error_critical"],
                "pos_all_mean_mm": stats["pos_all_mean_mm"],
                "pos_all_max_mm": stats["pos_all_max_mm"],
                "ori_within_tol_ratio_all": stats["ori_within_tol_ratio_all"],
                "ori_violation_ratio_all": stats["ori_violation_ratio_all"],
                "ori_excess_all_mean_deg": stats["ori_excess_all_mean_deg"],
                "ori_within_tol_ratio_critical": stats["ori_within_tol_ratio_critical"],
                "ori_violation_ratio_critical": stats["ori_violation_ratio_critical"],
                "ori_excess_error_critical_mean_deg": stats["ori_excess_error_critical_mean_deg"],
                "ori_excess_error_critical_max_deg": stats["ori_excess_error_critical_max_deg"],
            }
            rows.append(row)
            for frame_idx, (pos_err, ori_err, ori_excess) in enumerate(zip(stats["pos_err_mm"], stats["ori_err_deg"], stats["ori_excess_deg"])):
                frame_rows.append({
                    "task_name": task_name,
                    "demo_idx": demo_idx,
                    "frame_idx": frame_idx,
                    "pos_err_mm": float(pos_err),
                    "ori_err_deg": float(ori_err),
                    "ori_excess_deg": float(ori_excess),
                })
            hist_counts += np.bincount(stats["nit"], minlength=slsqp_maxiter + 1)[:slsqp_maxiter + 1]
            logs.append(
                f"  demo_{demo_idx:02d}: avg_nit={row['avg_nit']:.2f} "
                f"max_nit={row['max_nit']} pos_mm={row['pos_all_mean_mm']:.4f} "
                f"excess@{plan['error_critical_threshold']:.2f}={row['ori_excess_error_critical_mean_deg']:.3f} "
                f"hit_max={row['hit_max_count']}"
            )
        print(f"[Done][Task] {task_name} demos={total_demos}", flush=True)
        env.close()
    finally:
        projector27_module.scipy_minimize = original_minimize

    return rows, frame_rows, hist_counts, slsqp_maxiter, logs


def main():
    args = parse_args()

    if args.plots_only:
        csv_path, task_csv_path, hist_csv_path, frame_csv_path, txt_path, report_csv_path, report_txt_path, plot_paths = write_outputs_from_existing_csv(args)
        print(f"[OK] Used demo CSV {csv_path}")
        print(f"[OK] Used per-task CSV {task_csv_path}")
        print(f"[OK] Used iteration histogram CSV {hist_csv_path}")
        if os.path.isfile(frame_csv_path):
            print(f"[OK] Used frame error CSV {frame_csv_path}")
        else:
            print(f"[Warn] No frame error CSV found at {frame_csv_path}; skipped frame-level error plots")
        print(f"[OK] Wrote {txt_path}")
        print(f"[OK] Wrote {report_csv_path}")
        print(f"[OK] Wrote {report_txt_path}")
        for plot_path in plot_paths:
            print(f"[OK] Wrote {plot_path}")
        return

    inferred_pairs = None
    if args.existing_root:
        inferred_pairs = discover_existing_demo_pairs(args.existing_root, args.task)
        if not inferred_pairs:
            raise SystemExit(f"No demo pairs found under existing_root={args.existing_root}")

    hdf5s = discover_hdf5s(args.suite, args.datasets_dir, args.task)
    if not hdf5s:
        raise SystemExit("No HDF5 tasks found for the requested filters")

    task_plans = build_task_plans(args, hdf5s, inferred_pairs)
    if not task_plans:
        raise SystemExit("No task/demo pairs selected after applying filters")

    total_tasks = len(task_plans)
    total_demos = sum(len(plan["demo_indices"]) for plan in task_plans)
    print(f"[Start] suite={args.suite} tasks={total_tasks} demos={total_demos}", flush=True)

    rows = []
    frame_rows = []
    hist_counts = None
    slsqp_maxiter = None
    if args.parallel_tasks and len(task_plans) > 1:
        max_workers = max(1, min(args.num_workers, len(task_plans)))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(analyze_task_plan, plan): plan for plan in task_plans}
            completed_tasks = 0
            completed_demos = 0
            for future in as_completed(future_map):
                plan = future_map[future]
                task_rows, task_frame_rows, task_hist_counts, task_slsqp_maxiter, logs = future.result()
                rows.extend(task_rows)
                frame_rows.extend(task_frame_rows)
                completed_tasks += 1
                completed_demos += len(task_rows)
                if slsqp_maxiter is None:
                    slsqp_maxiter = task_slsqp_maxiter
                    hist_counts = np.zeros(slsqp_maxiter + 1, dtype=np.int64)
                hist_counts += task_hist_counts
                print()
                for line in logs:
                    print(line, flush=True)
                print(
                    f"[Progress] tasks {completed_tasks}/{total_tasks} done, demos {completed_demos}/{total_demos} done, remaining_tasks={total_tasks - completed_tasks}",
                    flush=True,
                )
    else:
        completed_tasks = 0
        completed_demos = 0
        for plan in task_plans:
            print(f"[Queue] task {completed_tasks + 1}/{total_tasks}: {plan['task_name']} ({len(plan['demo_indices'])} demos)", flush=True)
            task_rows, task_frame_rows, task_hist_counts, task_slsqp_maxiter, logs = analyze_task_plan(plan)
            rows.extend(task_rows)
            frame_rows.extend(task_frame_rows)
            completed_tasks += 1
            completed_demos += len(task_rows)
            if slsqp_maxiter is None:
                slsqp_maxiter = task_slsqp_maxiter
                hist_counts = np.zeros(slsqp_maxiter + 1, dtype=np.int64)
            hist_counts += task_hist_counts
            print()
            for line in logs:
                print(line, flush=True)
            print(
                f"[Progress] tasks {completed_tasks}/{total_tasks} done, demos {completed_demos}/{total_demos} done, remaining_tasks={total_tasks - completed_tasks}",
                flush=True,
            )

    rows.sort(key=lambda row: (row["task_name"], row["demo_idx"]))
    frame_rows.sort(key=lambda row: (row["task_name"], row["demo_idx"], row["frame_idx"]))
    csv_path, task_csv_path, hist_csv_path, frame_csv_path, txt_path, report_csv_path, report_txt_path, plot_paths = write_outputs(rows, hist_counts, slsqp_maxiter, args, frame_rows)
    print(f"\n[OK] Wrote {csv_path}")
    print(f"[OK] Wrote {task_csv_path}")
    print(f"[OK] Wrote {hist_csv_path}")
    print(f"[OK] Wrote {frame_csv_path}")
    print(f"[OK] Wrote {txt_path}")
    print(f"[OK] Wrote {report_csv_path}")
    print(f"[OK] Wrote {report_txt_path}")
    for plot_path in plot_paths:
        print(f"[OK] Wrote {plot_path}")


if __name__ == "__main__":
    main()
