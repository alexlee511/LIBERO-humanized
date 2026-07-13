#!/usr/bin/env python3
"""Analyze projector 28 activation, error, and tolerance-excess behavior."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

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
DEFAULT_OUT_DIR_TEMPLATE = os.path.join(SCRIPTS_DIR, "result", "{suite}_p28_orientation_activation")
PREPROCESS_ROOT_TEMPLATE = os.path.join(SCRIPTS_DIR, "result", "humanized_npz", "{suite}_humanized_v20p28")
ORI_TOL_MAX_DEG = 180.0
ZERO_TOL_EPS_DEG = 1e-9
CURRENT_TOL_EXCESS_PCT_CAP = 1000.0
STAGE_ORDER = ["projector", "preprocess"]
STAGE_LABELS = {
    "projector": "Projector",
    "preprocess": "Final",
}
PLOT_VARIANTS = {
    "whole_projector": ["projector"],
    "whole_preprocess": ["preprocess"],
    "both": ["projector", "preprocess"],
}


def parse_args():
    ap = argparse.ArgumentParser(description="Analyze projector 28 orientation activation on LIBERO demos")
    ap.add_argument("--suite", default="libero_10", help="LIBERO suite name")
    ap.add_argument("--datasets_dir", default=DATASETS_DIR_DEFAULT, help="Path to LIBERO datasets root")
    ap.add_argument("--task", nargs="+", default=None, help="Optional task names to include")
    ap.add_argument("--demo", nargs="+", type=int, default=None, help="Optional explicit demo indices")
    ap.add_argument("--start", type=int, default=None, help="Start demo index (inclusive)")
    ap.add_argument("--end", type=int, default=None, help="End demo index (exclusive)")
    ap.add_argument("--num_demos", type=int, default=50, help="Number of demos per task when no explicit demo filter is given")
    ap.add_argument("--critical_threshold", type=float, default=0.0,
                    help="Blend threshold used for per-task summaries. Use 0.0 to summarize all frames.")
    ap.add_argument("--threshold_start", type=float, default=0.0, help="Threshold sweep start (inclusive)")
    ap.add_argument("--threshold_end", type=float, default=1.0, help="Threshold sweep end (inclusive)")
    ap.add_argument("--threshold_step", type=float, default=0.01, help="Threshold sweep step")
    ap.add_argument("--out_dir", default=None, help="Directory to write CSV/TXT summaries and plots")
    ap.add_argument("--out_prefix", default=None, help="Optional output file prefix")
    ap.add_argument("--preprocess_root", default=None,
                    help="Root directory containing v20p28 humanized.npz outputs for whole-preprocess comparisons")
    ap.add_argument("--success_root", default=None, help="Optional success-result root for success-rate overlays")
    ap.add_argument("--plots_only", action="store_true", help="Skip rerun and regenerate plots from existing CSV files")
    ap.add_argument("--use_existing_csv", action="store_true", help="Backward-compatible alias for --plots_only")
    ap.add_argument("--demo_csv_path", default=None, help="Existing demo-level CSV path used with --plots_only")
    ap.add_argument("--task_csv_path", default=None, help="Existing per-task CSV path used with --plots_only")
    ap.add_argument("--sweep_csv_path", default=None, help="Existing threshold sweep CSV path used with --plots_only")
    ap.add_argument("--bin_sweep_csv_path", default=None, help="Existing bin-sweep CSV path used with --plots_only")
    ap.add_argument("--parallel_tasks", action="store_true", help="Process tasks in parallel")
    ap.add_argument("--num_workers", type=int, default=10, help="Maximum number of task workers")
    ap.add_argument("--min_bin_frames", type=int, default=1,
                    help="Minimum total bin frames required to draw a point in gated bin plots. This affects only gated plot visibility.")
    args = ap.parse_args()
    if args.use_existing_csv:
        args.plots_only = True
    if args.out_dir is None:
        args.out_dir = DEFAULT_OUT_DIR_TEMPLATE.format(suite=args.suite)
    if args.preprocess_root is None:
        default_preprocess_root = PREPROCESS_ROOT_TEMPLATE.format(suite=args.suite)
        if os.path.isdir(default_preprocess_root):
            args.preprocess_root = default_preprocess_root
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


def choose_demo_indices(args):
    if args.demo is not None:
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


def build_tcp_positions(model, data, tcp_id: int, joints: np.ndarray):
    tcp_positions = np.zeros((joints.shape[0], 3), dtype=np.float64)
    for t in range(joints.shape[0]):
        data.qpos[:] = 0.0
        data.qpos[:7] = joints[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()
    return tcp_positions


def build_tcp_pose_series(model, data, tcp_id: int, joints: np.ndarray):
    tcp_positions = np.zeros((joints.shape[0], 3), dtype=np.float64)
    tcp_rotations = np.zeros((joints.shape[0], 3, 3), dtype=np.float64)
    for t in range(joints.shape[0]):
        data.qpos[:] = 0.0
        data.qpos[:7] = joints[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()
        tcp_rotations[t] = data.xmat[tcp_id].reshape(3, 3).copy()
    return tcp_positions, tcp_rotations


def rotation_angle_deg(R1, R2):
    R_err = R1 @ R2.T
    trace = np.clip(R_err.trace(), -1.0, 3.0)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(angle))


def parse_success_file(path: str):
    success = False
    with open(path, "r") as f:
        for line in f:
            if line.startswith("task_success="):
                success = line.split("=", 1)[1].strip().lower() == "true"
    return 1.0 if success else 0.0


def build_success_lookup(success_root: str | None):
    lookup = {}
    if not success_root:
        return lookup
    for path in glob.glob(os.path.join(success_root, "**", "success_demo_*.txt"), recursive=True):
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
        if task_name is not None and demo_idx is not None:
            lookup[(task_name, demo_idx)] = parse_success_file(path)
    return lookup


def build_task_plans(args, hdf5s):
    demo_indices = choose_demo_indices(args)
    thresholds = build_thresholds(args.threshold_start, args.threshold_end, args.threshold_step)
    plans = []
    for hdf5_path in hdf5s:
        task_name = infer_task_name(hdf5_path)
        if demo_indices:
            plans.append({
                "suite": args.suite,
                "hdf5_path": hdf5_path,
                "task_name": task_name,
                "demo_indices": demo_indices,
                "critical_threshold": args.critical_threshold,
                "thresholds": thresholds,
                "preprocess_root": args.preprocess_root,
            })
    return plans


def build_thresholds(start: float, end: float, step: float):
    step = abs(float(step))
    if step <= 0.0:
        raise SystemExit("--threshold_step must be positive")
    direction = 1.0 if end >= start else -1.0
    thresholds = []
    current = float(start)
    while (direction > 0 and current <= end + 1e-12) or (direction < 0 and current >= end - 1e-12):
        thresholds.append(round(current, 10))
        current += direction * step
    return thresholds


def build_bin_specs(thresholds: list[float]):
    ordered = sorted(set(float(t) for t in thresholds))
    specs = []
    for index in range(1, len(ordered)):
        upper = ordered[index]
        lower = ordered[index - 1]
        specs.append({
            "threshold": float(upper),
            "bin_lower_threshold": float(lower),
            "bin_upper_threshold": float(upper),
            "bin_upper_inclusive": index == (len(ordered) - 1),
        })
    return specs


def output_prefix(args):
    return args.out_prefix or f"{args.suite}_p28_ori_activation"


def plot_output_dir(args, plot_variant: str):
    path = os.path.join(args.out_dir, "plots", plot_variant)
    os.makedirs(path, exist_ok=True)
    return path


def plot_output_path(args, filename: str, plot_variant: str):
    return os.path.join(plot_output_dir(args, plot_variant), filename)


def should_generate_gated_plots(args):
    return int(args.min_bin_frames) > 1


def apply_threshold_axis(ax, thresholds):
    if not thresholds:
        return
    tick_start = np.floor(min(thresholds) * 10.0) / 10.0
    tick_end = np.ceil(max(thresholds) * 10.0) / 10.0
    ticks = np.arange(tick_start, tick_end + 0.05, 0.1)
    min_threshold = min(thresholds)
    max_threshold = max(thresholds)
    span = max(max_threshold - min_threshold, 1e-6)
    right_padding = max(0.02, 0.03 * span)
    ax.set_xlim(min_threshold, max_threshold + right_padding)
    ax.set_xticks(np.round(ticks, 10))


def row_stage(row):
    return row.get("stage", "projector")


def stage_color(stage: str):
    return {
        "projector": "tab:orange",
        "preprocess": "tab:blue",
    }.get(stage, "tab:gray")


def build_preprocess_npz_path(preprocess_root: str | None, task_name: str, demo_idx: int):
    if not preprocess_root:
        return None
    return os.path.join(
        preprocess_root,
        f"{task_name}_demo",
        "humanized_demo",
        f"demo_{demo_idx:02d}",
        "humanized.npz",
    )


def load_preprocess_outputs(preprocess_root: str | None, task_name: str, demo_idx: int):
    npz_path = build_preprocess_npz_path(preprocess_root, task_name, demo_idx)
    if npz_path is None or not os.path.isfile(npz_path):
        raise SystemExit(
            f"Missing humanized.npz for task={task_name} demo={demo_idx:02d}. "
            f"Expected under preprocess_root={preprocess_root}"
        )
    with np.load(npz_path) as data:
        q_projector = np.asarray(data["joint_states_projector"], dtype=np.float32)
        q_preprocess = np.asarray(data["joint_states_human"], dtype=np.float32)
        approach_blend = np.asarray(data["approach_blend"], dtype=np.float64)
    return q_projector, q_preprocess, approach_blend


def filter_rows_for_variant(rows, plot_variant: str):
    allowed = set(PLOT_VARIANTS[plot_variant])
    return [row for row in rows if row_stage(row) in allowed]


def finite_xy(xs, ys):
    x_values = np.asarray(xs, dtype=np.float64)
    y_values = np.asarray(ys, dtype=np.float64)
    mask = np.isfinite(x_values) & np.isfinite(y_values)
    return x_values[mask], y_values[mask]


def grouped_task_stage_rows(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["task_name"]][row_stage(row)] = row
    return grouped


def resolve_demo_csv_path(args):
    if args.demo_csv_path:
        return args.demo_csv_path
    expected = os.path.join(args.out_dir, f"{output_prefix(args)}.csv")
    if os.path.isfile(expected):
        return expected
    candidates = sorted(
        path for path in glob.glob(os.path.join(args.out_dir, "*.csv"))
        if not path.endswith("_per_task.csv")
        and not path.endswith("_threshold_sweep.csv")
        and not path.endswith("_threshold_sweep_per_task.csv")
        and not path.endswith("_bin_sweep.csv")
        and not path.endswith("_bin_sweep_per_task.csv")
    )
    if not candidates:
        raise SystemExit(
            f"No per-demo CSV found in out_dir={args.out_dir}. Provide --demo_csv_path or rerun without --plots_only."
        )
    if len(candidates) > 1:
        raise SystemExit("Multiple per-demo CSV files found. Provide --demo_csv_path or a narrower --out_prefix.")
    return candidates[0]


def resolve_task_csv_path(args):
    if args.task_csv_path:
        return args.task_csv_path
    expected = os.path.join(args.out_dir, f"{output_prefix(args)}_per_task.csv")
    if os.path.isfile(expected):
        return expected
    candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_per_task.csv")))
    if not candidates:
        raise SystemExit(
            f"No per-task CSV found in out_dir={args.out_dir}. Provide --task_csv_path or rerun without --plots_only."
        )
    if len(candidates) > 1:
        raise SystemExit("Multiple per-task CSV files found. Provide --task_csv_path or a narrower --out_prefix.")
    return candidates[0]


def resolve_sweep_csv_path(args):
    if args.sweep_csv_path:
        return args.sweep_csv_path
    expected = os.path.join(args.out_dir, f"{output_prefix(args)}_threshold_sweep.csv")
    if os.path.isfile(expected):
        return expected
    candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_threshold_sweep.csv")))
    if not candidates:
        raise SystemExit(
            f"No threshold sweep CSV found in out_dir={args.out_dir}. Provide --sweep_csv_path or rerun without --plots_only."
        )
    if len(candidates) > 1:
        raise SystemExit("Multiple threshold sweep CSV files found. Provide --sweep_csv_path or a narrower --out_prefix.")
    return candidates[0]


def resolve_bin_sweep_csv_path(args):
    if args.bin_sweep_csv_path:
        return args.bin_sweep_csv_path
    expected = os.path.join(args.out_dir, f"{output_prefix(args)}_bin_sweep.csv")
    if os.path.isfile(expected):
        return expected
    candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_bin_sweep.csv")))
    if not candidates:
        return None
    if len(candidates) > 1:
        raise SystemExit("Multiple bin sweep CSV files found. Provide --bin_sweep_csv_path or a narrower --out_prefix.")
    return candidates[0]


def parse_csv_value(value: str):
    text = value.strip()
    if text == "":
        return text
    lower = text.lower()
    if lower == "nan":
        return float("nan")
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_csv_rows(path: str):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        return [{key: parse_csv_value(value) for key, value in row.items()} for row in reader]


def write_plots_from_existing_csv(args):
    task_rows = load_csv_rows(resolve_task_csv_path(args))
    sweep_rows = load_csv_rows(resolve_sweep_csv_path(args))
    bin_sweep_csv_path = resolve_bin_sweep_csv_path(args)
    bin_rows = load_csv_rows(bin_sweep_csv_path) if bin_sweep_csv_path else []

    plot_paths = write_plots(task_rows, args)
    plot_paths.extend(write_sweep_plots(build_sweep_summary_rows(sweep_rows), args))
    if bin_rows:
        plot_paths.extend(write_bin_plots(build_bin_summary_rows(bin_rows), args))
    return plot_paths


def build_stage_metrics(stage, q_demo, demo_positions, demo_rotations, projected_joints, active, ori_tol_deg,
                        approach_blend, critical_threshold, thresholds, model, data, tcp_id):
    projected_positions, projected_rotations = build_tcp_pose_series(model, data, tcp_id, projected_joints)
    pos_err_mm = np.linalg.norm(demo_positions - projected_positions, axis=1) * 1000.0
    ori_err_deg = np.array([
        rotation_angle_deg(demo_rotations[t], projected_rotations[t])
        for t in range(q_demo.shape[0])
    ], dtype=np.float64)
    ori_excess_deg = np.maximum(ori_err_deg - ori_tol_deg, 0.0)
    ori_excess_pct_of_tol = np.zeros_like(ori_err_deg, dtype=np.float64)
    valid_tol_mask = ori_tol_deg > ZERO_TOL_EPS_DEG
    ori_excess_pct_of_tol[valid_tol_mask] = 100.0 * ori_excess_deg[valid_tol_mask] / ori_tol_deg[valid_tol_mask]
    zero_tol_violation_mask = np.logical_and(~valid_tol_mask, ori_excess_deg > ZERO_TOL_EPS_DEG)
    ori_excess_pct_of_tol[zero_tol_violation_mask] = np.inf
    ori_excess_pct_of_tol_capped = np.minimum(ori_excess_pct_of_tol, CURRENT_TOL_EXCESS_PCT_CAP)
    ori_excess_pct_of_max_tol = 100.0 * ori_excess_deg / ORI_TOL_MAX_DEG
    crit_mask = approach_blend >= critical_threshold
    violation = ori_err_deg > (ori_tol_deg + 1e-6)

    sweep_rows = []
    for threshold in thresholds:
        mask = approach_blend >= threshold
        sweep_rows.append({
            "stage": stage,
            "threshold": float(threshold),
            "n_critical": int(np.sum(mask)),
            "pos_critical_mean_mm": float(np.mean(pos_err_mm[mask])) if mask.any() else 0.0,
            "active_ratio_critical": float(np.mean(active[mask])) if mask.any() else 0.0,
            "violation_ratio_critical": float(np.mean(violation[mask])) if mask.any() else 0.0,
            "ori_excess_critical_mean_deg": float(np.mean(ori_excess_deg[mask])) if mask.any() else 0.0,
            "ori_excess_violating_mean_deg": float(np.mean(ori_excess_deg[np.logical_and(mask, violation)])) if np.logical_and(mask, violation).any() else 0.0,
            "ori_excess_pct_of_max_tol_critical_mean": float(np.mean(ori_excess_pct_of_max_tol[mask])) if mask.any() else 0.0,
            "ori_excess_pct_of_tol_critical_mean": float(np.mean(ori_excess_pct_of_tol_capped[mask])) if mask.any() else 0.0,
            "zero_tol_violation_ratio_critical": float(np.mean(zero_tol_violation_mask[mask])) if mask.any() else 0.0,
            "ori_err_critical_mean_deg": float(np.mean(ori_err_deg[mask])) if mask.any() else 0.0,
            "ori_tol_critical_mean_deg": float(np.mean(ori_tol_deg[mask])) if mask.any() else 0.0,
        })

    bin_rows = []
    for spec in build_bin_specs(thresholds):
        if spec["bin_upper_inclusive"]:
            mask = np.logical_and(approach_blend >= spec["bin_lower_threshold"], approach_blend <= spec["bin_upper_threshold"])
        else:
            mask = np.logical_and(approach_blend >= spec["bin_lower_threshold"], approach_blend < spec["bin_upper_threshold"])
        bin_rows.append({
            "stage": stage,
            "threshold": float(spec["threshold"]),
            "bin_lower_threshold": float(spec["bin_lower_threshold"]),
            "bin_upper_threshold": float(spec["bin_upper_threshold"]),
            "n_bin": int(np.sum(mask)),
            "bin_frame_ratio": float(np.mean(mask)),
            "pos_bin_mean_mm": float(np.mean(pos_err_mm[mask])) if mask.any() else float("nan"),
            "active_ratio_bin": float(np.mean(active[mask])) if mask.any() else float("nan"),
            "violation_ratio_bin": float(np.mean(violation[mask])) if mask.any() else float("nan"),
            "ori_excess_bin_mean_deg": float(np.mean(ori_excess_deg[mask])) if mask.any() else float("nan"),
        })

    crit_indices = np.flatnonzero(crit_mask)
    active_indices = np.flatnonzero(active > 0.5)
    first_critical_idx = int(crit_indices[0]) if crit_indices.size else -1
    first_active_idx = int(active_indices[0]) if active_indices.size else -1
    activation_delay = first_active_idx - first_critical_idx if first_active_idx >= 0 and first_critical_idx >= 0 else -1

    row = {
        "stage": stage,
        "stage_label": STAGE_LABELS.get(stage, stage),
        "n_frames": int(q_demo.shape[0]),
        "n_critical": int(np.sum(crit_mask)),
        "pos_all_mean_mm": float(np.mean(pos_err_mm)),
        "pos_critical_mean_mm": float(np.mean(pos_err_mm[crit_mask])) if crit_mask.any() else 0.0,
        "active_ratio_all": float(np.mean(active)),
        "active_ratio_critical": float(np.mean(active[crit_mask])) if crit_mask.any() else 0.0,
        "violation_ratio_all": float(np.mean(violation)),
        "violation_ratio_critical": float(np.mean(violation[crit_mask])) if crit_mask.any() else 0.0,
        "ori_excess_mean_deg": float(np.mean(ori_excess_deg)),
        "ori_excess_critical_mean_deg": float(np.mean(ori_excess_deg[crit_mask])) if crit_mask.any() else 0.0,
        "ori_excess_violating_mean_deg": float(np.mean(ori_excess_deg[violation])) if violation.any() else 0.0,
        "ori_excess_pct_of_max_tol_mean": float(np.mean(ori_excess_pct_of_max_tol)),
        "ori_excess_pct_of_max_tol_critical_mean": float(np.mean(ori_excess_pct_of_max_tol[crit_mask])) if crit_mask.any() else 0.0,
        "ori_excess_pct_of_tol_mean": float(np.mean(ori_excess_pct_of_tol_capped)),
        "ori_excess_pct_of_tol_critical_mean": float(np.mean(ori_excess_pct_of_tol_capped[crit_mask])) if crit_mask.any() else 0.0,
        "zero_tol_violation_ratio_all": float(np.mean(zero_tol_violation_mask)),
        "zero_tol_violation_ratio_critical": float(np.mean(zero_tol_violation_mask[crit_mask])) if crit_mask.any() else 0.0,
        "ori_err_mean_deg": float(np.mean(ori_err_deg)),
        "ori_err_critical_mean_deg": float(np.mean(ori_err_deg[crit_mask])) if crit_mask.any() else 0.0,
        "ori_tol_mean_deg": float(np.mean(ori_tol_deg)),
        "ori_tol_critical_mean_deg": float(np.mean(ori_tol_deg[crit_mask])) if crit_mask.any() else 0.0,
        "first_critical_idx": first_critical_idx,
        "first_active_idx": first_active_idx,
        "activation_delay_from_critical": activation_delay,
    }
    return row, sweep_rows, bin_rows


def analyze_demo(projector, model, data, q_demo, gripper_cmds, sim_states, critical_threshold, thresholds,
                 preprocess_root, task_name, demo_idx):
    demo_positions, demo_rotations = build_tcp_pose_series(model, data, projector.tcp_id, q_demo)
    q_projector, q_preprocess, approach_blend = load_preprocess_outputs(preprocess_root, task_name, demo_idx)
    active = []
    ori_tol_deg = []
    for t in range(q_demo.shape[0]):
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        qpos_new, dbg = projector.project((model, data), qpos_in=q_demo[t], return_debug=True, approach_blend=float(approach_blend[t]))
        _ = qpos_new
        active.append(1.0 if dbg.get("ori_task_active", False) else 0.0)
        ori_tol_deg.append(float(dbg.get("ori_tol_deg", 0.0)))

    active = np.asarray(active, dtype=np.float64)
    ori_tol_deg = np.asarray(ori_tol_deg, dtype=np.float64)
    rows = []
    sweep_rows = []
    bin_rows = []
    for stage, q_stage in (("projector", q_projector), ("preprocess", q_preprocess)):
        row, stage_sweep_rows, stage_bin_rows = build_stage_metrics(
            stage,
            q_demo,
            demo_positions,
            demo_rotations,
            q_stage,
            active,
            ori_tol_deg,
            approach_blend,
            critical_threshold,
            thresholds,
            model,
            data,
            projector.tcp_id,
        )
        rows.append(row)
        sweep_rows.extend(stage_sweep_rows)
        bin_rows.extend(stage_bin_rows)

    return {
        "rows": rows,
        "sweep_rows": sweep_rows,
        "bin_rows": bin_rows,
    }


def analyze_task_plan(plan):
    benchmark = get_benchmark(plan["suite"])()
    task_names = benchmark.get_task_names()
    task_name = plan["task_name"]
    task_idx = task_names.index(task_name)
    bddl_path = benchmark.get_task_bddl_file_path(task_idx)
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
    try:
        sim = env.sim
        model, data = pp19.unwrap_mujoco(sim)
        Projector = pp19.load_projector_class(28)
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

        rows = []
        sweep_rows = []
        bin_rows = []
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
                q_demo,
                gripper_cmds,
                sim_states,
                plan["critical_threshold"],
                plan["thresholds"],
                plan["preprocess_root"],
                task_name,
                demo_idx,
            )
            for stage_row in stats["rows"]:
                row = {
                    "task_name": task_name,
                    "demo_idx": demo_idx,
                    **stage_row,
                }
                rows.append(row)
            for sweep_row in stats["sweep_rows"]:
                sweep_rows.append({
                    "task_name": task_name,
                    "demo_idx": demo_idx,
                    **sweep_row,
                })
            for bin_row in stats["bin_rows"]:
                bin_rows.append({
                    "task_name": task_name,
                    "demo_idx": demo_idx,
                    **bin_row,
                })
            final_row = next((row for row in stats["rows"] if row_stage(row) == "projector"), stats["rows"][0])
            logs.append(
                f"  demo_{demo_idx:02d}: active_crit={final_row['active_ratio_critical']:.3f} "
                f"viol_crit={final_row['violation_ratio_critical']:.3f} delay={final_row['activation_delay_from_critical']}"
            )
        print(f"[Done][Task] {task_name} demos={total_demos}", flush=True)
        return rows, sweep_rows, bin_rows, logs
    finally:
        env.close()


def build_task_rows(rows, success_lookup):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row_stage(row), row["task_name"])].append(row)

    task_rows = []
    for (stage, task_name), items in sorted(grouped.items()):
        success_vals = [success_lookup[(task_name, row["demo_idx"])] for row in items if (task_name, row["demo_idx"]) in success_lookup]
        task_rows.append({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "task_name": task_name,
            "n_demos": len(items),
            "pos_all_mean_mm": float(np.mean([r["pos_all_mean_mm"] for r in items])),
            "pos_critical_mean_mm": float(np.mean([r["pos_critical_mean_mm"] for r in items])),
            "active_ratio_all": float(np.mean([r["active_ratio_all"] for r in items])),
            "active_ratio_critical": float(np.mean([r["active_ratio_critical"] for r in items])),
            "violation_ratio_all": float(np.mean([r["violation_ratio_all"] for r in items])),
            "violation_ratio_critical": float(np.mean([r["violation_ratio_critical"] for r in items])),
            "ori_excess_mean_deg": float(np.mean([r["ori_excess_mean_deg"] for r in items])),
            "ori_excess_critical_mean_deg": float(np.mean([r["ori_excess_critical_mean_deg"] for r in items])),
            "ori_excess_violating_mean_deg": float(np.mean([r["ori_excess_violating_mean_deg"] for r in items])),
            "ori_excess_pct_of_max_tol_mean": float(np.mean([r["ori_excess_pct_of_max_tol_mean"] for r in items])),
            "ori_excess_pct_of_max_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_max_tol_critical_mean"] for r in items])),
            "zero_tol_violation_ratio_all": float(np.mean([r["zero_tol_violation_ratio_all"] for r in items])),
            "zero_tol_violation_ratio_critical": float(np.mean([r["zero_tol_violation_ratio_critical"] for r in items])),
            "ori_err_critical_mean_deg": float(np.mean([r["ori_err_critical_mean_deg"] for r in items])),
            "ori_tol_critical_mean_deg": float(np.mean([r["ori_tol_critical_mean_deg"] for r in items])),
            "ori_excess_pct_of_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_tol_critical_mean"] for r in items])),
            "activation_delay_from_critical": float(np.mean([r["activation_delay_from_critical"] for r in items if r["activation_delay_from_critical"] >= 0])) if any(r["activation_delay_from_critical"] >= 0 for r in items) else -1.0,
            "success_rate": float(np.mean(success_vals)) if success_vals else np.nan,
        })
    return task_rows


def weighted_mean_from_rows(rows, value_key: str, weight_key: str):
    values = []
    weights = []
    for row in rows:
        value = float(row.get(value_key, float("nan")))
        weight = float(row.get(weight_key, 0.0))
        if not np.isfinite(value) or weight <= 0.0:
            continue
        values.append(value)
        weights.append(weight)
    if not weights:
        return float("nan")
    return float(np.average(np.asarray(values, dtype=np.float64), weights=np.asarray(weights, dtype=np.float64)))


def build_sweep_task_rows(sweep_rows):
    grouped = defaultdict(list)
    for row in sweep_rows:
        grouped[(row_stage(row), row["threshold"], row["task_name"])].append(row)

    task_rows = []
    for (stage, threshold, task_name), items in sorted(grouped.items()):
        task_rows.append({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "threshold": float(threshold),
            "task_name": task_name,
            "n_demos": len(items),
            "pos_critical_mean_mm": float(np.mean([r["pos_critical_mean_mm"] for r in items])),
            "active_ratio_critical": float(np.mean([r["active_ratio_critical"] for r in items])),
            "violation_ratio_critical": float(np.mean([r["violation_ratio_critical"] for r in items])),
            "ori_excess_critical_mean_deg": float(np.mean([r["ori_excess_critical_mean_deg"] for r in items])),
            "ori_excess_violating_mean_deg": float(np.mean([r["ori_excess_violating_mean_deg"] for r in items])),
            "ori_excess_pct_of_max_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_max_tol_critical_mean"] for r in items])),
            "ori_excess_pct_of_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_tol_critical_mean"] for r in items])),
            "zero_tol_violation_ratio_critical": float(np.mean([r["zero_tol_violation_ratio_critical"] for r in items])),
            "ori_err_critical_mean_deg": float(np.mean([r["ori_err_critical_mean_deg"] for r in items])),
            "ori_tol_critical_mean_deg": float(np.mean([r["ori_tol_critical_mean_deg"] for r in items])),
        })
    return task_rows


def build_sweep_summary_rows(sweep_rows):
    grouped = defaultdict(list)
    for row in sweep_rows:
        grouped[(row_stage(row), row["threshold"])].append(row)

    summary_rows = []
    for (stage, threshold), items in sorted(grouped.items()):
        summary_rows.append({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "threshold": float(threshold),
            "n_demos": len(items),
            "total_critical_frames": int(np.sum([r["n_critical"] for r in items])),
            "pos_critical_mean_mm": float(np.mean([r["pos_critical_mean_mm"] for r in items])),
            "frame_weighted_pos_critical_mean_mm": weighted_mean_from_rows(items, "pos_critical_mean_mm", "n_critical"),
            "active_ratio_critical": float(np.mean([r["active_ratio_critical"] for r in items])),
            "frame_weighted_active_ratio_critical": weighted_mean_from_rows(items, "active_ratio_critical", "n_critical"),
            "violation_ratio_critical": float(np.mean([r["violation_ratio_critical"] for r in items])),
            "frame_weighted_violation_ratio_critical": weighted_mean_from_rows(items, "violation_ratio_critical", "n_critical"),
            "ori_excess_critical_mean_deg": float(np.mean([r["ori_excess_critical_mean_deg"] for r in items])),
            "frame_weighted_ori_excess_critical_mean_deg": weighted_mean_from_rows(items, "ori_excess_critical_mean_deg", "n_critical"),
            "ori_excess_violating_mean_deg": float(np.mean([r["ori_excess_violating_mean_deg"] for r in items])),
            "ori_excess_pct_of_max_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_max_tol_critical_mean"] for r in items])),
            "ori_excess_pct_of_tol_critical_mean": float(np.mean([r["ori_excess_pct_of_tol_critical_mean"] for r in items])),
            "zero_tol_violation_ratio_critical": float(np.mean([r["zero_tol_violation_ratio_critical"] for r in items])),
            "ori_err_critical_mean_deg": float(np.mean([r["ori_err_critical_mean_deg"] for r in items])),
            "ori_tol_critical_mean_deg": float(np.mean([r["ori_tol_critical_mean_deg"] for r in items])),
        })
    return summary_rows


def build_bin_task_rows(bin_rows):
    grouped = defaultdict(list)
    for row in bin_rows:
        grouped[(row_stage(row), row["threshold"], row["task_name"])].append(row)

    task_rows = []
    for (stage, threshold, task_name), items in sorted(grouped.items()):
        valid_items = [row for row in items if row["n_bin"] > 0]
        total_frames = int(np.sum([row["n_bin"] for row in items]))
        task_rows.append({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "threshold": float(threshold),
            "task_name": task_name,
            "n_demos": len(items),
            "n_demos_with_bin": len(valid_items),
            "bin_lower_threshold": float(items[0]["bin_lower_threshold"]),
            "bin_upper_threshold": float(items[0]["bin_upper_threshold"]),
            "total_bin_frames": total_frames,
            "frame_ratio_global": float(np.mean([row["bin_frame_ratio"] for row in items])),
            "pos_bin_mean_mm": float(np.mean([row["pos_bin_mean_mm"] for row in valid_items])) if valid_items else float("nan"),
            "active_ratio_bin": float(np.mean([row["active_ratio_bin"] for row in valid_items])) if valid_items else float("nan"),
            "violation_ratio_bin": float(np.mean([row["violation_ratio_bin"] for row in valid_items])) if valid_items else float("nan"),
            "ori_excess_bin_mean_deg": float(np.mean([row["ori_excess_bin_mean_deg"] for row in valid_items])) if valid_items else float("nan"),
        })
    return task_rows


def build_bin_summary_rows(bin_rows):
    grouped = defaultdict(list)
    for row in bin_rows:
        grouped[(row_stage(row), row["threshold"])].append(row)

    summary_rows = []
    for (stage, threshold), items in sorted(grouped.items()):
        valid_items = [row for row in items if row["n_bin"] > 0]
        total_frames = int(np.sum([row["n_bin"] for row in items]))
        summary_rows.append({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "threshold": float(threshold),
            "n_demos": len(items),
            "n_demos_with_bin": len(valid_items),
            "bin_lower_threshold": float(items[0]["bin_lower_threshold"]),
            "bin_upper_threshold": float(items[0]["bin_upper_threshold"]),
            "total_bin_frames": total_frames,
            "frame_ratio_global": float(np.mean([row["bin_frame_ratio"] for row in items])),
            "pos_bin_mean_mm": float(np.mean([row["pos_bin_mean_mm"] for row in valid_items])) if valid_items else float("nan"),
            "frame_weighted_pos_bin_mean_mm": weighted_mean_from_rows(valid_items, "pos_bin_mean_mm", "n_bin"),
            "active_ratio_bin": float(np.mean([row["active_ratio_bin"] for row in valid_items])) if valid_items else float("nan"),
            "frame_weighted_active_ratio_bin": weighted_mean_from_rows(valid_items, "active_ratio_bin", "n_bin"),
            "violation_ratio_bin": float(np.mean([row["violation_ratio_bin"] for row in valid_items])) if valid_items else float("nan"),
            "frame_weighted_violation_ratio_bin": weighted_mean_from_rows(valid_items, "violation_ratio_bin", "n_bin"),
            "ori_excess_bin_mean_deg": float(np.mean([row["ori_excess_bin_mean_deg"] for row in valid_items])) if valid_items else float("nan"),
            "frame_weighted_ori_excess_bin_mean_deg": weighted_mean_from_rows(valid_items, "ori_excess_bin_mean_deg", "n_bin"),
        })
    return summary_rows


def short_task_name(task_name: str, max_len: int = 18) -> str:
    return task_name if len(task_name) <= max_len else task_name[:max_len - 3] + "..."


def write_plots(task_rows, args):
    if plt is None or not task_rows:
        return []
    plot_paths = []
    for plot_variant, stages in PLOT_VARIANTS.items():
        variant_rows = filter_rows_for_variant(task_rows, plot_variant)
        if not variant_rows:
            continue
        task_map = grouped_task_stage_rows(variant_rows)
        task_names = sorted(task_map.keys())
        labels = [short_task_name(task_name, 14) for task_name in task_names]
        x = np.arange(len(task_names))
        width = 0.38 if len(stages) > 1 else 0.75

        fig, axes = plt.subplots(2, 1, figsize=(max(10, len(task_names) * 1.1), 9), sharex=True)
        for index, stage in enumerate(stages):
            stage_rows = [task_map[task_name].get(stage) for task_name in task_names]
            offset = (index - (len(stages) - 1) / 2.0) * width
            axes[0].bar(
                x + offset,
                [row["active_ratio_critical"] if row is not None else np.nan for row in stage_rows],
                width=width,
                color=stage_color(stage),
                alpha=0.85,
                label=STAGE_LABELS.get(stage, stage),
            )
            axes[1].bar(
                x + offset,
                [row["violation_ratio_critical"] if row is not None else np.nan for row in stage_rows],
                width=width,
                color=stage_color(stage),
                alpha=0.85,
                label=STAGE_LABELS.get(stage, stage),
            )
        axes[0].set_ylabel("ratio")
        axes[0].set_title("Activation")
        axes[0].grid(True, axis="y", alpha=0.25)
        axes[1].set_ylabel("ratio")
        axes[1].set_title("Violation")
        axes[1].grid(True, axis="y", alpha=0.25)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=45, ha="right")
        if len(stages) > 1:
            axes[0].legend()
        fig.tight_layout()
        path = plot_output_path(args, "activation_violation_per_task.png", plot_variant)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

        for filename, key, title, ylabel in (
            ("position_error_per_task.png", "pos_critical_mean_mm", "Position Error", "mm"),
            ("orientation_excess_per_task.png", "ori_excess_critical_mean_deg", "Orientation Excess", "deg"),
        ):
            fig, ax = plt.subplots(figsize=(max(10, len(task_names) * 1.1), 4.5))
            for index, stage in enumerate(stages):
                stage_rows = [task_map[task_name].get(stage) for task_name in task_names]
                offset = (index - (len(stages) - 1) / 2.0) * width
                ax.bar(
                    x + offset,
                    [row[key] if row is not None else np.nan for row in stage_rows],
                    width=width,
                    color=stage_color(stage),
                    alpha=0.85,
                    label=STAGE_LABELS.get(stage, stage),
                )
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, axis="y", alpha=0.25)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            if len(stages) > 1:
                ax.legend()
            fig.tight_layout()
            path = plot_output_path(args, filename, plot_variant)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

        valid_rows = [row for row in variant_rows if not np.isnan(row["success_rate"])]
        if valid_rows:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            if len(stages) > 1:
                for stage in stages:
                    stage_valid_rows = [row for row in valid_rows if row_stage(row) == stage]
                    if not stage_valid_rows:
                        continue
                    axes[0].scatter(
                        [row["active_ratio_critical"] for row in stage_valid_rows],
                        [row["success_rate"] for row in stage_valid_rows],
                        color=stage_color(stage),
                        alpha=0.8,
                        label=STAGE_LABELS.get(stage, stage),
                    )
                    axes[1].scatter(
                        [row["violation_ratio_critical"] for row in stage_valid_rows],
                        [row["success_rate"] for row in stage_valid_rows],
                        color=stage_color(stage),
                        alpha=0.8,
                        label=STAGE_LABELS.get(stage, stage),
                    )
                axes[0].legend()
            else:
                stage = stages[0]
                axes[0].scatter([row["active_ratio_critical"] for row in valid_rows], [row["success_rate"] for row in valid_rows], color=stage_color(stage), alpha=0.8)
                axes[1].scatter([row["violation_ratio_critical"] for row in valid_rows], [row["success_rate"] for row in valid_rows], color=stage_color(stage), alpha=0.8)
            axes[0].set_xlabel("ratio")
            axes[0].set_ylabel("success rate")
            axes[0].set_title("Success vs Activation")
            axes[0].grid(True, alpha=0.25)
            axes[1].set_xlabel("ratio")
            axes[1].set_ylabel("success rate")
            axes[1].set_title("Success vs Violation")
            axes[1].grid(True, alpha=0.25)
            fig.tight_layout()
            path = plot_output_path(args, "success_scatter.png", plot_variant)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)
    return plot_paths


def write_sweep_plots(sweep_summary_rows, args):
    if plt is None or not sweep_summary_rows:
        return []
    plot_paths = []

    plot_specs = [
        ("activation_ratio", "active_ratio_critical", "frame_weighted_active_ratio_critical", "ratio", "Activation Ratio"),
        ("violation_ratio", "violation_ratio_critical", "frame_weighted_violation_ratio_critical", "ratio", "Violation Ratio"),
        ("orientation_excess", "ori_excess_critical_mean_deg", "frame_weighted_ori_excess_critical_mean_deg", "deg", "Orientation Excess"),
        ("position_error", "pos_critical_mean_mm", "frame_weighted_pos_critical_mean_mm", "mm", "Position Error"),
    ]
    for stem, equal_key, weighted_key, ylabel, title in plot_specs:
        for weighting_name, key in (("equal_demo", equal_key), ("frame_weighted", weighted_key)):
            for plot_variant, stages in PLOT_VARIANTS.items():
                variant_rows = filter_rows_for_variant(sweep_summary_rows, plot_variant)
                if not variant_rows:
                    continue
                fig, ax = plt.subplots(figsize=(7, 5))
                thresholds_for_axis = []
                for stage in stages:
                    stage_rows = sorted([row for row in variant_rows if row_stage(row) == stage], key=lambda row: row["threshold"])
                    if not stage_rows:
                        continue
                    thresholds = [row["threshold"] for row in stage_rows]
                    thresholds_for_axis.extend(thresholds)
                    plot_x, plot_y = finite_xy(thresholds, [row[key] for row in stage_rows])
                    if plot_x.size == 0:
                        continue
                    ax.plot(
                        plot_x,
                        plot_y,
                        marker="o",
                        markersize=3.0,
                        color=stage_color(stage),
                        label=STAGE_LABELS.get(stage, stage),
                    )
                ax.set_xlabel("Threshold")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{title} ({weighting_name.replace('_', '-')})")
                apply_threshold_axis(ax, thresholds_for_axis)
                ax.grid(True, alpha=0.25)
                if len(stages) > 1:
                    ax.legend()
                fig.tight_layout()
                path = plot_output_path(args, f"{stem}_{weighting_name}_threshold_sweep.png", plot_variant)
                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                plot_paths.append(path)

    return plot_paths


def gated_bin_series(rows, key, min_bin_frames):
    values = []
    for row in rows:
        if int(row.get("total_bin_frames", 0)) < min_bin_frames:
            values.append(float("nan"))
        else:
            values.append(float(row.get(key, float("nan"))))
    return values


def write_bin_plots(bin_summary_rows, args):
    if plt is None or not bin_summary_rows:
        return []

    min_bin_frames = max(1, int(args.min_bin_frames))
    plot_paths = []

    plot_specs = [
        ("activation_ratio", "active_ratio_bin", "frame_weighted_active_ratio_bin", "ratio", "Activation Ratio"),
        ("violation_ratio", "violation_ratio_bin", "frame_weighted_violation_ratio_bin", "ratio", "Violation Ratio"),
        ("orientation_excess", "ori_excess_bin_mean_deg", "frame_weighted_ori_excess_bin_mean_deg", "deg", "Orientation Excess"),
        ("position_error", "pos_bin_mean_mm", "frame_weighted_pos_bin_mean_mm", "mm", "Position Error"),
    ]
    for stem, equal_key, weighted_key, ylabel, title in plot_specs:
        for weighting_name, key in (("equal_demo", equal_key), ("frame_weighted", weighted_key)):
            for plot_variant, stages in PLOT_VARIANTS.items():
                variant_rows = filter_rows_for_variant(bin_summary_rows, plot_variant)
                if not variant_rows:
                    continue
                fig, ax = plt.subplots(figsize=(7, 5))
                thresholds_for_axis = []
                for stage in stages:
                    stage_rows = sorted([row for row in variant_rows if row_stage(row) == stage], key=lambda row: row["threshold"])
                    if not stage_rows:
                        continue
                    thresholds = [row["threshold"] for row in stage_rows]
                    thresholds_for_axis.extend(thresholds)
                    plot_x, plot_y = finite_xy(thresholds, [row[key] for row in stage_rows])
                    if plot_x.size == 0:
                        continue
                    ax.plot(
                        plot_x,
                        plot_y,
                        marker="o",
                        markersize=3.0,
                        color=stage_color(stage),
                        label=STAGE_LABELS.get(stage, stage),
                    )
                ax.set_xlabel("Threshold")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{title} ({weighting_name.replace('_', '-')})")
                apply_threshold_axis(ax, thresholds_for_axis)
                ax.grid(True, alpha=0.25)
                if len(stages) > 1:
                    ax.legend()
                fig.tight_layout()
                path = plot_output_path(args, f"{stem}_{weighting_name}_bin_sweep.png", plot_variant)
                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                plot_paths.append(path)

    for plot_variant, stages in PLOT_VARIANTS.items():
        variant_rows = filter_rows_for_variant(bin_summary_rows, plot_variant)
        if not variant_rows:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        thresholds_for_axis = []
        for stage in stages:
            stage_rows = sorted([row for row in variant_rows if row_stage(row) == stage], key=lambda row: row["threshold"])
            if not stage_rows:
                continue
            thresholds = [row["threshold"] for row in stage_rows]
            thresholds_for_axis.extend(thresholds)
            plot_x, plot_y = finite_xy(thresholds, [row["total_bin_frames"] for row in stage_rows])
            if plot_x.size == 0:
                continue
            ax.plot(
                plot_x,
                plot_y,
                marker="o",
                markersize=3.0,
                color=stage_color(stage),
                label=STAGE_LABELS.get(stage, stage),
            )
        ax.set_xlabel("Threshold")
        ax.set_ylabel("count")
        ax.set_title("Frame Count")
        apply_threshold_axis(ax, thresholds_for_axis)
        ax.grid(True, alpha=0.25)
        if len(stages) > 1:
            ax.legend()
        fig.tight_layout()
        path = plot_output_path(args, "frame_count_bin_sweep.png", plot_variant)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    if should_generate_gated_plots(args):
        for stem, equal_key, weighted_key, ylabel, title in plot_specs:
            for weighting_name, key in (("equal_demo", equal_key), ("frame_weighted", weighted_key)):
                for plot_variant, stages in PLOT_VARIANTS.items():
                    variant_rows = filter_rows_for_variant(bin_summary_rows, plot_variant)
                    if not variant_rows:
                        continue
                    fig, ax = plt.subplots(figsize=(7, 5))
                    thresholds_for_axis = []
                    for stage in stages:
                        stage_rows = sorted([row for row in variant_rows if row_stage(row) == stage], key=lambda row: row["threshold"])
                        if not stage_rows:
                            continue
                        thresholds = [row["threshold"] for row in stage_rows]
                        thresholds_for_axis.extend(thresholds)
                        plot_x, plot_y = finite_xy(thresholds, gated_bin_series(stage_rows, key, min_bin_frames))
                        if plot_x.size == 0:
                            continue
                        ax.plot(
                            plot_x,
                            plot_y,
                            marker="o",
                            markersize=3.0,
                            color=stage_color(stage),
                            label=STAGE_LABELS.get(stage, stage),
                        )
                    ax.set_xlabel("Threshold")
                    ax.set_ylabel(ylabel)
                    ax.set_title(f"{title} ({weighting_name.replace('_', '-')}, >= {min_bin_frames} frames)")
                    apply_threshold_axis(ax, thresholds_for_axis)
                    ax.grid(True, alpha=0.25)
                    if len(stages) > 1:
                        ax.legend()
                    fig.tight_layout()
                    path = plot_output_path(args, f"{stem}_{weighting_name}_gated_bin_sweep.png", plot_variant)
                    fig.savefig(path, dpi=150, bbox_inches="tight")
                    plt.close(fig)
                    plot_paths.append(path)

    return plot_paths


def write_outputs(rows, task_rows, sweep_rows, bin_rows, args):
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = output_prefix(args)
    demo_csv = os.path.join(args.out_dir, f"{prefix}.csv")
    task_csv = os.path.join(args.out_dir, f"{prefix}_per_task.csv")
    sweep_demo_csv = os.path.join(args.out_dir, f"{prefix}_threshold_sweep.csv")
    sweep_task_csv = os.path.join(args.out_dir, f"{prefix}_threshold_sweep_per_task.csv")
    bin_demo_csv = os.path.join(args.out_dir, f"{prefix}_bin_sweep.csv")
    bin_task_csv = os.path.join(args.out_dir, f"{prefix}_bin_sweep_per_task.csv")
    txt_path = os.path.join(args.out_dir, f"{prefix}_summary.txt")
    sweep_txt = os.path.join(args.out_dir, f"{prefix}_threshold_sweep_summary.txt")
    bin_txt = os.path.join(args.out_dir, f"{prefix}_bin_sweep_summary.txt")
    sweep_task_rows = build_sweep_task_rows(sweep_rows)
    sweep_summary_rows = build_sweep_summary_rows(sweep_rows)
    bin_task_rows = build_bin_task_rows(bin_rows)
    bin_summary_rows = build_bin_summary_rows(bin_rows)

    with open(demo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(task_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(task_rows)

    with open(sweep_demo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    with open(sweep_task_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_task_rows)

    if bin_rows:
        with open(bin_demo_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(bin_rows[0].keys()))
            writer.writeheader()
            writer.writerows(bin_rows)

    if bin_task_rows:
        with open(bin_task_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(bin_task_rows[0].keys()))
            writer.writeheader()
            writer.writerows(bin_task_rows)

    with open(txt_path, "w") as f:
        f.write("# Projector 28 Orientation Activation Summary\n")
        f.write(f"# suite={args.suite}\n")
        f.write(f"# critical_threshold={args.critical_threshold}\n\n")
        f.write(f"demos={len(rows)}\n")
        f.write(f"mean_pos_critical_mm={np.mean([r['pos_critical_mean_mm'] for r in rows]):.6f}\n")
        f.write(f"mean_active_ratio_critical={np.mean([r['active_ratio_critical'] for r in rows]):.6f}\n")
        f.write(f"mean_violation_ratio_critical={np.mean([r['violation_ratio_critical'] for r in rows]):.6f}\n")
        f.write(f"mean_excess_critical_deg={np.mean([r['ori_excess_critical_mean_deg'] for r in rows]):.6f}\n")
        f.write(f"mean_excess_on_violating_frames_deg={np.mean([r['ori_excess_violating_mean_deg'] for r in rows]):.6f}\n")
        f.write(f"mean_excess_pct_of_max_tol_critical={np.mean([r['ori_excess_pct_of_max_tol_critical_mean'] for r in rows]):.6f}\n")
        f.write(f"mean_excess_pct_of_current_tol_critical={np.mean([r['ori_excess_pct_of_tol_critical_mean'] for r in rows]):.6f}\n")
        f.write(f"mean_zero_tol_violation_ratio_critical={np.mean([r['zero_tol_violation_ratio_critical'] for r in rows]):.6f}\n")
        f.write(f"mean_ori_err_critical_deg={np.mean([r['ori_err_critical_mean_deg'] for r in rows]):.6f}\n")
        f.write("mean_excess_pct_of_max_tol_critical is stable and always finite because it normalizes by the global maximum tolerance budget.\n")
        f.write(f"mean_excess_pct_of_current_tol_critical uses raw excess/current_tol when current_tol>0, and contributes {CURRENT_TOL_EXCESS_PCT_CAP:.1f}% on zero-tolerance frames that still violate exact orientation.\n")
        f.write("mean_zero_tol_violation_ratio_critical tells you how often the blend=1 exact-match regime is still violated.\n")
        f.write("\nThis file helps test whether projector 28 activates orientation correction late or too often on high-blend, low-tolerance frames.\n")

    with open(sweep_txt, "w") as f:
        f.write("# Projector 28 Orientation Activation Threshold Sweep Summary\n")
        for row in sweep_summary_rows:
            f.write(
                f"threshold={row['threshold']:.2f} n_demos={row['n_demos']} "
                f"pos_critical_mean_mm={row['pos_critical_mean_mm']:.6f} "
                f"active_ratio_critical={row['active_ratio_critical']:.6f} "
                f"violation_ratio_critical={row['violation_ratio_critical']:.6f} "
                f"ori_excess_critical_mean_deg={row['ori_excess_critical_mean_deg']:.6f} "
                f"ori_excess_pct_of_max_tol_critical_mean={row['ori_excess_pct_of_max_tol_critical_mean']:.6f} "
                f"ori_err_critical_mean_deg={row['ori_err_critical_mean_deg']:.6f}\n"
            )

    if bin_summary_rows:
        with open(bin_txt, "w") as f:
            f.write("# Projector 28 Orientation Activation Bin Sweep Summary\n")
            for row in bin_summary_rows:
                f.write(
                    f"bin=[{row['bin_lower_threshold']:.2f}, {row['bin_upper_threshold']:.2f}] "
                    f"n_demos={row['n_demos']} total_bin_frames={row['total_bin_frames']} "
                    f"active_ratio_bin={row['active_ratio_bin']:.6f} "
                    f"violation_ratio_bin={row['violation_ratio_bin']:.6f} "
                    f"ori_excess_bin_mean_deg={row['ori_excess_bin_mean_deg']:.6f} "
                    f"pos_bin_mean_mm={row['pos_bin_mean_mm']:.6f}\n"
                )

    plot_paths = write_plots(task_rows, args)
    plot_paths.extend(write_sweep_plots(sweep_summary_rows, args))
    plot_paths.extend(write_bin_plots(bin_summary_rows, args))

    output_files = [demo_csv, task_csv, sweep_demo_csv, sweep_task_csv, txt_path, sweep_txt]
    if bin_rows:
        output_files.append(bin_demo_csv)
    if bin_task_rows:
        output_files.append(bin_task_csv)
    if bin_summary_rows:
        output_files.append(bin_txt)
    return output_files, plot_paths


def main():
    args = parse_args()
    if args.plots_only:
        plot_paths = write_plots_from_existing_csv(args)
        for path in plot_paths:
            print(f"[OK] Wrote {path}", flush=True)
        return

    hdf5s = discover_hdf5s(args.suite, args.datasets_dir, args.task)
    if not hdf5s:
        raise SystemExit("No HDF5 tasks found for the requested filters")
    task_plans = build_task_plans(args, hdf5s)
    success_lookup = build_success_lookup(args.success_root)

    total_tasks = len(task_plans)
    total_demos = sum(len(plan["demo_indices"]) for plan in task_plans)
    print(f"[Start] suite={args.suite} tasks={total_tasks} demos={total_demos}", flush=True)

    rows = []
    sweep_rows = []
    bin_rows = []
    if args.parallel_tasks and len(task_plans) > 1:
        max_workers = max(1, min(args.num_workers, len(task_plans)))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(analyze_task_plan, plan): plan for plan in task_plans}
            completed_tasks = 0
            completed_demos = 0
            for future in as_completed(future_map):
                task_rows, task_sweep_rows, task_bin_rows, logs = future.result()
                rows.extend(task_rows)
                sweep_rows.extend(task_sweep_rows)
                bin_rows.extend(task_bin_rows)
                completed_tasks += 1
                completed_demos += len({(row["task_name"], row["demo_idx"]) for row in task_rows})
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
            task_rows, task_sweep_rows, task_bin_rows, logs = analyze_task_plan(plan)
            rows.extend(task_rows)
            sweep_rows.extend(task_sweep_rows)
            bin_rows.extend(task_bin_rows)
            completed_tasks += 1
            completed_demos += len({(row["task_name"], row["demo_idx"]) for row in task_rows})
            for line in logs:
                print(line, flush=True)
            print(
                f"[Progress] tasks {completed_tasks}/{total_tasks} done, demos {completed_demos}/{total_demos} done, remaining_tasks={total_tasks - completed_tasks}",
                flush=True,
            )

    rows.sort(key=lambda row: (row["task_name"], row["demo_idx"], row_stage(row)))
    sweep_rows.sort(key=lambda row: (row_stage(row), row["threshold"], row["task_name"], row["demo_idx"]))
    bin_rows.sort(key=lambda row: (row_stage(row), row["threshold"], row["task_name"], row["demo_idx"]))
    task_rows = build_task_rows(rows, success_lookup)
    output_files, plot_paths = write_outputs(rows, task_rows, sweep_rows, bin_rows, args)
    for path in output_files + plot_paths:
        print(f"[OK] Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
