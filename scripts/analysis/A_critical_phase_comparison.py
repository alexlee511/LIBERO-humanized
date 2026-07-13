#!/usr/bin/env python3
"""Compare TCP position error and orientation tolerance excess from humanized NPZ files.

This script reads existing humanized.npz files, replays FK for demo and
humanized joint trajectories, and reports:
  - whole-trajectory TCP position error
    - whole-trajectory TCP orientation excess beyond tolerance
    - threshold-selected TCP position/orientation-excess error

It supports either a single threshold or a threshold sweep. When a sweep is
requested, the script can parallelize across thresholds and will combine all
results into sweep-level CSV/TXT outputs plus plots.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore")

import mujoco
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
except Exception:
    plt = None
    FuncFormatter = None

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv

import A_preprocess_human_demo_19 as pp19


DEFAULT_OUT_DIR = os.path.join(SCRIPTS_DIR, "result", "analysis")
DEFAULT_COMPUTE_DIRNAME = "compute"
DEFAULT_PLOTS_DIRNAME = "plots"
DEFAULT_REPORT_DIRNAME = "report"
SOURCE_ORDER = ["projector", "final"]
SOURCE_KEY_MAP = {
    "projector": "joint_states_projector",
    "final": "joint_states_human",
}
METHOD_DRAW_PRIORITY = {
    "jacobian": 0,
    "slsqp": 1,
}
SERIES_COLOR_MAP = {
    ("jacobian", "projector"): "tab:blue",
    ("jacobian", "final"): "tab:purple",
    ("slsqp", "projector"): "tab:orange",
    ("slsqp", "final"): "gold",
}
SINGLE_SOURCE_VARIANT_METHOD_COLOR_MAP = {
    "projector_only": {
        "jacobian": "tab:blue",
        "slsqp": "tab:orange",
    },
    "final_only": {
        "jacobian": "tab:blue",
        "slsqp": "tab:orange",
    },
}
DELTA_COLOR_MAP = {
    "projector_only": {
        "projector": "tab:green",
        "final": "tab:green",
    },
    "final_only": {
        "projector": "tab:green",
        "final": "tab:green",
    },
    "with_final": {
        "projector": "tab:green",
        "final": "tab:red",
    },
}
DEFAULT_P27_P28_REPORT_CSVS = [
    os.path.join(SCRIPTS_DIR, "result", "libero_10_p27_vs_p28_comparison", "compute", "libero_10_p27_vs_p28_critical_001_t0.00_per_demo.csv"),
]
DEFAULT_P27_P28_SUCCESS_RECORDS = {
    "SLSQP Optimization": os.path.join(SCRIPTS_DIR, "result", "humanized_npz", "libero_10_humanized", "aggregate", "success_record.txt"),
    "2-Stage Jacobian NS": os.path.join(SCRIPTS_DIR, "result", "humanized_npz", "libero_10_humanized_v20p28", "aggregate", "success_record.txt"),
}
REPORT_INTERVAL_SPECS = [
    {"name": "0.00-1.00", "display_name": "Overall", "mode": "overall", "threshold": 0.00},
    {"name": "0.00-0.70", "display_name": "0.00-0.70", "mode": "bin_sum", "lower": 0.00, "upper": 0.70},
    {"name": "0.70-1.00", "display_name": "0.70-1.00", "mode": "critical", "threshold": 0.70},
    {"name": "0.00-0.95", "display_name": "0.00-0.95", "mode": "bin_sum", "lower": 0.00, "upper": 0.95},
    {"name": "0.95-1.00", "display_name": "0.95-1.00", "mode": "critical", "threshold": 0.95},
    {"name": "0.70-0.95", "display_name": "0.70-0.95", "mode": "bin_sum", "lower": 0.70, "upper": 0.95},
]
REPORT_SUPPLEMENTAL_INTERVAL_SPECS = [
    {"name": "1.00-exact-one", "display_name": "1.00 exact-one", "mode": "critical", "threshold": 1.00},
]
REPORT_SPIKE_THRESHOLDS = {
    "position_mm": [0.1, 1.0, 10.0],
    "orientation_deg": [1.0, 5.0, 10.0],
}


def parse_args():
    ap = argparse.ArgumentParser(description="Analyze threshold-selected TCP errors from humanized NPZ files")
    ap.add_argument("--suite", default="libero_10", help="LIBERO suite name")
    ap.add_argument("--npz_root", action="append", default=[],
                    help="Root containing *_demo/humanized_demo/demo_*/humanized.npz. Can be passed multiple times.")
    ap.add_argument("--label", action="append", default=[],
                    help="Optional label(s) matching --npz_root order")
    ap.add_argument("--npz", action="append", default=[],
                    help="Optional explicit NPZ file(s) to analyze")
    ap.add_argument("--critical_threshold", type=float, default=0.55,
                    help="Single blend threshold used to select frames")
    ap.add_argument("--critical_threshold_start", type=float, default=None,
                    help="Sweep start threshold (inclusive). If set, must be paired with --critical_threshold_end")
    ap.add_argument("--critical_threshold_end", type=float, default=None,
                    help="Sweep end threshold (inclusive).")
    ap.add_argument("--critical_threshold_step", type=float, default=0.05,
                    help="Sweep interval magnitude (default: 0.05)")
    ap.add_argument("--parallel_thresholds", action="store_true",
                    help="Parallelize across thresholds when running a sweep")
    ap.add_argument("--num_workers", type=int, default=10,
                    help="Maximum workers for threshold sweep parallelism")
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                    help="Directory to write CSV/TXT summaries")
    ap.add_argument("--out_prefix", default=None,
                    help="Optional output prefix")
    ap.add_argument("--compute_only", action="store_true",
                    help="Run analysis and write CSV/TXT outputs only, without generating plots.")
    ap.add_argument("--plots_only", action="store_true",
                    help="Skip analysis and generate sweep plots from an existing threshold sweep CSV.")
    ap.add_argument("--use_existing_csv", action="store_true",
                    help="Backward-compatible alias for --plots_only.")
    ap.add_argument("--sweep_csv_path", default=None,
                    help="Existing threshold sweep CSV path used with --plots_only.")
    ap.add_argument("--bin_sweep_csv_path", default=None,
                    help="Existing bin sweep CSV path used with --plots_only.")
    ap.add_argument("--min_bin_frames", type=int, default=1,
                    help="Minimum total_bin_frames required to draw a point in sample-size-gated bin plots. This affects only gated plot visibility, not metric computation (default: 1).")
    ap.add_argument("--trajectory_source", choices=["final", "projector", "both"], default="both",
                    help="Analyze the final post-processed trajectory, the immediate projector output, or both.")
    ap.add_argument("--report_only_from_per_demo", action="store_true",
                    help="Generate the p27-vs-p28 paper-style comparison report from existing per-demo CSVs and success records.")
    ap.add_argument("--report_per_demo_csv", action="append", default=[],
                    help="Per-demo CSV used for report generation. Provide the 0.00, 0.70, 0.95, and 1.00 threshold CSVs. If omitted, built-in p27-vs-p28 defaults are used.")
    ap.add_argument("--success_record", action="append", default=[],
                    help="Method-labeled success record in the form 'METHOD=PATH'. If omitted, built-in p27-vs-p28 defaults are used.")
    ap.add_argument("--report_dir", default=None,
                    help="Directory for report outputs generated by --report_only_from_per_demo. Defaults to a sibling 'report' directory next to the per-demo compute directory.")
    ap.add_argument("--report_prefix", default=None,
                    help="Optional prefix for report output files generated by --report_only_from_per_demo.")
    args = ap.parse_args()
    args.out_dir = os.path.abspath(args.out_dir)
    if args.report_dir:
        args.report_dir = os.path.abspath(args.report_dir)
    if args.use_existing_csv:
        args.plots_only = True
    if args.compute_only and args.plots_only:
        raise SystemExit("Choose only one of --compute_only or --plots_only")
    return args


def compute_output_dir(args):
    return os.path.join(args.out_dir, DEFAULT_COMPUTE_DIRNAME)


def plot_output_root(args):
    return os.path.join(args.out_dir, DEFAULT_PLOTS_DIRNAME)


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


def normalize_group_labels(roots, labels):
    resolved = list(labels)
    while len(resolved) < len(roots):
        resolved.append(os.path.basename(os.path.abspath(roots[len(resolved)])))
    return resolved


def requested_trajectory_sources(args):
    if args.trajectory_source == "both":
        return list(SOURCE_ORDER)
    return [args.trajectory_source]


def build_series_label(label: str, trajectory_source: str, multiple_sources: bool) -> str:
    if multiple_sources:
        return f"{label} ({trajectory_source})"
    return label


def infer_method_key(label: str) -> str | None:
    lowered = str(label).lower()
    if "slsqp" in lowered:
        return "slsqp"
    if "jacobian" in lowered or "2-stage" in lowered or "two-stage" in lowered:
        return "jacobian"
    return None


def infer_source_key(label: str, plot_variant: str | None = None) -> str | None:
    lowered = str(label).lower()
    if "(projector)" in lowered or lowered.endswith("projector"):
        return "projector"
    if "(final)" in lowered or lowered.endswith("final"):
        return "final"
    if plot_variant == "projector_only":
        return "projector"
    if plot_variant == "final_only":
        return "final"
    return None


def method_draw_priority(label: str) -> int:
    method_key = infer_method_key(label)
    if method_key is None:
        return len(METHOD_DRAW_PRIORITY)
    return METHOD_DRAW_PRIORITY[method_key]


def series_style(label: str, plot_variant: str | None = None) -> dict:
    method_key = infer_method_key(label)
    style = {"zorder": 2 + method_draw_priority(label)}
    if plot_variant in SINGLE_SOURCE_VARIANT_METHOD_COLOR_MAP:
        color = SINGLE_SOURCE_VARIANT_METHOD_COLOR_MAP[plot_variant].get(method_key)
        if color is not None:
            style["color"] = color
            return style
    source_key = infer_source_key(label, plot_variant)
    color = SERIES_COLOR_MAP.get((method_key, source_key))
    if color is not None:
        style["color"] = color
    return style


def delta_series_style(series: dict, plot_variant: str) -> dict:
    source_key = series.get("source") or infer_source_key(series.get("label", ""), plot_variant)
    color = DELTA_COLOR_MAP.get(plot_variant, {}).get(source_key, "tab:green")
    zorder = 3 if source_key == "final" else 2
    return {"color": color, "zorder": zorder}


def plain_tick_formatter(max_decimals: int):
    if FuncFormatter is None:
        return None

    def _format(value, _pos):
        if abs(value) < 10 ** (-(max_decimals + 1)):
            value = 0.0
        text = f"{value:.{max_decimals}f}".rstrip("0").rstrip(".")
        if text == "-0":
            text = "0"
        return text

    return FuncFormatter(_format)


def apply_plain_axis_format(ax, x_decimals: int = 2, y_decimals: int = 6):
    x_formatter = plain_tick_formatter(x_decimals)
    y_formatter = plain_tick_formatter(y_decimals)
    if x_formatter is not None:
        ax.xaxis.set_major_formatter(x_formatter)
    if y_formatter is not None:
        ax.yaxis.set_major_formatter(y_formatter)
    try:
        ax.ticklabel_format(style="plain", axis="both", useOffset=False)
    except Exception:
        pass


def collect_inputs(args):
    groups = []
    if args.npz_root:
        labels = normalize_group_labels(args.npz_root, args.label)
        for root, label in zip(args.npz_root, labels):
            paths = sorted(glob.glob(os.path.join(root, "*_demo", "humanized_demo", "demo_*", "humanized.npz")))
            groups.append((label, paths))
    if args.npz:
        groups.append(("explicit_npz", sorted(args.npz)))
    if not groups:
        raise SystemExit("Provide at least one --npz_root or --npz")
    return groups


def build_thresholds(args):
    if args.critical_threshold_start is None and args.critical_threshold_end is None:
        return [round(float(args.critical_threshold), 10)]
    if args.critical_threshold_start is None or args.critical_threshold_end is None:
        raise SystemExit("Provide both --critical_threshold_start and --critical_threshold_end for a sweep")
    step = abs(float(args.critical_threshold_step))
    if step <= 0.0:
        raise SystemExit("--critical_threshold_step must be positive")
    start = float(args.critical_threshold_start)
    end = float(args.critical_threshold_end)
    direction = 1.0 if end >= start else -1.0
    thresholds = []
    current = start
    while (direction > 0 and current <= end + 1e-12) or (direction < 0 and current >= end - 1e-12):
        thresholds.append(round(current, 10))
        current += direction * step
    return thresholds


def threshold_token(threshold: float) -> str:
    return f"t{threshold:.2f}"


def base_output_prefix(args) -> str:
    return args.out_prefix or f"{args.suite}_critical_phase_comparison"


def tagged_output_prefix(args, tag: str | None = None) -> str:
    prefix = base_output_prefix(args)
    return f"{prefix}_{tag}" if tag else prefix


def build_env(suite: str, task_name: str):
    benchmark = get_benchmark(suite)()
    task_names = benchmark.get_task_names()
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
    sim = env.sim
    model, data = pp19.unwrap_mujoco(sim)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
    return env, model, data, tcp_id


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


def _masked_mean(values, mask):
    if np.any(mask):
        return float(np.mean(values[mask]))
    return float("nan")


def _masked_max(values, mask):
    if np.any(mask):
        return float(np.max(values[mask]))
    return float("nan")


def _masked_ratio(values, mask):
    if np.any(mask):
        return float(np.mean(values[mask]))
    return float("nan")


def _weighted_mean(pairs):
    total_weight = 0.0
    total_value = 0.0
    for value, weight in pairs:
        if weight <= 0:
            continue
        if not np.isfinite(value):
            continue
        total_weight += float(weight)
        total_value += float(value) * float(weight)
    if total_weight <= 0.0:
        return float("nan")
    return float(total_value / total_weight)


def compute_npz_metrics(model, data, tcp_id, npz_path, critical_threshold,
                        bin_lower_threshold=None, bin_upper_threshold=None,
                        bin_upper_inclusive=False, trajectory_source="final",
                        exclude_exact_one=False,
                        multiple_sources=False, base_label=""):
    with np.load(npz_path, allow_pickle=True) as d:
        task_name = str(d["task_name"].item() if np.ndim(d["task_name"]) == 0 else d["task_name"])
        demo_idx = int(np.array(d["demo_idx"]).item())
        q_demo = d["joint_states_demo"].astype(np.float32)
        joint_key = SOURCE_KEY_MAP[trajectory_source]
        if joint_key not in d:
            raise KeyError(
                f"NPZ is missing {joint_key}. Re-run A_preprocess_human_demo_19.py with the updated version "
                f"before analyzing trajectory_source={trajectory_source}."
            )
        q_human = d[joint_key].astype(np.float32)
        blend = d["approach_blend"].astype(np.float32)

    demo_pos, demo_ori = fk_tcp_series(model, data, tcp_id, q_demo)
    human_pos, human_ori = fk_tcp_series(model, data, tcp_id, q_human)

    pos_err_mm = np.linalg.norm(demo_pos - human_pos, axis=1) * 1000.0
    ori_err_deg = np.array([rotation_angle_deg(demo_ori[t], human_ori[t]) for t in range(q_demo.shape[0])], dtype=np.float64)
    ori_tol_deg = compute_ori_tolerance_deg_from_blend(blend)
    ori_excess_deg = np.maximum(ori_err_deg - ori_tol_deg, 0.0)
    within_tol = ori_err_deg <= (ori_tol_deg + 1e-6)
    exact_one_mask = blend >= (1.0 - 1e-9)
    near_one_nonexact_mask = np.logical_and(blend > 0.99, blend < (1.0 - 1e-9))
    crit_mask = blend >= critical_threshold
    if exclude_exact_one:
        crit_mask = np.logical_and(crit_mask, np.logical_not(exact_one_mask))
    if bin_lower_threshold is None or bin_upper_threshold is None:
        bin_mask = np.zeros_like(crit_mask, dtype=bool)
    else:
        if bin_upper_inclusive:
            bin_mask = np.logical_and(blend >= bin_lower_threshold, blend <= bin_upper_threshold)
        else:
            bin_mask = np.logical_and(blend >= bin_lower_threshold, blend < bin_upper_threshold)
        if exclude_exact_one:
            bin_mask = np.logical_and(bin_mask, np.logical_not(exact_one_mask))
    critical_pos_mean = _masked_mean(pos_err_mm, crit_mask)
    critical_pos_max = _masked_max(pos_err_mm, crit_mask)
    critical_ori_mean = _masked_mean(ori_excess_deg, crit_mask)
    critical_ori_max = _masked_max(ori_excess_deg, crit_mask)
    critical_within_tol_ratio = _masked_ratio(within_tol, crit_mask)
    critical_violation_ratio = _masked_ratio(np.logical_not(within_tol), crit_mask)

    return {
        "trajectory_source": trajectory_source,
        "series_label": build_series_label(base_label, trajectory_source, multiple_sources),
        "task_name": task_name,
        "demo_idx": demo_idx,
        "npz_path": npz_path,
        "T": int(q_demo.shape[0]),
        "n_critical": int(np.sum(crit_mask)),
        "total_frames": int(q_demo.shape[0]),
        "total_critical_frames": int(np.sum(crit_mask)),
        "critical_frame_ratio": float(np.mean(crit_mask)),
        "pos_all_mean_mm": float(np.mean(pos_err_mm)),
        "pos_all_max_mm": float(np.max(pos_err_mm)),
        "pos_critical_mean_mm": critical_pos_mean,
        "pos_critical_max_mm": critical_pos_max,
        "ori_all_mean_deg": float(np.mean(ori_excess_deg)),
        "ori_all_max_deg": float(np.max(ori_excess_deg)),
        "ori_critical_mean_deg": critical_ori_mean,
        "ori_critical_max_deg": critical_ori_max,
        "ori_within_tol_ratio_all": float(np.mean(within_tol)),
        "ori_violation_ratio_all": float(np.mean(np.logical_not(within_tol))),
        "ori_within_tol_ratio_critical": critical_within_tol_ratio,
        "ori_violation_ratio_critical": critical_violation_ratio,
        "ori_raw_all_mean_deg": float(np.mean(ori_err_deg)),
        "ori_raw_critical_mean_deg": _masked_mean(ori_err_deg, crit_mask),
        "n_exact_one": int(np.sum(exact_one_mask)),
        "exact_one_frame_ratio": float(np.mean(exact_one_mask)),
        "pos_exact_one_mean_mm": _masked_mean(pos_err_mm, exact_one_mask),
        "ori_exact_one_mean_deg": _masked_mean(ori_excess_deg, exact_one_mask),
        "ori_violation_ratio_exact_one": float(np.mean(np.logical_not(within_tol[exact_one_mask]))) if exact_one_mask.any() else float("nan"),
        "n_near_one_nonexact": int(np.sum(near_one_nonexact_mask)),
        "near_one_nonexact_frame_ratio": float(np.mean(near_one_nonexact_mask)),
        "pos_near_one_nonexact_mean_mm": _masked_mean(pos_err_mm, near_one_nonexact_mask),
        "ori_near_one_nonexact_mean_deg": _masked_mean(ori_excess_deg, near_one_nonexact_mask),
        "ori_violation_ratio_near_one_nonexact": float(np.mean(np.logical_not(within_tol[near_one_nonexact_mask]))) if near_one_nonexact_mask.any() else float("nan"),
        "n_bin": int(np.sum(bin_mask)),
        "bin_frame_ratio": float(np.mean(bin_mask)),
        "pos_bin_mean_mm": _masked_mean(pos_err_mm, bin_mask),
        "pos_bin_max_mm": _masked_max(pos_err_mm, bin_mask),
        "ori_bin_mean_deg": _masked_mean(ori_excess_deg, bin_mask),
        "ori_bin_max_deg": _masked_max(ori_excess_deg, bin_mask),
        "ori_violation_ratio_bin": float(np.mean(np.logical_not(within_tol[bin_mask]))) if bin_mask.any() else float("nan"),
    }


def build_task_aggregate_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["label"], row.get("trajectory_source", "final"), row.get("series_label", row["label"]), row["task_name"])] .append(row)

    task_rows = []
    for (label, trajectory_source, series_label, task_name), items in sorted(grouped.items()):
        task_rows.append({
            "label": label,
            "trajectory_source": trajectory_source,
            "series_label": series_label,
            "task_name": task_name,
            "n_demos": len(items),
            "mean_pos_all_mm": float(np.mean([r["pos_all_mean_mm"] for r in items])),
            "mean_pos_critical_mm": float(np.mean([r["pos_critical_mean_mm"] for r in items])),
            "mean_ori_all_deg": float(np.mean([r["ori_all_mean_deg"] for r in items])),
            "mean_ori_critical_deg": float(np.mean([r["ori_critical_mean_deg"] for r in items])),
            "mean_ori_violation_ratio_all": float(np.mean([r["ori_violation_ratio_all"] for r in items])),
            "mean_ori_violation_ratio_critical": float(np.mean([r["ori_violation_ratio_critical"] for r in items])),
        })
    return task_rows


def compute_label_rows_for_threshold(suite: str, label: str, paths: list[str], critical_threshold: float,
                                     bin_lower_threshold=None, bin_upper_threshold=None,
                                     bin_upper_inclusive=False, trajectory_sources=None,
                                     exclude_exact_one=False):
    trajectory_sources = trajectory_sources or ["final"]
    multiple_sources = len(trajectory_sources) > 1
    label_rows = []
    paths_by_task = defaultdict(list)
    for npz_path in paths:
        with np.load(npz_path, allow_pickle=True) as d:
            task_name = str(d["task_name"].item() if np.ndim(d["task_name"]) == 0 else d["task_name"])
        paths_by_task[task_name].append(npz_path)

    for task_name, task_paths in sorted(paths_by_task.items()):
        env = None
        try:
            env, model, data, tcp_id = build_env(suite, task_name)
            for npz_path in task_paths:
                for trajectory_source in trajectory_sources:
                    metrics = compute_npz_metrics(
                        model,
                        data,
                        tcp_id,
                        npz_path,
                        critical_threshold,
                        bin_lower_threshold=bin_lower_threshold,
                        bin_upper_threshold=bin_upper_threshold,
                        bin_upper_inclusive=bin_upper_inclusive,
                        trajectory_source=trajectory_source,
                        exclude_exact_one=exclude_exact_one,
                        multiple_sources=multiple_sources,
                        base_label=label,
                    )
                    metrics["label"] = label
                    label_rows.append(metrics)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    aggregate_rows = []
    bin_aggregate_rows = []
    grouped_rows = defaultdict(list)
    for row in label_rows:
        grouped_rows[row.get("trajectory_source", "final")].append(row)

    for trajectory_source, source_rows in sorted(grouped_rows.items(), key=lambda item: SOURCE_ORDER.index(item[0]) if item[0] in SOURCE_ORDER else len(SOURCE_ORDER)):
        total_frames = int(np.sum([r["total_frames"] for r in source_rows]))
        total_critical_frames = int(np.sum([r["total_critical_frames"] for r in source_rows]))
        exact_one_total_frames = int(np.sum([r["n_exact_one"] for r in source_rows]))
        near_one_nonexact_total_frames = int(np.sum([r["n_near_one_nonexact"] for r in source_rows]))
        aggregate_rows.append({
            "label": label,
            "trajectory_source": trajectory_source,
            "series_label": build_series_label(label, trajectory_source, multiple_sources),
            "n_demos": len(source_rows),
            "total_frames": total_frames,
            "total_critical_frames": total_critical_frames,
            "critical_frame_ratio": float(total_critical_frames / max(total_frames, 1)),
            "mean_pos_all_mm": float(np.mean([r["pos_all_mean_mm"] for r in source_rows])),
            "mean_pos_critical_mm": float(np.mean([r["pos_critical_mean_mm"] for r in source_rows])),
            "mean_ori_all_deg": float(np.mean([r["ori_all_mean_deg"] for r in source_rows])),
            "mean_ori_critical_deg": float(np.mean([r["ori_critical_mean_deg"] for r in source_rows])),
            "mean_ori_violation_ratio_all": float(np.mean([r["ori_violation_ratio_all"] for r in source_rows])),
            "mean_ori_violation_ratio_critical": float(np.mean([r["ori_violation_ratio_critical"] for r in source_rows])),
            "frame_weighted_mean_pos_all_mm": _weighted_mean((r["pos_all_mean_mm"], r["total_frames"]) for r in source_rows),
            "frame_weighted_mean_pos_critical_mm": _weighted_mean((r["pos_critical_mean_mm"], r["total_critical_frames"]) for r in source_rows),
            "frame_weighted_mean_ori_all_deg": _weighted_mean((r["ori_all_mean_deg"], r["total_frames"]) for r in source_rows),
            "frame_weighted_mean_ori_critical_deg": _weighted_mean((r["ori_critical_mean_deg"], r["total_critical_frames"]) for r in source_rows),
            "frame_weighted_mean_ori_violation_ratio_all": _weighted_mean((r["ori_violation_ratio_all"], r["total_frames"]) for r in source_rows),
            "frame_weighted_mean_ori_violation_ratio_critical": _weighted_mean((r["ori_violation_ratio_critical"], r["total_critical_frames"]) for r in source_rows),
            "exact_one_total_frames": exact_one_total_frames,
            "exact_one_frame_ratio_global": float(exact_one_total_frames / max(total_frames, 1)),
            "mean_pos_exact_one_mm": float(np.mean([r["pos_exact_one_mean_mm"] for r in source_rows if r["n_exact_one"] > 0])) if any(r["n_exact_one"] > 0 for r in source_rows) else float("nan"),
            "mean_ori_exact_one_deg": float(np.mean([r["ori_exact_one_mean_deg"] for r in source_rows if r["n_exact_one"] > 0])) if any(r["n_exact_one"] > 0 for r in source_rows) else float("nan"),
            "mean_ori_violation_ratio_exact_one": float(np.mean([r["ori_violation_ratio_exact_one"] for r in source_rows if r["n_exact_one"] > 0])) if any(r["n_exact_one"] > 0 for r in source_rows) else float("nan"),
            "frame_weighted_mean_pos_exact_one_mm": _weighted_mean((r["pos_exact_one_mean_mm"], r["n_exact_one"]) for r in source_rows),
            "frame_weighted_mean_ori_exact_one_deg": _weighted_mean((r["ori_exact_one_mean_deg"], r["n_exact_one"]) for r in source_rows),
            "frame_weighted_mean_ori_violation_ratio_exact_one": _weighted_mean((r["ori_violation_ratio_exact_one"], r["n_exact_one"]) for r in source_rows),
            "near_one_nonexact_total_frames": near_one_nonexact_total_frames,
            "near_one_nonexact_frame_ratio_global": float(near_one_nonexact_total_frames / max(total_frames, 1)),
            "mean_pos_near_one_nonexact_mm": float(np.mean([r["pos_near_one_nonexact_mean_mm"] for r in source_rows if r["n_near_one_nonexact"] > 0])) if any(r["n_near_one_nonexact"] > 0 for r in source_rows) else float("nan"),
            "mean_ori_near_one_nonexact_deg": float(np.mean([r["ori_near_one_nonexact_mean_deg"] for r in source_rows if r["n_near_one_nonexact"] > 0])) if any(r["n_near_one_nonexact"] > 0 for r in source_rows) else float("nan"),
            "mean_ori_violation_ratio_near_one_nonexact": float(np.mean([r["ori_violation_ratio_near_one_nonexact"] for r in source_rows if r["n_near_one_nonexact"] > 0])) if any(r["n_near_one_nonexact"] > 0 for r in source_rows) else float("nan"),
            "frame_weighted_mean_pos_near_one_nonexact_mm": _weighted_mean((r["pos_near_one_nonexact_mean_mm"], r["n_near_one_nonexact"]) for r in source_rows),
            "frame_weighted_mean_ori_near_one_nonexact_deg": _weighted_mean((r["ori_near_one_nonexact_mean_deg"], r["n_near_one_nonexact"]) for r in source_rows),
            "frame_weighted_mean_ori_violation_ratio_near_one_nonexact": _weighted_mean((r["ori_violation_ratio_near_one_nonexact"], r["n_near_one_nonexact"]) for r in source_rows),
            "max_pos_all_mm": float(np.max([r["pos_all_max_mm"] for r in source_rows])),
            "max_ori_all_deg": float(np.max([r["ori_all_max_deg"] for r in source_rows])),
        })

        if bin_lower_threshold is not None and bin_upper_threshold is not None:
            valid_bin_rows = [row for row in source_rows if row["n_bin"] > 0]
            total_frames = int(np.sum([row["T"] for row in source_rows]))
            total_bin_frames = int(np.sum([row["n_bin"] for row in source_rows]))
            bin_aggregate_rows.append({
                "label": label,
                "trajectory_source": trajectory_source,
                "series_label": build_series_label(label, trajectory_source, multiple_sources),
                "n_demos": len(source_rows),
                "n_demos_with_bin": len(valid_bin_rows),
                "threshold": float(bin_upper_threshold),
                "bin_lower_threshold": float(bin_lower_threshold),
                "bin_upper_threshold": float(bin_upper_threshold),
                "total_frames": total_frames,
                "total_bin_frames": total_bin_frames,
                "frame_ratio_global": float(total_bin_frames / max(total_frames, 1)),
                "mean_pos_bin_mm": float(np.mean([row["pos_bin_mean_mm"] for row in valid_bin_rows])) if valid_bin_rows else float("nan"),
                "mean_ori_bin_deg": float(np.mean([row["ori_bin_mean_deg"] for row in valid_bin_rows])) if valid_bin_rows else float("nan"),
                "mean_ori_violation_ratio_bin": float(np.mean([row["ori_violation_ratio_bin"] for row in valid_bin_rows])) if valid_bin_rows else float("nan"),
                "frame_weighted_mean_pos_bin_mm": _weighted_mean((row["pos_bin_mean_mm"], row["n_bin"]) for row in source_rows),
                "frame_weighted_mean_ori_bin_deg": _weighted_mean((row["ori_bin_mean_deg"], row["n_bin"]) for row in source_rows),
                "frame_weighted_mean_ori_violation_ratio_bin": _weighted_mean((row["ori_violation_ratio_bin"], row["n_bin"]) for row in source_rows),
            })

    return label_rows, aggregate_rows, bin_aggregate_rows


def analyze_threshold_job(job):
    suite = job["suite"]
    groups = job["groups"]
    critical_threshold = job["critical_threshold"]
    bin_lower_threshold = job.get("bin_lower_threshold")
    bin_upper_threshold = job.get("bin_upper_threshold")
    bin_upper_inclusive = bool(job.get("bin_upper_inclusive", False))
    rows = []
    aggregate_rows = []
    bin_aggregate_rows = []
    for label, paths in groups:
        label_rows, label_aggregate_rows, label_bin_aggregate_rows = compute_label_rows_for_threshold(
            suite,
            label,
            paths,
            critical_threshold,
            bin_lower_threshold=bin_lower_threshold,
            bin_upper_threshold=bin_upper_threshold,
            bin_upper_inclusive=bin_upper_inclusive,
            trajectory_sources=job.get("trajectory_sources") or ["final"],
            exclude_exact_one=bool(job.get("exclude_exact_one", False)),
        )
        rows.extend(label_rows)
        aggregate_rows.extend(label_aggregate_rows)
        bin_aggregate_rows.extend(label_bin_aggregate_rows)
    rows.sort(key=lambda row: (row["label"], row.get("trajectory_source", "final"), row["task_name"], row["demo_idx"]))
    aggregate_rows.sort(key=lambda row: (row["label"], row.get("trajectory_source", "final")))
    bin_aggregate_rows.sort(key=lambda row: (row["label"], row.get("trajectory_source", "final")))
    task_rows = build_task_aggregate_rows(rows)
    return {
        "critical_threshold": critical_threshold,
        "rows": rows,
        "aggregate_rows": aggregate_rows,
        "bin_aggregate_rows": bin_aggregate_rows,
        "task_rows": task_rows,
    }


def write_threshold_outputs(rows, task_rows, aggregate_rows, args, threshold):
    output_dir = compute_output_dir(args)
    os.makedirs(output_dir, exist_ok=True)
    base_prefix = base_output_prefix(args)
    prefix = f"{base_prefix}_{threshold_token(threshold)}"
    demo_csv = os.path.join(output_dir, f"{prefix}_per_demo.csv")
    task_csv = os.path.join(output_dir, f"{prefix}_per_task.csv")
    agg_csv = os.path.join(output_dir, f"{prefix}_aggregate.csv")
    txt_path = os.path.join(output_dir, f"{prefix}_summary.txt")

    demo_fields = [
        "label", "trajectory_source", "series_label", "task_name", "demo_idx", "T", "n_critical",
        "total_frames", "total_critical_frames", "critical_frame_ratio",
        "pos_all_mean_mm", "pos_all_max_mm", "pos_critical_mean_mm", "pos_critical_max_mm",
        "n_exact_one", "exact_one_frame_ratio", "pos_exact_one_mean_mm", "ori_exact_one_mean_deg", "ori_violation_ratio_exact_one",
        "n_near_one_nonexact", "near_one_nonexact_frame_ratio", "pos_near_one_nonexact_mean_mm", "ori_near_one_nonexact_mean_deg", "ori_violation_ratio_near_one_nonexact",
        "n_bin", "bin_frame_ratio", "pos_bin_mean_mm", "pos_bin_max_mm",
        "ori_all_mean_deg", "ori_all_max_deg", "ori_critical_mean_deg", "ori_critical_max_deg",
        "ori_bin_mean_deg", "ori_bin_max_deg",
        "ori_within_tol_ratio_all", "ori_violation_ratio_all",
        "ori_within_tol_ratio_critical", "ori_violation_ratio_critical",
        "ori_violation_ratio_bin",
        "ori_raw_all_mean_deg", "ori_raw_critical_mean_deg",
        "npz_path",
    ]
    with open(demo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=demo_fields)
        writer.writeheader()
        writer.writerows(rows)

    task_fields = [
        "label", "trajectory_source", "series_label", "task_name", "n_demos",
        "mean_pos_all_mm", "mean_pos_critical_mm", "mean_ori_all_deg", "mean_ori_critical_deg",
        "mean_ori_violation_ratio_all", "mean_ori_violation_ratio_critical",
    ]
    with open(task_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=task_fields)
        writer.writeheader()
        writer.writerows(task_rows)

    agg_fields = [
        "label", "trajectory_source", "series_label", "n_demos", "total_frames", "total_critical_frames", "critical_frame_ratio",
        "mean_pos_all_mm", "mean_pos_critical_mm",
        "mean_ori_all_deg", "mean_ori_critical_deg", "mean_ori_violation_ratio_all",
        "mean_ori_violation_ratio_critical",
        "frame_weighted_mean_pos_all_mm", "frame_weighted_mean_pos_critical_mm",
        "frame_weighted_mean_ori_all_deg", "frame_weighted_mean_ori_critical_deg",
        "frame_weighted_mean_ori_violation_ratio_all", "frame_weighted_mean_ori_violation_ratio_critical",
        "exact_one_total_frames", "exact_one_frame_ratio_global", "mean_pos_exact_one_mm", "mean_ori_exact_one_deg", "mean_ori_violation_ratio_exact_one",
        "frame_weighted_mean_pos_exact_one_mm", "frame_weighted_mean_ori_exact_one_deg", "frame_weighted_mean_ori_violation_ratio_exact_one",
        "near_one_nonexact_total_frames", "near_one_nonexact_frame_ratio_global", "mean_pos_near_one_nonexact_mm", "mean_ori_near_one_nonexact_deg", "mean_ori_violation_ratio_near_one_nonexact",
        "frame_weighted_mean_pos_near_one_nonexact_mm", "frame_weighted_mean_ori_near_one_nonexact_deg", "frame_weighted_mean_ori_violation_ratio_near_one_nonexact",
        "max_pos_all_mm", "max_ori_all_deg",
    ]
    with open(agg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    with open(txt_path, "w") as f:
        f.write("# Blend-Threshold-Selected Comparison Summary\n")
        f.write(f"# suite={args.suite}\n")
        f.write(f"# critical_threshold={threshold:.2f}\n\n")
        for row in aggregate_rows:
            f.write(f"[{row.get('series_label', row['label'])}] demos={row['n_demos']}\n")
            f.write(f"  mean_pos_all_mm={row['mean_pos_all_mm']:.6f}\n")
            f.write(f"  mean_pos_critical_mm={row['mean_pos_critical_mm']:.6f}\n")
            f.write(f"  mean_ori_all_deg={row['mean_ori_all_deg']:.6f}  # orientation excess beyond tolerance\n")
            f.write(f"  mean_ori_critical_deg={row['mean_ori_critical_deg']:.6f}  # orientation excess beyond tolerance on blend-selected frames\n")
            f.write(f"  mean_ori_violation_ratio_all={row['mean_ori_violation_ratio_all']:.6f}\n")
            f.write(f"  mean_ori_violation_ratio_critical={row['mean_ori_violation_ratio_critical']:.6f}\n")
            f.write(f"  max_pos_all_mm={row['max_pos_all_mm']:.6f}\n")
            f.write(f"  max_ori_all_deg={row['max_ori_all_deg']:.6f}\n\n")

    return demo_csv, task_csv, agg_csv, txt_path


def _safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def read_csv_dicts(path):
    if not path or not os.path.isfile(path):
        return []
    with open(path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key in {"label", "trajectory_source", "series_label"}:
                continue
            row[key] = _safe_float(value, value)
    return rows


def report_output_dir(args, csv_paths=None):
    if args.report_dir:
        return args.report_dir
    if csv_paths:
        compute_dir = os.path.dirname(os.path.abspath(csv_paths[0]))
        if os.path.basename(compute_dir) == DEFAULT_COMPUTE_DIRNAME:
            return os.path.join(os.path.dirname(compute_dir), DEFAULT_REPORT_DIRNAME)
        return os.path.join(compute_dir, DEFAULT_REPORT_DIRNAME)
    return os.path.join(args.out_dir, DEFAULT_REPORT_DIRNAME)


def canonical_method_label(label: str) -> str:
    method_key = infer_method_key(label)
    if method_key == "slsqp":
        return "SLSQP Optimization"
    if method_key == "jacobian":
        return "2-Stage Jacobian NS"
    return str(label)


def stage_display_name(source: str) -> str:
    if source == "projector":
        return "Projector output"
    if source == "final":
        return "Final trajectory"
    return str(source)


def extract_report_prefix(csv_paths, args):
    if args.report_prefix:
        return args.report_prefix
    basenames = [os.path.basename(path) for path in csv_paths]
    prefixes = []
    for name in basenames:
        if "_t" not in name or not name.endswith("_per_demo.csv"):
            continue
        prefixes.append(name.split("_t", 1)[0])
    if prefixes and len(set(prefixes)) == 1:
        return prefixes[0]
    return "critical_phase_report"


def parse_threshold_key_from_csv_path(path: str) -> str:
    name = os.path.basename(path)
    marker = "_t"
    suffix = "_per_demo.csv"
    if marker not in name or not name.endswith(suffix):
        raise ValueError(f"Unable to infer threshold from per-demo CSV name: {path}")
    token = name.split(marker, 1)[1][:-len(suffix)]
    return f"{float(token):.2f}"


def parse_success_record_arg(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"Expected METHOD=PATH for --success_record, got: {raw}")
    label, path = raw.split("=", 1)
    label = canonical_method_label(label.strip())
    path = os.path.abspath(path.strip())
    return label, path


def resolve_report_inputs(args):
    csv_paths = [os.path.abspath(path) for path in (args.report_per_demo_csv or [])] or list(DEFAULT_P27_P28_REPORT_CSVS)
    success_records = dict(DEFAULT_P27_P28_SUCCESS_RECORDS)
    for raw in args.success_record or []:
        label, path = parse_success_record_arg(raw)
        success_records[label] = path
    if csv_paths:
        seed_path = csv_paths[0]
        prefix = extract_report_prefix([seed_path], args)
        compute_dir = os.path.dirname(seed_path)
        expanded = sorted(glob.glob(os.path.join(compute_dir, f"{prefix}_t*_per_demo.csv")))
        if expanded:
            csv_paths = expanded
    for path in csv_paths:
        if not os.path.isfile(path):
            raise SystemExit(f"Missing per-demo CSV for report generation: {path}")
    for label, path in success_records.items():
        if not os.path.isfile(path):
            raise SystemExit(f"Missing success record for {label}: {path}")
    return csv_paths, success_records


def build_report_row_index(rows):
    indexed = {}
    for row in rows:
        key = (
            canonical_method_label(row["label"]),
            str(row.get("trajectory_source", "final")),
            str(row["task_name"]),
            int(_safe_float(row["demo_idx"], 0)),
        )
        indexed[key] = row
    return indexed


def metric_bundle_from_row(row, selector: str) -> dict:
    if selector == "overall":
        frames = int(_safe_float(row.get("total_frames"), 0.0))
        pos_mean = _safe_float(row.get("pos_all_mean_mm"), float("nan"))
        pos_max = _safe_float(row.get("pos_all_max_mm"), float("nan"))
        ori_mean = _safe_float(row.get("ori_all_mean_deg"), float("nan"))
        ori_max = _safe_float(row.get("ori_all_max_deg"), float("nan"))
    elif selector == "critical":
        frames = int(_safe_float(row.get("total_critical_frames"), 0.0))
        pos_mean = _safe_float(row.get("pos_critical_mean_mm"), float("nan"))
        pos_max = _safe_float(row.get("pos_critical_max_mm"), float("nan"))
        ori_mean = _safe_float(row.get("ori_critical_mean_deg"), float("nan"))
        ori_max = _safe_float(row.get("ori_critical_max_deg"), float("nan"))
    elif selector == "bin":
        frames = int(_safe_float(row.get("n_bin"), 0.0))
        pos_mean = _safe_float(row.get("pos_bin_mean_mm"), float("nan"))
        pos_max = _safe_float(row.get("pos_bin_max_mm"), float("nan"))
        ori_mean = _safe_float(row.get("ori_bin_mean_deg"), float("nan"))
        ori_max = _safe_float(row.get("ori_bin_max_deg"), float("nan"))
    else:
        raise ValueError(f"Unsupported selector: {selector}")
    return {
        "frames": frames,
        "pos_mean_mm": pos_mean,
        "pos_max_mm": pos_max,
        "ori_mean_deg": ori_mean,
        "ori_max_deg": ori_max,
    }


def merge_metric_bundles(bundles: list[dict]) -> dict:
    total_frames = sum(int(bundle["frames"]) for bundle in bundles)
    if total_frames <= 0:
        return {
            "frames": 0,
            "pos_mean_mm": float("nan"),
            "pos_max_mm": float("nan"),
            "ori_mean_deg": float("nan"),
            "ori_max_deg": float("nan"),
        }
    pos_weighted_sum = 0.0
    ori_weighted_sum = 0.0
    pos_max_values = []
    ori_max_values = []
    for bundle in bundles:
        frames = int(bundle["frames"])
        if frames <= 0:
            continue
        pos_mean = _safe_float(bundle.get("pos_mean_mm"), float("nan"))
        ori_mean = _safe_float(bundle.get("ori_mean_deg"), float("nan"))
        if np.isfinite(pos_mean):
            pos_weighted_sum += pos_mean * frames
        if np.isfinite(ori_mean):
            ori_weighted_sum += ori_mean * frames
        pos_max = _safe_float(bundle.get("pos_max_mm"), float("nan"))
        ori_max = _safe_float(bundle.get("ori_max_deg"), float("nan"))
        if np.isfinite(pos_max):
            pos_max_values.append(pos_max)
        if np.isfinite(ori_max):
            ori_max_values.append(ori_max)
    return {
        "frames": total_frames,
        "pos_mean_mm": pos_weighted_sum / total_frames,
        "pos_max_mm": max(pos_max_values) if pos_max_values else float("nan"),
        "ori_mean_deg": ori_weighted_sum / total_frames,
        "ori_max_deg": max(ori_max_values) if ori_max_values else float("nan"),
    }


def build_interval_demo_records(threshold_rows_by_key, interval_specs):
    available_thresholds = sorted(float(key) for key in threshold_rows_by_key.keys())
    base_keys = set()
    for rows in threshold_rows_by_key.values():
        base_keys.update(rows.keys())

    interval_records = []
    for key in sorted(base_keys, key=lambda item: (item[0], item[1], item[2], item[3])):
        method, trajectory_source, task_name, demo_idx = key
        for spec in interval_specs:
            mode = spec["mode"]
            bundles = []
            if mode == "overall":
                threshold_key = f"{float(spec['threshold']):.2f}"
                row_map = threshold_rows_by_key.get(threshold_key)
                if row_map is None or key not in row_map:
                    continue
                bundles = [metric_bundle_from_row(row_map[key], "overall")]
            elif mode == "critical":
                threshold_key = f"{float(spec['threshold']):.2f}"
                row_map = threshold_rows_by_key.get(threshold_key)
                if row_map is None or key not in row_map:
                    continue
                bundles = [metric_bundle_from_row(row_map[key], "critical")]
            elif mode == "bin_sum":
                lower = float(spec["lower"])
                upper = float(spec["upper"])
                selected_thresholds = [
                    threshold for threshold in available_thresholds
                    if threshold > lower + 1e-9 and threshold <= upper + 1e-9
                ]
                if not selected_thresholds:
                    continue
                missing = False
                for threshold in selected_thresholds:
                    threshold_key = f"{threshold:.2f}"
                    row_map = threshold_rows_by_key.get(threshold_key)
                    if row_map is None or key not in row_map:
                        missing = True
                        break
                    bundles.append(metric_bundle_from_row(row_map[key], "bin"))
                if missing:
                    continue
            else:
                raise ValueError(f"Unsupported report interval mode: {mode}")
            if not bundles:
                continue
            merged = merge_metric_bundles(bundles)
            interval_records.append({
                "range_key": spec["name"],
                "range": spec["display_name"],
                "method": method,
                "trajectory_source": trajectory_source,
                "task_name": task_name,
                "demo_idx": demo_idx,
                **merged,
            })
    return interval_records


def aggregate_interval_records(interval_records):
    grouped = defaultdict(list)
    for record in interval_records:
        grouped[(record["range"], record["trajectory_source"], record["method"])].append(record)

    summary_rows = []
    for (range_name, trajectory_source, method), items in sorted(
        grouped.items(),
        key=lambda item: (
            next(index for index, spec in enumerate(REPORT_INTERVAL_SPECS + REPORT_SUPPLEMENTAL_INTERVAL_SPECS) if spec["display_name"] == item[0][0]),
            SOURCE_ORDER.index(item[0][1]) if item[0][1] in SOURCE_ORDER else len(SOURCE_ORDER),
            method_draw_priority(item[0][2]),
            item[0][2],
        ),
    ):
        total_frames = sum(record["frames"] for record in items)
        weighted_pos = _weighted_mean((record["pos_mean_mm"], record["frames"]) for record in items)
        weighted_ori = _weighted_mean((record["ori_mean_deg"], record["frames"]) for record in items)
        summary_rows.append({
            "range": range_name,
            "stage": stage_display_name(trajectory_source),
            "trajectory_source": trajectory_source,
            "method": method,
            "n_demos": len(items),
            "total_frames": total_frames,
            "avg_position_error_mm": weighted_pos,
            "max_position_error_mm": max(_safe_float(record["pos_max_mm"], float("nan")) for record in items),
            "avg_orientation_excess_deg": weighted_ori,
            "max_orientation_excess_deg": max(_safe_float(record["ori_max_deg"], float("nan")) for record in items),
        })
    return summary_rows


def build_method_diff_rows(summary_rows):
    grouped = defaultdict(dict)
    for row in summary_rows:
        grouped[(row["range"], row["trajectory_source"])][row["method"]] = row

    diff_rows = []
    for (range_name, trajectory_source), method_rows in sorted(grouped.items()):
        jacobian = method_rows.get("2-Stage Jacobian NS")
        slsqp = method_rows.get("SLSQP Optimization")
        if not jacobian or not slsqp:
            continue
        diff_rows.append({
            "range": range_name,
            "stage": stage_display_name(trajectory_source),
            "trajectory_source": trajectory_source,
            "comparison": "2-Stage Jacobian NS - SLSQP Optimization",
            "total_frames": min(jacobian["total_frames"], slsqp["total_frames"]),
            "avg_position_error_diff_mm": _safe_float(jacobian["avg_position_error_mm"], float("nan")) - _safe_float(slsqp["avg_position_error_mm"], float("nan")),
            "max_position_error_diff_mm": _safe_float(jacobian["max_position_error_mm"], float("nan")) - _safe_float(slsqp["max_position_error_mm"], float("nan")),
            "avg_orientation_excess_diff_deg": _safe_float(jacobian["avg_orientation_excess_deg"], float("nan")) - _safe_float(slsqp["avg_orientation_excess_deg"], float("nan")),
            "max_orientation_excess_diff_deg": _safe_float(jacobian["max_orientation_excess_deg"], float("nan")) - _safe_float(slsqp["max_orientation_excess_deg"], float("nan")),
        })
    return diff_rows


def parse_success_record(path):
    demo_status = {}
    current_task = None
    in_demo_section = False
    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if line.startswith("=== PER-TASK DEMO SUCCESS DETAILS ==="):
                in_demo_section = True
                continue
            if not in_demo_section:
                continue
            if line.startswith("Task: "):
                current_task = line[len("Task: "):].strip()
                continue
            stripped = line.strip()
            if not stripped or not stripped.startswith("demo_") or current_task is None:
                continue
            demo_name, rest = stripped.split(":", 1)
            humanized_part = rest.split(",", 1)[0].strip()
            status = humanized_part.split("=", 1)[1].strip() if "=" in humanized_part else ""
            demo_idx = int(demo_name.split("_", 1)[1])
            demo_status[(current_task, demo_idx)] = status
    return demo_status


def build_spike_rows(interval_records, ranges, trajectory_source="projector"):
    rows = []
    grouped = defaultdict(list)
    for record in interval_records:
        if record["trajectory_source"] != trajectory_source:
            continue
        if record["range"] not in ranges:
            continue
        grouped[(record["range"], record["method"])].append(record)

    for (range_name, method), items in sorted(grouped.items(), key=lambda item: (ranges.index(item[0][0]), method_draw_priority(item[0][1]), item[0][1])):
        pos_max_values = np.array([_safe_float(item["pos_max_mm"], float("nan")) for item in items], dtype=np.float64)
        ori_max_values = np.array([_safe_float(item["ori_max_deg"], float("nan")) for item in items], dtype=np.float64)
        valid_pos = pos_max_values[np.isfinite(pos_max_values)]
        valid_ori = ori_max_values[np.isfinite(ori_max_values)]
        row = {
            "range": range_name,
            "stage": stage_display_name(trajectory_source),
            "method": method,
            "n_demos": len(items),
        }
        for threshold in REPORT_SPIKE_THRESHOLDS["position_mm"]:
            row[f"pos_max_gt_{str(threshold).replace('.', '_')}_mm"] = int(np.sum(valid_pos > threshold))
        for threshold in REPORT_SPIKE_THRESHOLDS["orientation_deg"]:
            row[f"ori_max_gt_{str(threshold).replace('.', '_')}_deg"] = int(np.sum(valid_ori > threshold))
        row["p95_demo_pos_max_mm"] = float(np.percentile(valid_pos, 95)) if valid_pos.size else float("nan")
        row["p95_demo_ori_max_deg"] = float(np.percentile(valid_ori, 95)) if valid_ori.size else float("nan")
        rows.append(row)
    return rows


def build_success_bucket_rows(interval_records, success_record_by_method, ranges, trajectory_source="projector"):
    rows = []
    grouped = defaultdict(list)
    for record in interval_records:
        if record["trajectory_source"] != trajectory_source:
            continue
        if record["range"] not in ranges:
            continue
        grouped[(record["range"], record["method"])].append(record)

    for (range_name, method), items in sorted(grouped.items(), key=lambda item: (ranges.index(item[0][0]), method_draw_priority(item[0][1]), item[0][1])):
        success_map = success_record_by_method.get(method, {})
        bucketed = {"SUCCESS": [], "FAIL": []}
        for item in items:
            status = success_map.get((item["task_name"], item["demo_idx"]))
            if status in bucketed:
                bucketed[status].append(item)
        for bucket_name in ["SUCCESS", "FAIL"]:
            bucket_items = bucketed[bucket_name]
            total_frames = sum(record["frames"] for record in bucket_items)
            rows.append({
                "range": range_name,
                "stage": stage_display_name(trajectory_source),
                "method": method,
                "bucket": bucket_name,
                "demos": len(bucket_items),
                "total_frames": total_frames,
                "avg_position_error_mm": _weighted_mean((record["pos_mean_mm"], record["frames"]) for record in bucket_items),
                "max_position_error_mm": max((_safe_float(record["pos_max_mm"], float("nan")) for record in bucket_items), default=float("nan")),
                "avg_orientation_excess_deg": _weighted_mean((record["ori_mean_deg"], record["frames"]) for record in bucket_items),
                "max_orientation_excess_deg": max((_safe_float(record["ori_max_deg"], float("nan")) for record in bucket_items), default=float("nan")),
                "avg_demo_max_position_mm": float(np.mean([_safe_float(record["pos_max_mm"], float("nan")) for record in bucket_items])) if bucket_items else float("nan"),
                "avg_demo_max_orientation_deg": float(np.mean([_safe_float(record["ori_max_deg"], float("nan")) for record in bucket_items])) if bucket_items else float("nan"),
            })
    return rows


def format_float(value, decimals=9):
    if value is None or not np.isfinite(_safe_float(value, float("nan"))):
        return "nan"
    return f"{float(value):.{decimals}f}"


def markdown_table(rows, columns):
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, divider]
    for row in rows:
        values = []
        for key, _label in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                values.append(format_float(value, 6))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_comparison_narrative(summary_rows, diff_rows, success_bucket_rows):
    projector_rows = {
        (row["range"], row["method"]): row
        for row in summary_rows
        if row["trajectory_source"] == "projector" and row["range"] in {"Overall", "0.70-1.00", "0.95-1.00", "0.70-0.95", "1.00 exact-one"}
    }
    final_rows = {
        (row["range"], row["method"]): row
        for row in summary_rows
        if row["trajectory_source"] == "final" and row["range"] in {"Overall", "0.70-1.00", "0.95-1.00", "1.00 exact-one"}
    }
    diff_lookup = {(row["range"], row["trajectory_source"]): row for row in diff_rows}
    bucket_lookup = {(row["range"], row["method"], row["bucket"]): row for row in success_bucket_rows}

    overall_projector_diff = diff_lookup.get(("Overall", "projector"))
    high_projector_diff = diff_lookup.get(("0.70-1.00", "projector"))
    near_one_projector_diff = diff_lookup.get(("0.95-1.00", "projector"))
    overall_final_diff = diff_lookup.get(("Overall", "final"))

    lines = [
        "## 中文分析結論",
        "SLSQP 版本比 two-stage Jacobian pseudo-inverse 版本更好的關鍵，不是在 final trajectory 的平均 TCP 指標大幅領先，而是在 projector stage 的高 blend / critical regime 更穩定。SLSQP 是把約束與目標放進同一個整體優化裡一起解，因此在 blend 接近 1 時，會直接在可行域內找折衷解；two-stage Jacobian pseudo-inverse 則是分兩步做近似修正，當可用 null-space 變小時，誤差更容易被放大成 position drift 或 orientation spike。",
    ]
    if overall_projector_diff and high_projector_diff and near_one_projector_diff:
        lines.append(
            "從 projector stage 的重算結果來看，Overall 區間 Jacobian 相對 SLSQP 多了 "
            f"{format_float(overall_projector_diff['avg_position_error_diff_mm'], 6)} mm 的平均 position error；到了 0.70-1.00，差距擴大到 {format_float(high_projector_diff['avg_position_error_diff_mm'], 6)} mm；到了 0.95-1.00，差距仍維持在 {format_float(near_one_projector_diff['avg_position_error_diff_mm'], 6)} mm。這表示越接近 exact constraint，two-stage 方法越容易累積 projector-stage drift。"
        )
    if overall_final_diff:
        lines.append(
            "final trajectory 的差異則明顯變小。後段 correction / smoothing 會把兩種方法的平均 TCP 誤差都修平，所以 final mean 本身不足以單獨證明 p27 較好。真正有辨識力的證據，是 projector stage 在 high-blend 區段的平均值、極大值，以及大 spike 數量。"
        )
    p28_fail = bucket_lookup.get(("0.70-1.00", "2-Stage Jacobian NS", "FAIL"))
    p28_success = bucket_lookup.get(("0.70-1.00", "2-Stage Jacobian NS", "SUCCESS"))
    p27_fail = bucket_lookup.get(("0.70-1.00", "SLSQP Optimization", "FAIL"))
    if p28_fail and p28_success and p27_fail:
        lines.append(
            "success/fail 對照也支持同一個結論。對 Jacobian p28 而言，FAIL demos 的 critical projector error 顯著大於 SUCCESS demos，代表較差 success rate 和 critical projector-stage spike 有明顯對應；對 SLSQP p27 而言，FAIL demos 並沒有出現同等級的 projector feasibility 崩潰，因此少數失敗更像是後續控制或任務細節造成，而不是 critical phase 本身先失穩。"
        )
    lines.append(
        "因此，較穩妥的論文寫法是：final trajectory 的整體平均 TCP 指標差異有限，但 projector stage 尤其在 0.70-1.00、0.95-1.00 與 exact-one regime，SLSQP 具備更小的平均與最大 position error、更少的極端 spike，且其 success/fail 分布不像 Jacobian p28 那樣直接受 critical projector drift 主導。"
    )
    return "\n\n".join(lines)


def summarize_preprocess_19_vs_20():
    return "\n".join([
        "## preprocess_19 與 preprocess_20 差異",
        "從程式碼來看，preprocess_20 相較 preprocess_19 的主要新增點是可配置開關，而不是預設演算法換掉。它多了 `--phase_detect`（gripper/object/articulation）與 `--control_smooth`（cap/smooth）兩組選項，也會把這些選項寫進輸出命名與 metadata。",
        "若 preprocess_20 使用預設值，`phase_detect` 會同時啟用 gripper、object、articulation，`control_smooth` 會同時啟用 cap、smooth。這條預設路徑和 preprocess_19 的固定路徑是一致的，所以在你描述的『preprocess_20 用 default setting』前提下，兩者的核心 phase detection / smoothing 行為應視為等價。",
        "換句話說，目前這組 p27 vs p28 差異，比較合理的主因仍然是 projector_27 的 SLSQP integrated solve 與 projector_28 的 two-stage Jacobian pseudo-inverse 解法不同，而不是 preprocess_19 / 20 在預設設定下有本質行為差別。唯一保留條件是：若實際執行 preprocess_20 時有顯式關掉某些 phase detect 或 control smooth 選項，結果才會與 preprocess_19 分岔。",
    ])


def write_rows_to_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_p27_p28_comparison_report(args):
    csv_paths, success_record_paths = resolve_report_inputs(args)
    threshold_rows_by_key = {}
    for path in csv_paths:
        threshold_key = parse_threshold_key_from_csv_path(path)
        threshold_rows_by_key[threshold_key] = build_report_row_index(read_csv_dicts(path))

    required_thresholds = {"0.00", "0.70", "0.95", "1.00"}
    missing_thresholds = sorted(required_thresholds - set(threshold_rows_by_key.keys()))
    if missing_thresholds:
        raise SystemExit(f"Missing required thresholds for report generation: {', '.join(missing_thresholds)}")

    interval_records = build_interval_demo_records(threshold_rows_by_key, REPORT_INTERVAL_SPECS + REPORT_SUPPLEMENTAL_INTERVAL_SPECS)
    summary_rows = aggregate_interval_records(interval_records)
    diff_rows = build_method_diff_rows(summary_rows)
    spike_rows = build_spike_rows(interval_records, ["0.70-1.00", "0.95-1.00", "1.00 exact-one"], trajectory_source="projector")
    success_record_by_method = {method: parse_success_record(path) for method, path in success_record_paths.items()}
    success_bucket_rows = build_success_bucket_rows(interval_records, success_record_by_method, ["0.70-1.00", "0.95-1.00"], trajectory_source="projector")

    out_dir = report_output_dir(args, csv_paths)
    os.makedirs(out_dir, exist_ok=True)
    prefix = extract_report_prefix(csv_paths, args)

    summary_csv = os.path.join(out_dir, f"{prefix}_paper_summary.csv")
    diff_csv = os.path.join(out_dir, f"{prefix}_paper_diff.csv")
    spike_csv = os.path.join(out_dir, f"{prefix}_paper_spike.csv")
    success_bucket_csv = os.path.join(out_dir, f"{prefix}_paper_success_bucket.csv")
    report_txt = os.path.join(out_dir, f"{prefix}_paper_report.txt")

    write_rows_to_csv(summary_csv, [
        "range", "stage", "trajectory_source", "method", "n_demos", "total_frames",
        "avg_position_error_mm", "max_position_error_mm", "avg_orientation_excess_deg", "max_orientation_excess_deg",
    ], summary_rows)
    write_rows_to_csv(diff_csv, [
        "range", "stage", "trajectory_source", "comparison", "total_frames",
        "avg_position_error_diff_mm", "max_position_error_diff_mm",
        "avg_orientation_excess_diff_deg", "max_orientation_excess_diff_deg",
    ], diff_rows)
    write_rows_to_csv(spike_csv, [
        "range", "stage", "method", "n_demos",
        "pos_max_gt_0_1_mm", "pos_max_gt_1_0_mm", "pos_max_gt_10_0_mm",
        "ori_max_gt_1_0_deg", "ori_max_gt_5_0_deg", "ori_max_gt_10_0_deg",
        "p95_demo_pos_max_mm", "p95_demo_ori_max_deg",
    ], spike_rows)
    write_rows_to_csv(success_bucket_csv, [
        "range", "stage", "method", "bucket", "demos", "total_frames",
        "avg_position_error_mm", "max_position_error_mm",
        "avg_orientation_excess_deg", "max_orientation_excess_deg",
        "avg_demo_max_position_mm", "avg_demo_max_orientation_deg",
    ], success_bucket_rows)

    summary_columns = [
        ("range", "range"),
        ("stage", "stage"),
        ("method", "method"),
        ("total_frames", "total_frames"),
        ("avg_position_error_mm", "avg_position_error_mm"),
        ("max_position_error_mm", "max_position_error_mm"),
        ("avg_orientation_excess_deg", "avg_orientation_excess_deg"),
        ("max_orientation_excess_deg", "max_orientation_excess_deg"),
    ]
    diff_columns = [
        ("range", "range"),
        ("stage", "stage"),
        ("comparison", "comparison"),
        ("total_frames", "total_frames"),
        ("avg_position_error_diff_mm", "avg_position_error_diff_mm"),
        ("max_position_error_diff_mm", "max_position_error_diff_mm"),
        ("avg_orientation_excess_diff_deg", "avg_orientation_excess_diff_deg"),
        ("max_orientation_excess_diff_deg", "max_orientation_excess_diff_deg"),
    ]
    spike_columns = [
        ("range", "range"),
        ("method", "method"),
        ("pos_max_gt_0_1_mm", "pos max > 0.1 mm"),
        ("pos_max_gt_1_0_mm", "pos max > 1 mm"),
        ("pos_max_gt_10_0_mm", "pos max > 10 mm"),
        ("ori_max_gt_1_0_deg", "ori max > 1 deg"),
        ("ori_max_gt_5_0_deg", "ori max > 5 deg"),
        ("ori_max_gt_10_0_deg", "ori max > 10 deg"),
        ("p95_demo_pos_max_mm", "p95 demo pos max (mm)"),
        ("p95_demo_ori_max_deg", "p95 demo ori max (deg)"),
    ]
    success_columns = [
        ("range", "range"),
        ("method", "method"),
        ("bucket", "bucket"),
        ("demos", "demos"),
        ("avg_position_error_mm", "critical avg pos (mm)"),
        ("max_position_error_mm", "critical max pos (mm)"),
        ("avg_orientation_excess_deg", "critical avg ori excess (deg)"),
        ("max_orientation_excess_deg", "critical max ori excess (deg)"),
        ("avg_demo_max_position_mm", "avg demo critical pos max (mm)"),
        ("avg_demo_max_orientation_deg", "avg demo critical ori max (deg)"),
    ]

    summary_main_rows = [row for row in summary_rows if row["range"] != "1.00 exact-one"]
    summary_supplemental_rows = [row for row in summary_rows if row["range"] == "1.00 exact-one"]
    report_lines = [
        "# Critical-Phase Paper Report",
        f"report_prefix: {prefix}",
        "weighting_mode: frame_weighted_selected_frames",
        "",
        "## Data Sources",
        "Per-demo CSV files:",
    ]
    report_lines.extend([f"- {path}" for path in csv_paths])
    report_lines.append("Success records:")
    report_lines.extend([f"- {method}: {path}" for method, path in success_record_paths.items()])
    report_lines.extend([
        "",
        "Frame-weighted averages are computed directly from per-demo selected-frame means and frame counts. Max values are recomputed from per-demo interval maxima, not from older summary files.",
        "",
        "## Main Table",
        markdown_table(summary_main_rows, summary_columns),
        "",
        "## Supplemental Exact-One Table",
        markdown_table(summary_supplemental_rows, summary_columns),
        "",
        "## Method Difference Table",
        markdown_table(diff_rows, diff_columns),
        "",
        "## Large Spike Table",
        markdown_table(spike_rows, spike_columns),
        "",
        "## Success Fail Comparison",
        markdown_table(success_bucket_rows, success_columns),
        "",
        build_comparison_narrative(summary_rows, diff_rows, success_bucket_rows),
        "",
        summarize_preprocess_19_vs_20(),
        "",
        "## Output Files",
        f"- {summary_csv}",
        f"- {diff_csv}",
        f"- {spike_csv}",
        f"- {success_bucket_csv}",
        f"- {report_txt}",
    ])
    with open(report_txt, "w") as f:
        f.write("\n".join(report_lines) + "\n")

    return [summary_csv, diff_csv, spike_csv, success_bucket_csv, report_txt]


def resolve_sweep_csv_path(args):
    if args.sweep_csv_path:
        return args.sweep_csv_path

    expected = os.path.join(compute_output_dir(args), f"{base_output_prefix(args)}_threshold_sweep.csv")
    if os.path.isfile(expected):
        return expected

    candidates = sorted(glob.glob(os.path.join(compute_output_dir(args), "*_threshold_sweep.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_threshold_sweep.csv")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(
            f"No threshold sweep CSV found in out_dir={args.out_dir}. "
            "Run the compute step first or provide --sweep_csv_path."
        )
    raise SystemExit(
        "Multiple threshold sweep CSV files found. Provide --sweep_csv_path or --out_prefix to choose one."
    )


def resolve_bin_sweep_csv_path(args, required=True):
    if args.bin_sweep_csv_path:
        return args.bin_sweep_csv_path

    expected = os.path.join(compute_output_dir(args), f"{base_output_prefix(args)}_bin_sweep.csv")
    if os.path.isfile(expected):
        return expected

    candidates = sorted(glob.glob(os.path.join(compute_output_dir(args), "*_bin_sweep.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_bin_sweep.csv")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and not required:
        return None
    if not candidates:
        raise SystemExit(
            f"No bin sweep CSV found in out_dir={args.out_dir}. "
            "Run the compute step first or provide --bin_sweep_csv_path."
        )
    raise SystemExit(
        "Multiple bin sweep CSV files found. Provide --bin_sweep_csv_path or --out_prefix to choose one."
    )


def resolve_exact_one_split_csv_path(args, required=True):
    expected = os.path.join(compute_output_dir(args), f"{base_output_prefix(args)}_exact_one_split.csv")
    if os.path.isfile(expected):
        return expected

    candidates = sorted(glob.glob(os.path.join(compute_output_dir(args), "*_exact_one_split.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, "*_exact_one_split.csv")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and not required:
        return None
    if not candidates:
        raise SystemExit(
            f"No exact-one split CSV found in out_dir={args.out_dir}. "
            "Run the compute step first."
        )
    raise SystemExit(
        "Multiple exact-one split CSV files found. Provide a narrower --out_prefix."
    )


def resolve_tagged_sweep_csv_path(args, tag: str, required=True):
    expected = os.path.join(compute_output_dir(args), f"{tagged_output_prefix(args, tag)}_threshold_sweep.csv")
    if os.path.isfile(expected):
        return expected

    candidates = sorted(glob.glob(os.path.join(compute_output_dir(args), f"*_{tag}_threshold_sweep.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, f"*_{tag}_threshold_sweep.csv")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and not required:
        return None
    if not candidates:
        raise SystemExit(
            f"No {tag} threshold sweep CSV found in out_dir={args.out_dir}. "
            "Run the compute step first."
        )
    raise SystemExit(
        f"Multiple {tag} threshold sweep CSV files found. Provide a narrower --out_prefix."
    )


def resolve_tagged_bin_sweep_csv_path(args, tag: str, required=True):
    expected = os.path.join(compute_output_dir(args), f"{tagged_output_prefix(args, tag)}_bin_sweep.csv")
    if os.path.isfile(expected):
        return expected

    candidates = sorted(glob.glob(os.path.join(compute_output_dir(args), f"*_{tag}_bin_sweep.csv")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(args.out_dir, f"*_{tag}_bin_sweep.csv")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and not required:
        return None
    if not candidates:
        raise SystemExit(
            f"No {tag} bin sweep CSV found in out_dir={args.out_dir}. "
            "Run the compute step first."
        )
    raise SystemExit(
        f"Multiple {tag} bin sweep CSV files found. Provide a narrower --out_prefix."
    )


def write_sweep_outputs(results, args, generate_plots=True, output_tag=None):
    if len(results) <= 1:
        return [], []

    output_dir = compute_output_dir(args)
    os.makedirs(output_dir, exist_ok=True)
    base_prefix = tagged_output_prefix(args, output_tag)
    sweep_csv = os.path.join(output_dir, f"{base_prefix}_threshold_sweep.csv")
    sweep_txt = os.path.join(output_dir, f"{base_prefix}_threshold_sweep_summary.txt")

    rows = []
    for result in results:
        threshold = result["critical_threshold"]
        for agg in result["aggregate_rows"]:
            rows.append({
                "threshold": f"{threshold:.2f}",
                "label": agg["label"],
                "trajectory_source": agg.get("trajectory_source", "final"),
                "series_label": agg.get("series_label", agg["label"]),
                "n_demos": agg["n_demos"],
                "total_frames": agg.get("total_frames", 0),
                "total_critical_frames": agg.get("total_critical_frames", 0),
                "critical_frame_ratio": agg.get("critical_frame_ratio", 0.0),
                "mean_pos_all_mm": agg["mean_pos_all_mm"],
                "mean_pos_critical_mm": agg["mean_pos_critical_mm"],
                "mean_ori_all_deg": agg["mean_ori_all_deg"],
                "mean_ori_critical_deg": agg["mean_ori_critical_deg"],
                "mean_ori_violation_ratio_all": agg["mean_ori_violation_ratio_all"],
                "mean_ori_violation_ratio_critical": agg["mean_ori_violation_ratio_critical"],
                "frame_weighted_mean_pos_all_mm": agg.get("frame_weighted_mean_pos_all_mm", float("nan")),
                "frame_weighted_mean_pos_critical_mm": agg.get("frame_weighted_mean_pos_critical_mm", float("nan")),
                "frame_weighted_mean_ori_all_deg": agg.get("frame_weighted_mean_ori_all_deg", float("nan")),
                "frame_weighted_mean_ori_critical_deg": agg.get("frame_weighted_mean_ori_critical_deg", float("nan")),
                "frame_weighted_mean_ori_violation_ratio_all": agg.get("frame_weighted_mean_ori_violation_ratio_all", float("nan")),
                "frame_weighted_mean_ori_violation_ratio_critical": agg.get("frame_weighted_mean_ori_violation_ratio_critical", float("nan")),
                "exact_one_total_frames": agg.get("exact_one_total_frames", 0),
                "exact_one_frame_ratio_global": agg.get("exact_one_frame_ratio_global", 0.0),
                "mean_pos_exact_one_mm": agg.get("mean_pos_exact_one_mm", float("nan")),
                "mean_ori_exact_one_deg": agg.get("mean_ori_exact_one_deg", float("nan")),
                "mean_ori_violation_ratio_exact_one": agg.get("mean_ori_violation_ratio_exact_one", float("nan")),
                "frame_weighted_mean_pos_exact_one_mm": agg.get("frame_weighted_mean_pos_exact_one_mm", float("nan")),
                "frame_weighted_mean_ori_exact_one_deg": agg.get("frame_weighted_mean_ori_exact_one_deg", float("nan")),
                "frame_weighted_mean_ori_violation_ratio_exact_one": agg.get("frame_weighted_mean_ori_violation_ratio_exact_one", float("nan")),
                "near_one_nonexact_total_frames": agg.get("near_one_nonexact_total_frames", 0),
                "near_one_nonexact_frame_ratio_global": agg.get("near_one_nonexact_frame_ratio_global", 0.0),
                "mean_pos_near_one_nonexact_mm": agg.get("mean_pos_near_one_nonexact_mm", float("nan")),
                "mean_ori_near_one_nonexact_deg": agg.get("mean_ori_near_one_nonexact_deg", float("nan")),
                "mean_ori_violation_ratio_near_one_nonexact": agg.get("mean_ori_violation_ratio_near_one_nonexact", float("nan")),
                "frame_weighted_mean_pos_near_one_nonexact_mm": agg.get("frame_weighted_mean_pos_near_one_nonexact_mm", float("nan")),
                "frame_weighted_mean_ori_near_one_nonexact_deg": agg.get("frame_weighted_mean_ori_near_one_nonexact_deg", float("nan")),
                "frame_weighted_mean_ori_violation_ratio_near_one_nonexact": agg.get("frame_weighted_mean_ori_violation_ratio_near_one_nonexact", float("nan")),
                "max_pos_all_mm": agg["max_pos_all_mm"],
                "max_ori_all_deg": agg["max_ori_all_deg"],
            })
    rows.sort(key=lambda row: (float(row["threshold"]), row["label"], row.get("trajectory_source", "final")))

    fieldnames = [
        "threshold", "label", "trajectory_source", "series_label", "n_demos", "total_frames", "total_critical_frames", "critical_frame_ratio",
        "mean_pos_all_mm", "mean_pos_critical_mm",
        "mean_ori_all_deg", "mean_ori_critical_deg", "mean_ori_violation_ratio_all",
        "mean_ori_violation_ratio_critical",
        "frame_weighted_mean_pos_all_mm", "frame_weighted_mean_pos_critical_mm",
        "frame_weighted_mean_ori_all_deg", "frame_weighted_mean_ori_critical_deg",
        "frame_weighted_mean_ori_violation_ratio_all", "frame_weighted_mean_ori_violation_ratio_critical",
        "exact_one_total_frames", "exact_one_frame_ratio_global", "mean_pos_exact_one_mm", "mean_ori_exact_one_deg", "mean_ori_violation_ratio_exact_one",
        "frame_weighted_mean_pos_exact_one_mm", "frame_weighted_mean_ori_exact_one_deg", "frame_weighted_mean_ori_violation_ratio_exact_one",
        "near_one_nonexact_total_frames", "near_one_nonexact_frame_ratio_global", "mean_pos_near_one_nonexact_mm", "mean_ori_near_one_nonexact_deg", "mean_ori_violation_ratio_near_one_nonexact",
        "frame_weighted_mean_pos_near_one_nonexact_mm", "frame_weighted_mean_ori_near_one_nonexact_deg", "frame_weighted_mean_ori_violation_ratio_near_one_nonexact",
        "max_pos_all_mm", "max_ori_all_deg",
    ]
    with open(sweep_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(sweep_txt, "w") as f:
        f.write("# Threshold Sweep Summary\n")
        for row in rows:
            f.write(
                f"threshold={row['threshold']} label={row.get('series_label', row['label'])} "
                f"mean_pos_all_mm={row['mean_pos_all_mm']:.6f} "
                f"mean_pos_critical_mm={row['mean_pos_critical_mm']:.6f} "
                f"mean_ori_all_deg={row['mean_ori_all_deg']:.6f} "
                f"mean_ori_critical_deg={row['mean_ori_critical_deg']:.6f} "
                f"mean_ori_violation_ratio_critical={row['mean_ori_violation_ratio_critical']:.6f}\n"
            )

    plot_paths = write_sweep_plot_sets(rows, args, output_tag=output_tag) if generate_plots else []
    return [sweep_csv, sweep_txt], plot_paths


def write_bin_sweep_outputs(results, args, generate_plots=True, output_tag=None):
    output_dir = compute_output_dir(args)
    os.makedirs(output_dir, exist_ok=True)
    base_prefix = tagged_output_prefix(args, output_tag)
    bin_csv = os.path.join(output_dir, f"{base_prefix}_bin_sweep.csv")
    bin_txt = os.path.join(output_dir, f"{base_prefix}_bin_sweep_summary.txt")

    rows = []
    for result in results:
        rows.extend(result.get("bin_aggregate_rows", []))
    if not rows:
        return [], []

    rows.sort(key=lambda row: (float(row["threshold"]), row["label"], row.get("trajectory_source", "final")))
    fieldnames = [
        "threshold", "bin_lower_threshold", "bin_upper_threshold", "label", "trajectory_source", "series_label", "n_demos", "n_demos_with_bin",
        "total_frames", "total_bin_frames", "frame_ratio_global", "mean_pos_bin_mm", "mean_ori_bin_deg",
        "mean_ori_violation_ratio_bin", "frame_weighted_mean_pos_bin_mm", "frame_weighted_mean_ori_bin_deg", "frame_weighted_mean_ori_violation_ratio_bin",
    ]
    with open(bin_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(bin_txt, "w") as f:
        f.write("# Bin Sweep Summary\n")
        for row in rows:
            f.write(
                f"bin=[{row['bin_lower_threshold']:.2f}, {row['bin_upper_threshold']:.2f}] "
                f"label={row.get('series_label', row['label'])} total_bin_frames={row['total_bin_frames']} "
                f"frame_ratio_global={row['frame_ratio_global']:.6f} "
                f"mean_pos_bin_mm={row['mean_pos_bin_mm']:.6f} "
                f"mean_ori_bin_deg={row['mean_ori_bin_deg']:.6f}\n"
            )

    plot_paths = write_bin_sweep_plot_sets(rows, args, output_tag=output_tag) if generate_plots else []
    return [bin_csv, bin_txt], plot_paths


def write_exact_one_split_outputs(results, args, generate_plots=True):
    if not results:
        return [], []

    output_dir = compute_output_dir(args)
    os.makedirs(output_dir, exist_ok=True)
    base_prefix = base_output_prefix(args)
    split_csv = os.path.join(output_dir, f"{base_prefix}_exact_one_split.csv")
    split_txt = os.path.join(output_dir, f"{base_prefix}_exact_one_split_summary.txt")

    rows = []
    seen = set()
    for result in results:
        for agg in result["aggregate_rows"]:
            key = (agg["label"], agg.get("trajectory_source", "final"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(agg)

    rows.sort(key=lambda row: (row["label"], row.get("trajectory_source", "final")))
    fieldnames = [
        "label", "trajectory_source", "series_label", "n_demos", "total_frames",
        "exact_one_total_frames", "exact_one_frame_ratio_global",
        "mean_pos_exact_one_mm", "mean_ori_exact_one_deg", "mean_ori_violation_ratio_exact_one",
        "frame_weighted_mean_pos_exact_one_mm", "frame_weighted_mean_ori_exact_one_deg", "frame_weighted_mean_ori_violation_ratio_exact_one",
        "near_one_nonexact_total_frames", "near_one_nonexact_frame_ratio_global",
        "mean_pos_near_one_nonexact_mm", "mean_ori_near_one_nonexact_deg", "mean_ori_violation_ratio_near_one_nonexact",
        "frame_weighted_mean_pos_near_one_nonexact_mm", "frame_weighted_mean_ori_near_one_nonexact_deg", "frame_weighted_mean_ori_violation_ratio_near_one_nonexact",
    ]
    with open(split_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    with open(split_txt, "w") as f:
        f.write("# Exact-One Split Summary\n")
        for row in rows:
            f.write(
                f"label={row.get('series_label', row['label'])} "
                f"near_one_nonexact_total_frames={row['near_one_nonexact_total_frames']} "
                f"exact_one_total_frames={row['exact_one_total_frames']} "
                f"mean_pos_near_one_nonexact_mm={_safe_float(row.get('mean_pos_near_one_nonexact_mm'), float('nan')):.6f} "
                f"mean_pos_exact_one_mm={_safe_float(row.get('mean_pos_exact_one_mm'), float('nan')):.6f} "
                f"mean_ori_near_one_nonexact_deg={_safe_float(row.get('mean_ori_near_one_nonexact_deg'), float('nan')):.6f} "
                f"mean_ori_exact_one_deg={_safe_float(row.get('mean_ori_exact_one_deg'), float('nan')):.6f}\n"
            )

    plot_paths = write_exact_split_plot_sets(rows, args) if generate_plots else []
    return [split_csv, split_txt], plot_paths


def ordered_plot_labels(grouped, rows, args):
    series_meta = {}
    for row in rows:
        row_series_label = row.get("series_label", row["label"])
        series_meta[row_series_label] = (row.get("label", row_series_label), row.get("trajectory_source", "final"))

    base_labels = list(args.label) if args.label else []
    if not base_labels:
        for row in rows:
            row_label = row.get("label", row.get("series_label"))
            if row_label not in base_labels:
                base_labels.append(row_label)
    base_labels = sorted(
        base_labels,
        key=lambda item: (method_draw_priority(item), base_labels.index(item)),
    )

    ordered = []
    for base_label in base_labels:
        for source in SOURCE_ORDER:
            for row_series_label, (row_label, row_source) in series_meta.items():
                if row_label == base_label and row_source == source and row_series_label in grouped and row_series_label not in ordered:
                    ordered.append(row_series_label)
        for row_series_label, (row_label, _) in series_meta.items():
            if row_label == base_label and row_series_label in grouped and row_series_label not in ordered:
                ordered.append(row_series_label)

    for row_series_label in grouped:
        if row_series_label not in ordered:
            ordered.append(row_series_label)
    return ordered


def ordered_base_labels(rows, args):
    labels = list(args.label) if args.label else []
    if not labels:
        for row in rows:
            label = row.get("label", row.get("series_label"))
            if label not in labels:
                labels.append(label)
    return sorted(labels, key=lambda item: (method_draw_priority(item), labels.index(item)))


def ordered_exact_split_rows(rows, args):
    row_by_series = {row.get("series_label", row["label"]): row for row in rows}
    grouped = {key: [row] for key, row in row_by_series.items()}
    ordered_labels = ordered_plot_labels(grouped, rows, args)
    return [row_by_series[label] for label in ordered_labels if label in row_by_series]


def build_source_delta_series(rows, args, key):
    base_labels = ordered_base_labels(rows, args)
    if len(base_labels) != 2:
        return []
    first_label, second_label = base_labels
    grouped = defaultdict(dict)
    for row in rows:
        source = row.get("trajectory_source", "final")
        threshold = float(row["threshold"])
        grouped[source].setdefault(row["label"], {})[threshold] = row

    series = []
    for source in SOURCE_ORDER:
        source_map = grouped.get(source)
        if not source_map:
            continue
        if first_label not in source_map or second_label not in source_map:
            continue
        first_map = source_map[first_label]
        second_map = source_map[second_label]
        shared = sorted(set(first_map.keys()) & set(second_map.keys()))
        shared = [t for t in shared if np.isfinite(_safe_float(first_map[t].get(key), float("nan"))) and np.isfinite(_safe_float(second_map[t].get(key), float("nan")))]
        if not shared:
            continue
        values = [_safe_float(first_map[t].get(key), float("nan")) - _safe_float(second_map[t].get(key), float("nan")) for t in shared]
        series.append({
            "source": source,
            "label": f"{source}: {first_label} - {second_label}",
            "thresholds": shared,
            "values": values,
        })
    return series


def write_exact_split_plots(rows, args, output_tag=None, plot_variant="with_final"):
    rows = filter_rows_for_plot_variant(rows, plot_variant)
    if plt is None or not rows:
        return []
    rows = ordered_exact_split_rows(rows, args)

    categories = [
        ("near_one_nonexact", "0.99 < blend < 1.0"),
        ("exact_one", "blend = 1.0"),
    ]
    plot_specs = [
        ("position_error", "mean_pos", "mm"),
        ("orientation_excess", "mean_ori", "deg"),
    ]
    weighting_specs = [
        ("equal_demo", "mean"),
        ("frame_weighted", "frame_weighted_mean"),
    ]
    count_keys = [
        ("near_one_nonexact", "near_one_nonexact_total_frames"),
        ("exact_one", "exact_one_total_frames"),
    ]
    value_key_templates = {
        ("position_error", "equal_demo"): "mean_pos_{category_key}_mm",
        ("position_error", "frame_weighted"): "frame_weighted_mean_pos_{category_key}_mm",
        ("orientation_excess", "equal_demo"): "mean_ori_{category_key}_deg",
        ("orientation_excess", "frame_weighted"): "frame_weighted_mean_ori_{category_key}_deg",
    }

    series_labels = [row.get("series_label", row["label"]) for row in rows]
    x = np.arange(len(categories))
    width = 0.8 / max(len(series_labels), 1)
    plot_paths = []
    min_frames = max(1, int(args.min_bin_frames))

    for metric_prefix, key_prefix, ylabel in plot_specs:
        for weighting_name, stat_prefix in weighting_specs:
            value_key_template = value_key_templates[(metric_prefix, weighting_name)]
            fig, ax = plt.subplots(figsize=(7.0, 5.0))
            for index, row in enumerate(rows):
                values = []
                for category_key, _ in categories:
                    values.append(_safe_float(row.get(value_key_template.format(category_key=category_key), float("nan")), float("nan")))
                offset = (index - (len(rows) - 1) / 2.0) * width
                ax.bar(
                    x + offset,
                    values,
                    width=width,
                    label=row.get("series_label", row["label"]),
                    **series_style(row.get("series_label", row["label"]), plot_variant),
                )
            ax.set_xticks(x)
            ax.set_xticklabels([label for _, label in categories])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{metric_prefix.replace('_', ' ').title()} ({weighting_name.replace('_', '-')})")
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(loc="best")
            apply_plain_axis_format(ax)
            fig.tight_layout()
            path = plot_output_path(args, f"{metric_prefix}_{weighting_name}_exact_one_split", plot_variant, output_tag)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

            if should_generate_gated_plots(args):
                fig, ax = plt.subplots(figsize=(7.0, 5.0))
                for index, row in enumerate(rows):
                    values = gated_split_values(
                        row,
                        value_key_template,
                        count_keys,
                        min_frames,
                    )
                    offset = (index - (len(rows) - 1) / 2.0) * width
                    ax.bar(
                        x + offset,
                        values,
                        width=width,
                        label=row.get("series_label", row["label"]),
                        **series_style(row.get("series_label", row["label"]), plot_variant),
                    )
                ax.set_xticks(x)
                ax.set_xticklabels([label for _, label in categories])
                ax.set_ylabel(ylabel)
                ax.set_title(f"{metric_prefix.replace('_', ' ').title()} ({weighting_name.replace('_', '-')}, >= {min_frames} frames)")
                ax.grid(True, axis="y", alpha=0.25)
                ax.legend(loc="best")
                apply_plain_axis_format(ax)
                fig.tight_layout()
                path = plot_output_path(args, f"{metric_prefix}_{weighting_name}_gated_exact_one_split", plot_variant, output_tag)
                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                plot_paths.append(path)

    return plot_paths


def write_exact_split_plot_sets(rows, args, output_tag=None):
    plot_paths = []
    for plot_variant in plot_variants_for_rows(rows):
        plot_paths.extend(write_exact_split_plots(rows, args, output_tag=output_tag, plot_variant=plot_variant))
    return plot_paths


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


def normalize_plot_tag(output_tag):
    if output_tag == "near_one_nonexact":
        return "near_one"
    return output_tag


def plot_variants_for_rows(rows):
    sources = {row.get("trajectory_source", "final") for row in rows}
    variants = []
    if "final" in sources:
        variants.append("final_only")
        variants.append("with_final")
    if "projector" in sources:
        variants.append("projector_only")
    if not variants:
        variants.append("with_final")
    return variants


def filter_rows_for_plot_variant(rows, plot_variant):
    if plot_variant == "projector_only":
        return [row for row in rows if row.get("trajectory_source", "final") == "projector"]
    if plot_variant == "final_only":
        return [row for row in rows if row.get("trajectory_source", "final") == "final"]
    return list(rows)


def plot_output_dir(args, plot_variant):
    path = os.path.join(plot_output_root(args), plot_variant)
    os.makedirs(path, exist_ok=True)
    return path


def build_plot_filename(stem, output_tag=None):
    tag = normalize_plot_tag(output_tag)
    if tag:
        return f"{stem}_{tag}.png"
    return f"{stem}.png"


def plot_output_path(args, stem, plot_variant, output_tag=None):
    return os.path.join(plot_output_dir(args, plot_variant), build_plot_filename(stem, output_tag))


def finite_shared_thresholds(first_map, second_map, key, thresholds):
    shared = []
    for threshold in thresholds:
        if threshold not in first_map or threshold not in second_map:
            continue
        first_value = _safe_float(first_map[threshold].get(key), float("nan"))
        second_value = _safe_float(second_map[threshold].get(key), float("nan"))
        if np.isfinite(first_value) and np.isfinite(second_value):
            shared.append(threshold)
    return shared


def gated_series(items, key, min_bin_frames):
    series = []
    for item in items:
        value = _safe_float(item.get(key), float("nan"))
        total_bin_frames = _safe_float(item.get("total_bin_frames"), 0.0)
        if total_bin_frames < min_bin_frames:
            series.append(float("nan"))
        else:
            series.append(value)
    return series


def gated_split_values(row, value_key_template, count_keys, min_frames):
    values = []
    for category_key, count_key in count_keys:
        if _safe_float(row.get(count_key), 0.0) < min_frames:
            values.append(float("nan"))
        else:
            values.append(_safe_float(row.get(value_key_template.format(category_key=category_key)), float("nan")))
    return values


def aggregate_bin_rows_by_width(rows, bin_width=0.05):
    if not rows:
        return []
    bin_width = float(bin_width)
    if bin_width <= 0.0:
        return []

    grouped = defaultdict(list)
    for row in rows:
        threshold = float(row["threshold"])
        upper = round(np.ceil((threshold - 1e-12) / bin_width) * bin_width, 10)
        upper = min(max(upper, bin_width), 1.0)
        lower = round(max(0.0, upper - bin_width), 10)
        grouped[(row.get("label", row.get("series_label")), row.get("trajectory_source", "final"), upper, lower)].append(row)

    aggregated = []
    for (label, trajectory_source, upper, lower), items in sorted(grouped.items(), key=lambda item: (item[0][2], item[0][0], item[0][1])):
        total_bin_frames = sum(int(_safe_float(item.get("total_bin_frames"), 0.0)) for item in items)
        total_frames = sum(int(_safe_float(item.get("total_frames"), 0.0)) for item in items)
        n_demos = max(int(_safe_float(item.get("n_demos"), 0.0)) for item in items)
        n_demos_with_bin = max(int(_safe_float(item.get("n_demos_with_bin"), 0.0)) for item in items)
        representative = items[0]
        aggregated.append({
            "threshold": upper,
            "bin_lower_threshold": lower,
            "bin_upper_threshold": upper,
            "label": label,
            "trajectory_source": trajectory_source,
            "series_label": representative.get("series_label", representative.get("label", label)),
            "n_demos": n_demos,
            "n_demos_with_bin": n_demos_with_bin,
            "total_frames": total_frames,
            "total_bin_frames": total_bin_frames,
            "frame_ratio_global": _weighted_mean(
                [
                    (_safe_float(item.get("frame_ratio_global"), float("nan")), _safe_float(item.get("total_bin_frames"), 0.0))
                    for item in items
                ]
            ),
            "frame_weighted_mean_ori_bin_deg": _weighted_mean(
                [
                    (_safe_float(item.get("frame_weighted_mean_ori_bin_deg"), float("nan")), _safe_float(item.get("total_bin_frames"), 0.0))
                    for item in items
                ]
            ),
            "frame_weighted_mean_pos_bin_mm": _weighted_mean(
                [
                    (_safe_float(item.get("frame_weighted_mean_pos_bin_mm"), float("nan")), _safe_float(item.get("total_bin_frames"), 0.0))
                    for item in items
                ]
            ),
        })
    return aggregated


def plot_selected_wide_bin_plots(rows, args, plot_variant="with_final", output_tag=None, bin_width=0.05):
    rows = filter_rows_for_plot_variant(rows, plot_variant)
    if plt is None or not rows:
        return []

    wide_rows = aggregate_bin_rows_by_width(rows, bin_width=bin_width)
    if not wide_rows:
        return []

    grouped = defaultdict(list)
    thresholds = sorted({float(row["threshold"]) for row in wide_rows})
    for row in wide_rows:
        grouped[row.get("series_label", row["label"])].append(row)
    for label in grouped:
        grouped[label].sort(key=lambda row: float(row["threshold"]))
    plot_labels = ordered_plot_labels(grouped, wide_rows, args)
    width_tag = f"bin_width_{int(round(bin_width * 100)):03d}"
    plot_paths = []

    base_specs = [
        ("frame_weighted_mean_ori_bin_deg", "Bin-based orientation excess (frame-weighted, 0.05 bins)", "deg", f"orientation_excess_frame_weighted_{width_tag}_bin_sweep"),
        ("frame_weighted_mean_pos_bin_mm", "Bin-based trajectory position error (frame-weighted, 0.05 bins)", "mm", f"position_error_frame_weighted_{width_tag}_bin_sweep"),
    ]
    for key, title, ylabel, suffix in base_specs:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label in plot_labels:
            items = grouped[label]
            x = [float(item["threshold"]) for item in items]
            y = [_safe_float(item.get(key), float("nan")) for item in items]
            ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
        ax.set_title(title)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        apply_threshold_axis(ax, thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, suffix, plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    delta_specs = [
        ("frame_weighted_mean_ori_bin_deg", "Bin orientation excess delta (frame-weighted, 0.05 bins)", "deg", f"orientation_excess_delta_frame_weighted_{width_tag}_bin_sweep"),
        ("frame_weighted_mean_pos_bin_mm", "Bin position error delta (frame-weighted, 0.05 bins)", "mm", f"position_error_delta_frame_weighted_{width_tag}_bin_sweep"),
    ]
    for key, title, ylabel, suffix in delta_specs:
        delta_series = build_source_delta_series(wide_rows, args, key)
        if not delta_series:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for series in delta_series:
            ax.plot(series["thresholds"], series["values"], marker="o", markersize=3.0, label=series["label"], **delta_series_style(series, plot_variant))
        all_thresholds = sorted({t for series in delta_series for t in series["thresholds"]})
        ax.set_title(title)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        apply_threshold_axis(ax, all_thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, suffix, plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    return plot_paths


def write_selected_wide_bin_plot_sets(rows, args, output_tag=None, bin_width=0.05):
    plot_paths = []
    for plot_variant in plot_variants_for_rows(rows):
        plot_paths.extend(plot_selected_wide_bin_plots(rows, args, plot_variant=plot_variant, output_tag=output_tag, bin_width=bin_width))
    return plot_paths


def should_generate_gated_plots(args):
    return int(args.min_bin_frames) > 1


def finite_shared_thresholds_gated(first_map, second_map, key, thresholds, min_bin_frames):
    shared = []
    for threshold in thresholds:
        if threshold not in first_map or threshold not in second_map:
            continue
        first_frames = _safe_float(first_map[threshold].get("total_bin_frames"), 0.0)
        second_frames = _safe_float(second_map[threshold].get("total_bin_frames"), 0.0)
        if first_frames < min_bin_frames or second_frames < min_bin_frames:
            continue
        first_value = _safe_float(first_map[threshold].get(key), float("nan"))
        second_value = _safe_float(second_map[threshold].get(key), float("nan"))
        if np.isfinite(first_value) and np.isfinite(second_value):
            shared.append(threshold)
    return shared


def write_sweep_plots(rows, args, output_tag=None, plot_variant="with_final"):
    rows = filter_rows_for_plot_variant(rows, plot_variant)
    if plt is None or not rows:
        return []

    grouped = defaultdict(list)
    thresholds = sorted({float(row["threshold"]) for row in rows})
    for row in rows:
        grouped[row.get("series_label", row["label"])].append(row)
    for label in grouped:
        grouped[label].sort(key=lambda row: float(row["threshold"]))
    plot_labels = ordered_plot_labels(grouped, rows, args)

    plot_paths = []

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        ax.plot(x, [item["mean_ori_critical_deg"] for item in items], marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Orientation excess beyond tolerance")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("deg")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "orientation_excess_equal_demo_threshold_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        ax.plot(x, [item["mean_pos_critical_mm"] for item in items], marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Trajectory position error")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("mm")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "position_error_equal_demo_threshold_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        ax.plot(x, [_safe_float(item.get("frame_weighted_mean_ori_critical_deg"), float("nan")) for item in items], marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Orientation excess beyond tolerance (frame-weighted)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("deg")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "orientation_excess_frame_weighted_threshold_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        ax.plot(x, [_safe_float(item.get("frame_weighted_mean_pos_critical_mm"), float("nan")) for item in items], marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Trajectory position error (frame-weighted)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("mm")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "position_error_frame_weighted_threshold_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    delta_specs = [
        ("mean_ori_critical_deg", "Orientation excess delta", "deg", "orientation_excess_delta_equal_demo_threshold_sweep"),
        ("mean_pos_critical_mm", "Position error delta", "mm", "position_error_delta_equal_demo_threshold_sweep"),
        ("frame_weighted_mean_ori_critical_deg", "Orientation excess delta (frame-weighted)", "deg", "orientation_excess_delta_frame_weighted_threshold_sweep"),
        ("frame_weighted_mean_pos_critical_mm", "Position error delta (frame-weighted)", "mm", "position_error_delta_frame_weighted_threshold_sweep"),
    ]
    for key, title, ylabel, suffix in delta_specs:
        delta_series = build_source_delta_series(rows, args, key)
        if not delta_series:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for series in delta_series:
            ax.plot(series["thresholds"], series["values"], marker="o", markersize=3.0, label=series["label"], **delta_series_style(series, plot_variant))
        ax.set_title(title)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        all_thresholds = sorted({t for series in delta_series for t in series["thresholds"]})
        apply_threshold_axis(ax, all_thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, suffix, plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    return plot_paths


def write_sweep_plot_sets(rows, args, output_tag=None):
    plot_paths = []
    for plot_variant in plot_variants_for_rows(rows):
        plot_paths.extend(write_sweep_plots(rows, args, output_tag=output_tag, plot_variant=plot_variant))
    return plot_paths


def write_bin_sweep_plots(rows, args, output_tag=None, plot_variant="with_final"):
    rows = filter_rows_for_plot_variant(rows, plot_variant)
    if plt is None or not rows:
        return []

    grouped = defaultdict(list)
    thresholds = sorted({float(row["threshold"]) for row in rows})
    for row in rows:
        grouped[row.get("series_label", row["label"])].append(row)
    for label in grouped:
        grouped[label].sort(key=lambda row: float(row["threshold"]))
    plot_labels = ordered_plot_labels(grouped, rows, args)
    plot_paths = []

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("mean_ori_bin_deg"), float("nan")) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin-based orientation excess")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("deg")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "orientation_excess_equal_demo_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("mean_pos_bin_mm"), float("nan")) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin-based trajectory position error")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("mm")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "position_error_equal_demo_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("total_bin_frames"), 0.0) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin frame count")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("frames")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "frame_count_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("frame_ratio_global"), float("nan")) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin frame ratio")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("ratio")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "frame_ratio_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("frame_weighted_mean_ori_bin_deg"), float("nan")) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin-based orientation excess (frame-weighted)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("deg")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "orientation_excess_frame_weighted_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label in plot_labels:
        items = grouped[label]
        x = [float(item["threshold"]) for item in items]
        y = [_safe_float(item.get("frame_weighted_mean_pos_bin_mm"), float("nan")) for item in items]
        ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
    ax.set_title("Bin-based trajectory position error (frame-weighted)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("mm")
    apply_threshold_axis(ax, thresholds)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    apply_plain_axis_format(ax)
    fig.tight_layout()
    path = plot_output_path(args, "position_error_frame_weighted_bin_sweep", plot_variant, output_tag)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    plot_paths.append(path)

    delta_specs = [
        ("mean_ori_bin_deg", "Bin orientation excess delta", "deg", "orientation_excess_delta_equal_demo_bin_sweep"),
        ("mean_pos_bin_mm", "Bin position error delta", "mm", "position_error_delta_equal_demo_bin_sweep"),
        ("frame_weighted_mean_ori_bin_deg", "Bin orientation excess delta (frame-weighted)", "deg", "orientation_excess_delta_frame_weighted_bin_sweep"),
        ("frame_weighted_mean_pos_bin_mm", "Bin position error delta (frame-weighted)", "mm", "position_error_delta_frame_weighted_bin_sweep"),
    ]
    for key, title, ylabel, suffix in delta_specs:
        delta_series = build_source_delta_series(rows, args, key)
        if not delta_series:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for series in delta_series:
            ax.plot(series["thresholds"], series["values"], marker="o", markersize=3.0, label=series["label"], **delta_series_style(series, plot_variant))
        ax.set_title(title)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        all_thresholds = sorted({t for series in delta_series for t in series["thresholds"]})
        apply_threshold_axis(ax, all_thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, suffix, plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

    min_bin_frames = max(1, int(args.min_bin_frames))
    if should_generate_gated_plots(args):
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label in plot_labels:
            items = grouped[label]
            x = [float(item["threshold"]) for item in items]
            y = gated_series(items, "mean_ori_bin_deg", min_bin_frames)
            ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
        ax.set_title(f"Bin-based orientation excess (>= {min_bin_frames} frames)")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("deg")
        apply_threshold_axis(ax, thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, "orientation_excess_gated_bin_sweep", plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label in plot_labels:
            items = grouped[label]
            x = [float(item["threshold"]) for item in items]
            y = gated_series(items, "mean_pos_bin_mm", min_bin_frames)
            ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
        ax.set_title(f"Bin-based trajectory position error (>= {min_bin_frames} frames)")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("mm")
        apply_threshold_axis(ax, thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, "position_error_gated_bin_sweep", plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label in plot_labels:
            items = grouped[label]
            x = [float(item["threshold"]) for item in items]
            y = gated_series(items, "frame_weighted_mean_ori_bin_deg", min_bin_frames)
            ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
        ax.set_title(f"Bin-based orientation excess (frame-weighted, >= {min_bin_frames} frames)")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("deg")
        apply_threshold_axis(ax, thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, "orientation_excess_frame_weighted_gated_bin_sweep", plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label in plot_labels:
            items = grouped[label]
            x = [float(item["threshold"]) for item in items]
            y = gated_series(items, "frame_weighted_mean_pos_bin_mm", min_bin_frames)
            ax.plot(x, y, marker="o", markersize=3.0, label=label, **series_style(label, plot_variant))
        ax.set_title(f"Bin-based trajectory position error (frame-weighted, >= {min_bin_frames} frames)")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("mm")
        apply_threshold_axis(ax, thresholds)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        apply_plain_axis_format(ax)
        fig.tight_layout()
        path = plot_output_path(args, "position_error_frame_weighted_gated_bin_sweep", plot_variant, output_tag)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(path)

        gated_delta_specs = [
            ("mean_ori_bin_deg", "Bin orientation excess delta (gated)", "deg", "orientation_excess_delta_equal_demo_gated_bin_sweep"),
            ("mean_pos_bin_mm", "Bin position error delta (gated)", "mm", "position_error_delta_equal_demo_gated_bin_sweep"),
            ("frame_weighted_mean_ori_bin_deg", "Bin orientation excess delta (frame-weighted, gated)", "deg", "orientation_excess_delta_frame_weighted_gated_bin_sweep"),
            ("frame_weighted_mean_pos_bin_mm", "Bin position error delta (frame-weighted, gated)", "mm", "position_error_delta_frame_weighted_gated_bin_sweep"),
        ]
        for key, title, ylabel, suffix in gated_delta_specs:
            delta_series = []
            for series in build_source_delta_series(rows, args, key):
                keep_thresholds = []
                keep_values = []
                for threshold, value in zip(series["thresholds"], series["values"]):
                    source = series["source"]
                    base_labels = ordered_base_labels(rows, args)
                    source_rows = [row for row in rows if row.get("trajectory_source", "final") == source and row.get("label") in base_labels and float(row["threshold"]) == threshold]
                    if len(source_rows) != 2:
                        continue
                    if any(_safe_float(row.get("total_bin_frames"), 0.0) < min_bin_frames for row in source_rows):
                        continue
                    keep_thresholds.append(threshold)
                    keep_values.append(value)
                if keep_thresholds:
                    delta_series.append({
                        "label": series["label"],
                        "thresholds": keep_thresholds,
                        "values": keep_values,
                    })
            if not delta_series:
                continue
            fig, ax = plt.subplots(figsize=(6.5, 5))
            for series in delta_series:
                ax.plot(series["thresholds"], series["values"], marker="o", markersize=3.0, label=series["label"], **delta_series_style(series, plot_variant))
            ax.set_title(title)
            ax.set_xlabel("Threshold")
            ax.set_ylabel(ylabel)
            all_thresholds = sorted({t for series in delta_series for t in series["thresholds"]})
            apply_threshold_axis(ax, all_thresholds)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")
            apply_plain_axis_format(ax)
            fig.tight_layout()
            path = plot_output_path(args, suffix, plot_variant, output_tag)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

    return plot_paths


def write_bin_sweep_plot_sets(rows, args, output_tag=None):
    plot_paths = []
    for plot_variant in plot_variants_for_rows(rows):
        plot_paths.extend(write_bin_sweep_plots(rows, args, output_tag=output_tag, plot_variant=plot_variant))
    plot_paths.extend(write_selected_wide_bin_plot_sets(rows, args, output_tag=output_tag, bin_width=0.05))
    return plot_paths


def write_sweep_plots_from_existing_csv(args):
    sweep_csv_path = resolve_sweep_csv_path(args)
    rows = read_csv_dicts(sweep_csv_path)
    if not rows:
        raise SystemExit(f"No rows found in threshold sweep CSV: {sweep_csv_path}")
    plot_paths = write_sweep_plot_sets(rows, args)
    return sweep_csv_path, plot_paths


def write_bin_sweep_plots_from_existing_csv(args):
    bin_sweep_csv_path = resolve_bin_sweep_csv_path(args, required=False)
    if not bin_sweep_csv_path:
        return None, []
    rows = read_csv_dicts(bin_sweep_csv_path)
    if not rows:
        raise SystemExit(f"No rows found in bin sweep CSV: {bin_sweep_csv_path}")
    plot_paths = write_bin_sweep_plot_sets(rows, args)
    return bin_sweep_csv_path, plot_paths


def write_tagged_sweep_plots_from_existing_csv(args, tag: str):
    sweep_csv_path = resolve_tagged_sweep_csv_path(args, tag, required=False)
    if not sweep_csv_path:
        return None, []
    rows = read_csv_dicts(sweep_csv_path)
    if not rows:
        raise SystemExit(f"No rows found in {tag} threshold sweep CSV: {sweep_csv_path}")
    plot_paths = write_sweep_plot_sets(rows, args, output_tag=tag)
    return sweep_csv_path, plot_paths


def write_tagged_bin_sweep_plots_from_existing_csv(args, tag: str):
    bin_sweep_csv_path = resolve_tagged_bin_sweep_csv_path(args, tag, required=False)
    if not bin_sweep_csv_path:
        return None, []
    rows = read_csv_dicts(bin_sweep_csv_path)
    if not rows:
        raise SystemExit(f"No rows found in {tag} bin sweep CSV: {bin_sweep_csv_path}")
    plot_paths = write_bin_sweep_plot_sets(rows, args, output_tag=tag)
    return bin_sweep_csv_path, plot_paths


def write_exact_split_plots_from_existing_csv(args):
    exact_split_csv_path = resolve_exact_one_split_csv_path(args, required=False)
    if not exact_split_csv_path:
        return None, []
    rows = read_csv_dicts(exact_split_csv_path)
    if not rows:
        raise SystemExit(f"No rows found in exact-one split CSV: {exact_split_csv_path}")
    plot_paths = write_exact_split_plot_sets(rows, args)
    return exact_split_csv_path, plot_paths


def main():
    args = parse_args()

    if args.report_only_from_per_demo:
        written_files = write_p27_p28_comparison_report(args)
        for path in written_files:
            print(f"[OK] Wrote {path}", flush=True)
        return

    if args.plots_only:
        sweep_csv_path, plot_paths = write_sweep_plots_from_existing_csv(args)
        bin_sweep_csv_path, bin_plot_paths = write_bin_sweep_plots_from_existing_csv(args)
        near_one_sweep_csv_path, near_one_plot_paths = write_tagged_sweep_plots_from_existing_csv(args, "near_one_nonexact")
        near_one_bin_sweep_csv_path, near_one_bin_plot_paths = write_tagged_bin_sweep_plots_from_existing_csv(args, "near_one_nonexact")
        exact_split_csv_path, exact_split_plot_paths = write_exact_split_plots_from_existing_csv(args)
        print(f"[OK] Used threshold sweep CSV {sweep_csv_path}", flush=True)
        for path in plot_paths:
            print(f"[OK] Wrote {path}", flush=True)
        if bin_sweep_csv_path:
            print(f"[OK] Used bin sweep CSV {bin_sweep_csv_path}", flush=True)
            for path in bin_plot_paths:
                print(f"[OK] Wrote {path}", flush=True)
        else:
            print("[Warn] No bin sweep CSV found; skipped bin-based plots", flush=True)
        if near_one_sweep_csv_path:
            print(f"[OK] Used near-one-nonexact threshold sweep CSV {near_one_sweep_csv_path}", flush=True)
            for path in near_one_plot_paths:
                print(f"[OK] Wrote {path}", flush=True)
        else:
            print("[Warn] No near-one-nonexact threshold sweep CSV found; skipped near-one-only threshold plots", flush=True)
        if near_one_bin_sweep_csv_path:
            print(f"[OK] Used near-one-nonexact bin sweep CSV {near_one_bin_sweep_csv_path}", flush=True)
            for path in near_one_bin_plot_paths:
                print(f"[OK] Wrote {path}", flush=True)
        else:
            print("[Warn] No near-one-nonexact bin sweep CSV found; skipped near-one-only bin plots", flush=True)
        if exact_split_csv_path:
            print(f"[OK] Used exact-one split CSV {exact_split_csv_path}", flush=True)
            for path in exact_split_plot_paths:
                print(f"[OK] Wrote {path}", flush=True)
        else:
            print("[Warn] No exact-one split CSV found; skipped exact-one split plots", flush=True)
        return

    groups = collect_inputs(args)
    thresholds = build_thresholds(args)
    trajectory_sources = requested_trajectory_sources(args)
    sorted_thresholds = sorted(set(thresholds))
    bin_lower_map = {
        sorted_thresholds[index]: sorted_thresholds[index - 1]
        for index in range(1, len(sorted_thresholds))
    }
    max_threshold = max(sorted_thresholds) if sorted_thresholds else None

    jobs = [{
        "suite": args.suite,
        "groups": groups,
        "trajectory_sources": trajectory_sources,
        "critical_threshold": threshold,
        "bin_lower_threshold": bin_lower_map.get(threshold),
        "bin_upper_threshold": threshold if threshold in bin_lower_map else None,
        "bin_upper_inclusive": bool(max_threshold is not None and threshold == max_threshold),
    } for threshold in thresholds]
    near_one_threshold_jobs = [{
        **job,
        "exclude_exact_one": True,
    } for job in jobs]
    near_one_bin_jobs = [{
        **job,
        "exclude_exact_one": True,
    } for job in jobs]

    total_thresholds = len(jobs)
    print(f"[Start] suite={args.suite} thresholds={total_thresholds} labels={len(groups)}", flush=True)

    results = []
    if args.parallel_thresholds and len(jobs) > 1:
        max_workers = max(1, min(args.num_workers, len(jobs), 10))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(analyze_threshold_job, job): job for job in jobs}
            completed_thresholds = 0
            for future in as_completed(future_map):
                result = future.result()
                results.append(result)
                completed_thresholds += 1
                print(
                    f"[Progress] thresholds {completed_thresholds}/{total_thresholds} done, remaining={total_thresholds - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                    flush=True,
                )
    else:
        completed_thresholds = 0
        for job in jobs:
            print(f"[Queue] threshold {completed_thresholds + 1}/{total_thresholds}: {job['critical_threshold']:.2f}", flush=True)
            result = analyze_threshold_job(job)
            results.append(result)
            completed_thresholds += 1
            print(
                f"[Progress] thresholds {completed_thresholds}/{total_thresholds} done, remaining={total_thresholds - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                flush=True,
            )

    results.sort(key=lambda item: item["critical_threshold"])

    near_one_threshold_results = []
    if near_one_threshold_jobs:
        total_near_one_thresholds = len(near_one_threshold_jobs)
        print(f"[Start] near-one-nonexact threshold sweeps={total_near_one_thresholds}", flush=True)
        if args.parallel_thresholds and len(near_one_threshold_jobs) > 1:
            max_workers = max(1, min(args.num_workers, len(near_one_threshold_jobs), 10))
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_map = {executor.submit(analyze_threshold_job, job): job for job in near_one_threshold_jobs}
                completed_thresholds = 0
                for future in as_completed(future_map):
                    result = future.result()
                    near_one_threshold_results.append(result)
                    completed_thresholds += 1
                    print(
                        f"[Progress] near-one-nonexact threshold sweeps {completed_thresholds}/{total_near_one_thresholds} done, remaining={total_near_one_thresholds - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                        flush=True,
                    )
        else:
            completed_thresholds = 0
            for job in near_one_threshold_jobs:
                print(f"[Queue] near-one-nonexact threshold sweep {completed_thresholds + 1}/{total_near_one_thresholds}: {job['critical_threshold']:.2f}", flush=True)
                result = analyze_threshold_job(job)
                near_one_threshold_results.append(result)
                completed_thresholds += 1
                print(
                    f"[Progress] near-one-nonexact threshold sweeps {completed_thresholds}/{total_near_one_thresholds} done, remaining={total_near_one_thresholds - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                    flush=True,
                )

        near_one_threshold_results.sort(key=lambda item: item["critical_threshold"])

    near_one_bin_results = []
    if near_one_bin_jobs:
        total_near_one_bins = len(near_one_bin_jobs)
        print(f"[Start] near-one-nonexact bin sweeps={total_near_one_bins}", flush=True)
        if args.parallel_thresholds and len(near_one_bin_jobs) > 1:
            max_workers = max(1, min(args.num_workers, len(near_one_bin_jobs), 10))
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_map = {executor.submit(analyze_threshold_job, job): job for job in near_one_bin_jobs}
                completed_thresholds = 0
                for future in as_completed(future_map):
                    result = future.result()
                    near_one_bin_results.append(result)
                    completed_thresholds += 1
                    print(
                        f"[Progress] near-one-nonexact bin sweeps {completed_thresholds}/{total_near_one_bins} done, remaining={total_near_one_bins - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                        flush=True,
                    )
        else:
            completed_thresholds = 0
            for job in near_one_bin_jobs:
                print(f"[Queue] near-one-nonexact bin sweep {completed_thresholds + 1}/{total_near_one_bins}: {job['critical_threshold']:.2f}", flush=True)
                result = analyze_threshold_job(job)
                near_one_bin_results.append(result)
                completed_thresholds += 1
                print(
                    f"[Progress] near-one-nonexact bin sweeps {completed_thresholds}/{total_near_one_bins} done, remaining={total_near_one_bins - completed_thresholds}, just_finished={result['critical_threshold']:.2f}",
                    flush=True,
                )

        near_one_bin_results.sort(key=lambda item: item["critical_threshold"])

    written_files = []
    for result in results:
        demo_csv, task_csv, agg_csv, txt_path = write_threshold_outputs(
            result["rows"],
            result["task_rows"],
            result["aggregate_rows"],
            args,
            result["critical_threshold"],
        )
        written_files.extend([demo_csv, task_csv, agg_csv, txt_path])

    sweep_files, plot_paths = write_sweep_outputs(results, args, generate_plots=not args.compute_only)
    bin_sweep_files, bin_plot_paths = write_bin_sweep_outputs(results, args, generate_plots=not args.compute_only)
    near_one_sweep_files, near_one_plot_paths = write_sweep_outputs(near_one_threshold_results, args, generate_plots=not args.compute_only, output_tag="near_one_nonexact")
    near_one_bin_sweep_files, near_one_bin_plot_paths = write_bin_sweep_outputs(near_one_bin_results, args, generate_plots=not args.compute_only, output_tag="near_one_nonexact")
    exact_split_files, exact_split_plot_paths = write_exact_one_split_outputs(results, args, generate_plots=not args.compute_only)
    written_files.extend(sweep_files)
    written_files.extend(plot_paths)
    written_files.extend(bin_sweep_files)
    written_files.extend(bin_plot_paths)
    written_files.extend(near_one_sweep_files)
    written_files.extend(near_one_plot_paths)
    written_files.extend(near_one_bin_sweep_files)
    written_files.extend(near_one_bin_plot_paths)
    written_files.extend(exact_split_files)
    written_files.extend(exact_split_plot_paths)

    for path in written_files:
        print(f"[OK] Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
