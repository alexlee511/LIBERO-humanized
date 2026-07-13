#!/usr/bin/env python3
"""Analyze controller trackability across four humanized trajectory variants.

This script compares each variant's humanized target trajectory against its own
humanized simulation replay:
  - joint_states_human  vs joint_states_sim
  - FK(joint_states_human) vs FK(joint_states_sim) for TCP position/orientation

Outputs:
  - per-demo CSV
  - per-task CSV
  - overall summary CSV
  - discussion TXT
  - plots/ with four-variant comparisons
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
sys.path.insert(0, os.path.join(DIR, ".."))

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import OffScreenRenderEnv


VARIANT_SPECS = [
    {
        "key": "none",
        "label": "None",
        "root": os.path.join(DIR, "result/humanized_npz/libero_10_humanized_v20p27_cs-none"),
        "success_rate": 33.0,
    },
    {
        "key": "cap",
        "label": "Delta cap only",
        "root": os.path.join(DIR, "result/humanized_npz/libero_10_humanized_v20p27_cs-cap"),
        "success_rate": 79.8,
    },
    {
        "key": "smooth",
        "label": "Gaussian smoothing only",
        "root": os.path.join(DIR, "result/humanized_npz/libero_10_humanized_v20p27_cs-smooth"),
        "success_rate": 67.2,
    },
    {
        "key": "cap_smooth",
        "label": "Delta cap + Gaussian smoothing",
        "root": os.path.join(DIR, "result/humanized_npz/libero_10_humanized"),
        "success_rate": 88.8,
    },
]

TCP_SITE_NAMES = ["gripper0_grip_site", "gripper0_eef"]
BAR_COLORS = ["#7a8da1", "#d17c38", "#4f9c7d", "#7a5aa6"]
DEFAULT_ANALYSIS_DIR = os.path.join(DIR, "result/controller_track_analyze")


@dataclass
class TaskModel:
    env: OffScreenRenderEnv
    model: object
    data: object
    site_id: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        default=os.path.join(DIR, "result/controller_track_analyze"),
        help="Directory for CSV/TXT outputs and plots.",
    )
    parser.add_argument(
        "--suite",
        default="libero_10",
        help="Benchmark suite name.",
    )
    parser.add_argument(
        "--max_demos_per_task",
        type=int,
        default=0,
        help="Optional cap for quick validation; 0 means use all demos.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task folder names without the trailing _demo.",
    )
    parser.add_argument(
        "--plots_only",
        action="store_true",
        help="Skip metric recomputation and regenerate plots from controller_track_overall.csv.",
    )
    return parser.parse_args()


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = rot_a @ rot_b.T
    cosine = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def metric_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def metric_rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0


def metric_p95(values: np.ndarray) -> float:
    return float(np.percentile(values, 95)) if values.size else 0.0


def discover_task_dirs(variant_root: str) -> List[str]:
    task_dirs = []
    for name in sorted(os.listdir(variant_root)):
        full_path = os.path.join(variant_root, name)
        if not os.path.isdir(full_path):
            continue
        if name in {"aggregate", "logs"}:
            continue
        if name.endswith("_demo"):
            task_dirs.append(name)
    return task_dirs


def build_task_bddl_map(suite: str) -> Dict[str, str]:
    benchmark = get_benchmark(suite)()
    mapping = {}
    for index, task_name in enumerate(benchmark.get_task_names()):
        bddl_path = benchmark.get_task_bddl_file_path(index)
        key = os.path.splitext(os.path.basename(bddl_path))[0]
        mapping[key] = bddl_path
    return mapping


def create_task_model(bddl_path: str) -> TaskModel:
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        gripper_types="default",
        has_renderer=False,
        has_offscreen_renderer=False,
        control_freq=20,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        use_camera_obs=False,
    )
    env.reset()

    if hasattr(env.sim.model, "_model"):
        model = env.sim.model._model
        data = env.sim.data._data
    else:
        model = env.sim.model
        data = env.sim.data

    site_id = None
    for site_name in TCP_SITE_NAMES:
        try:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id >= 0:
                break
        except Exception:
            continue
    if site_id is None or site_id < 0:
        env.close()
        raise RuntimeError(f"Unable to find TCP site in {bddl_path}")

    return TaskModel(env=env, model=model, data=data, site_id=site_id)


def fk_tcp_trajectory(task_model: TaskModel, joint_states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    count = joint_states.shape[0]
    tcp_pos = np.zeros((count, 3), dtype=np.float64)
    tcp_rot = np.zeros((count, 3, 3), dtype=np.float64)
    saved_qpos = task_model.data.qpos.copy()

    for index in range(count):
        task_model.data.qpos[:] = saved_qpos
        task_model.data.qpos[:7] = joint_states[index]
        mujoco.mj_fwdPosition(task_model.model, task_model.data)
        tcp_pos[index] = task_model.data.site_xpos[task_model.site_id].copy()
        tcp_rot[index] = task_model.data.site_xmat[task_model.site_id].reshape(3, 3).copy()

    task_model.data.qpos[:] = saved_qpos
    mujoco.mj_fwdPosition(task_model.model, task_model.data)
    return tcp_pos, tcp_rot


def iter_demo_dirs(task_dir: str, max_demos_per_task: int) -> Iterable[str]:
    humanized_demo_dir = os.path.join(task_dir, "humanized_demo")
    if not os.path.isdir(humanized_demo_dir):
        return []
    demo_names = [
        name for name in sorted(os.listdir(humanized_demo_dir))
        if os.path.isdir(os.path.join(humanized_demo_dir, name)) and name.startswith("demo_")
    ]
    if max_demos_per_task > 0:
        demo_names = demo_names[:max_demos_per_task]
    return [os.path.join(humanized_demo_dir, name) for name in demo_names]


def summarize_joint_errors(joint_error_deg: np.ndarray) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    combined = np.mean(joint_error_deg, axis=1)
    summary["joint_combined_mean_deg"] = metric_mean(combined)
    summary["joint_combined_rms_deg"] = metric_rms(combined)
    summary["joint_combined_p95_deg"] = metric_p95(combined)
    summary["joint_combined_max_deg"] = float(np.max(combined)) if combined.size else 0.0
    for joint_index in range(joint_error_deg.shape[1]):
        values = joint_error_deg[:, joint_index]
        prefix = f"joint_{joint_index + 1}"
        summary[f"{prefix}_mean_deg"] = metric_mean(values)
        summary[f"{prefix}_rms_deg"] = metric_rms(values)
        summary[f"{prefix}_p95_deg"] = metric_p95(values)
        summary[f"{prefix}_max_deg"] = float(np.max(values)) if values.size else 0.0
    return summary


def analyze_demo(task_model: TaskModel, humanized_npz_path: str, sim_npz_path: str) -> Dict[str, float]:
    humanized = np.load(humanized_npz_path, allow_pickle=True)
    sim = np.load(sim_npz_path, allow_pickle=True)

    joint_target = np.asarray(humanized["joint_states_human"], dtype=np.float64)
    joint_sim = np.asarray(sim["joint_states_sim"], dtype=np.float64)
    total_frames = min(len(joint_target), len(joint_sim))
    joint_target = joint_target[:total_frames]
    joint_sim = joint_sim[:total_frames]

    tcp_target_pos, tcp_target_rot = fk_tcp_trajectory(task_model, joint_target)
    tcp_sim_pos, tcp_sim_rot = fk_tcp_trajectory(task_model, joint_sim)

    tcp_pos_err_mm = np.linalg.norm(tcp_sim_pos - tcp_target_pos, axis=1) * 1000.0
    tcp_ori_err_deg = np.array(
        [rotation_angle_deg(tcp_sim_rot[i], tcp_target_rot[i]) for i in range(total_frames)],
        dtype=np.float64,
    )
    joint_err_deg = np.degrees(np.abs(joint_sim - joint_target))

    demo_summary: Dict[str, float] = {
        "demo_idx": int(np.asarray(humanized["demo_idx"]).item()),
        "n_frames": int(total_frames),
        "task_success": int(bool(np.asarray(sim["task_success"]).item())),
        "task_success_step": int(np.asarray(sim["task_success_step"]).item()),
        "tcp_pos_mean_mm": metric_mean(tcp_pos_err_mm),
        "tcp_pos_rms_mm": metric_rms(tcp_pos_err_mm),
        "tcp_pos_p95_mm": metric_p95(tcp_pos_err_mm),
        "tcp_pos_max_mm": float(np.max(tcp_pos_err_mm)) if tcp_pos_err_mm.size else 0.0,
        "tcp_ori_mean_deg": metric_mean(tcp_ori_err_deg),
        "tcp_ori_rms_deg": metric_rms(tcp_ori_err_deg),
        "tcp_ori_p95_deg": metric_p95(tcp_ori_err_deg),
        "tcp_ori_max_deg": float(np.max(tcp_ori_err_deg)) if tcp_ori_err_deg.size else 0.0,
    }
    demo_summary.update(summarize_joint_errors(joint_err_deg))
    return demo_summary


def aggregate_rows(rows: List[Dict[str, float]], key_fields: Dict[str, str]) -> Dict[str, float]:
    if not rows:
        raise ValueError("Cannot aggregate empty rows")

    numeric_keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float, np.integer, np.floating)) and key not in key_fields
    ]
    aggregated: Dict[str, float] = dict(key_fields)
    aggregated["n_demos"] = len(rows)
    aggregated["total_frames"] = int(sum(int(row["n_frames"]) for row in rows))

    for key in numeric_keys:
        if key in {"demo_idx", "task_success_step", "n_frames"}:
            continue
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        aggregated[key] = float(np.mean(values))

    aggregated["success_rate_pct"] = float(100.0 * np.mean([float(row["task_success"]) for row in rows]))
    return aggregated


def write_csv(path: str, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            parsed_row: Dict[str, object] = {}
            for key, value in raw_row.items():
                if value is None:
                    parsed_row[key] = value
                    continue
                try:
                    parsed_row[key] = int(value)
                    continue
                except ValueError:
                    pass
                try:
                    parsed_row[key] = float(value)
                    continue
                except ValueError:
                    parsed_row[key] = value
            rows.append(parsed_row)
    return rows


def annotate_bars(ax: plt.Axes, bars, value_format: str = "{:.3f}") -> None:
    heights = [bar.get_height() for bar in bars]
    if not heights:
        return
    max_height = max(heights)
    offset = 0.03 * max_height if max_height > 0 else 0.02
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + offset,
            value_format.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=0,
        )


def add_bar_headroom(ax: plt.Axes, values: List[float], top_padding_ratio: float = 0.16) -> None:
    if not values:
        return
    max_value = max(values)
    if max_value <= 0:
        ax.set_ylim(0.0, 1.0)
        return
    ax.set_ylim(0.0, max_value * (1.0 + top_padding_ratio))


def plot_variant_metric(overall_rows: List[Dict[str, float]], metric_key: str, ylabel: str, title: str, output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    values = [row[metric_key] for row in overall_rows]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, values, color=BAR_COLORS[: len(labels)], edgecolor="black", linewidth=0.8)
    add_bar_headroom(plt.gca(), values)
    annotate_bars(plt.gca(), bars)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=12, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_all_joints(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True)
    axes = axes.flatten()

    for joint_index in range(7):
        values = [row[f"joint_{joint_index + 1}_mean_deg"] for row in overall_rows]
        ax = axes[joint_index]
        bars = ax.bar(labels, values, color=BAR_COLORS[: len(labels)], edgecolor="black", linewidth=0.8)
        add_bar_headroom(ax, values)
        annotate_bars(ax, bars)
        ax.set_title(f"Joint {joint_index + 1} mean tracking error")
        ax.set_ylabel("deg")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", rotation=12)

    axes[7].axis("off")
    fig.suptitle("Seven-joint angle tracking error comparison", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_individual_joints(overall_rows: List[Dict[str, float]], output_dir: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    for joint_index in range(7):
        values = [row[f"joint_{joint_index + 1}_mean_deg"] for row in overall_rows]
        plt.figure(figsize=(8, 4.5))
        bars = plt.bar(labels, values, color=BAR_COLORS[: len(labels)], edgecolor="black", linewidth=0.8)
        add_bar_headroom(plt.gca(), values)
        annotate_bars(plt.gca(), bars)
        plt.ylabel("Mean abs error (deg)")
        plt.title(f"Joint {joint_index + 1} tracking error comparison")
        plt.xticks(rotation=12, ha="right")
        plt.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"joint_{joint_index + 1}_tracking_error_comparison.png"), dpi=180)
        plt.close()


def plot_success_vs_tracking(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    success = [row["expected_replay_sr_pct"] for row in overall_rows]
    tracking = [row["joint_combined_mean_deg"] for row in overall_rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(labels))
    width = 0.42

    success_bars = ax1.bar(positions - width / 2, success, width=width, color="tab:blue", label="Success rate (%)")
    ax1.set_ylim(0, 110)
    ax1.set_yticks(np.arange(0, 101, 20))
    annotate_bars(ax1, success_bars, "{:.1f}")
    ax1.set_ylabel("Replay success rate (%)")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    tracking_bars = ax2.bar(positions + width / 2, tracking, width=width, color="tab:red", label="Joint tracking error (deg)")
    add_bar_headroom(ax2, tracking, top_padding_ratio=0.38)
    annotate_bars(ax2, tracking_bars)
    ax2.set_ylabel("Combined joint tracking error (deg)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=True,
    )
    plt.title("Replay success rate vs combined joint tracking error")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_success_vs_tcp_position(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    success = [row["expected_replay_sr_pct"] for row in overall_rows]
    tcp_position = [row["tcp_pos_mean_mm"] for row in overall_rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(labels))
    width = 0.42

    success_bars = ax1.bar(positions - width / 2, success, width=width, color="tab:blue", label="Success rate (%)")
    ax1.set_ylim(0, 110)
    ax1.set_yticks(np.arange(0, 101, 20))
    annotate_bars(ax1, success_bars, "{:.1f}")
    ax1.set_ylabel("Replay success rate (%)")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    tcp_bars = ax2.bar(positions + width / 2, tcp_position, width=width, color="tab:orange", label="TCP position error (mm)")
    add_bar_headroom(ax2, tcp_position, top_padding_ratio=0.38)
    annotate_bars(ax2, tcp_bars)
    ax2.set_ylabel("TCP position error (mm)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=True,
    )
    plt.title("Replay success rate vs TCP position error")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_success_vs_tcp_max_position(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    success = [row["expected_replay_sr_pct"] for row in overall_rows]
    tcp_position_max = [row["tcp_pos_max_mm"] for row in overall_rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(labels))
    width = 0.42

    success_bars = ax1.bar(positions - width / 2, success, width=width, color="tab:blue", label="Success rate (%)")
    ax1.set_ylim(0, 110)
    ax1.set_yticks(np.arange(0, 101, 20))
    annotate_bars(ax1, success_bars, "{:.1f}")
    ax1.set_ylabel("Replay success rate (%)")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    tcp_bars = ax2.bar(positions + width / 2, tcp_position_max, width=width, color="tab:green", label="TCP max position error (mm)")
    add_bar_headroom(ax2, tcp_position_max, top_padding_ratio=0.38)
    annotate_bars(ax2, tcp_bars)
    ax2.set_ylabel("TCP max position error (mm)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=True,
    )
    plt.title("Replay success rate vs TCP max position error")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_success_vs_tracking_and_tcp_position(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    success = [row["expected_replay_sr_pct"] for row in overall_rows]
    tracking = [row["joint_combined_mean_deg"] for row in overall_rows]
    tcp_position = [row["tcp_pos_mean_mm"] for row in overall_rows]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(labels))
    width = 0.24

    success_bars = ax1.bar(positions - width, success, width=width, color="tab:blue", label="Success rate (%)")
    ax1.set_ylim(0, 110)
    ax1.set_yticks([])
    annotate_bars(ax1, success_bars, "{:.1f}")
    ax1.set_ylabel("")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    tracking_bars = ax2.bar(positions, tracking, width=width, color="tab:red", label="Joint tracking error (deg)")
    add_bar_headroom(ax2, tracking, top_padding_ratio=0.38)
    annotate_bars(ax2, tracking_bars)
    ax2.set_ylabel("")
    ax2.set_yticks([])
    ax2.tick_params(right=False, labelright=False)

    ax3 = ax1.twinx()
    ax3.spines["right"].set_position(("outward", 48))
    tcp_bars = ax3.bar(positions + width, tcp_position, width=width, color="tab:orange", label="TCP position error (mm)")
    add_bar_headroom(ax3, tcp_position, top_padding_ratio=0.38)
    annotate_bars(ax3, tcp_bars)
    ax3.set_ylabel("")
    ax3.set_yticks([])
    ax3.tick_params(right=False, labelright=False)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles3, labels3 = ax3.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2 + handles3,
        labels1 + labels2 + labels3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
    )
    plt.title("Replay success rate vs joint tracking error vs TCP position error")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_joint_tcp_mean_max_comparison(overall_rows: List[Dict[str, float]], output_path: str) -> None:
    labels = [row["variant_label"] for row in overall_rows]
    success = [row["expected_replay_sr_pct"] for row in overall_rows]
    joint_mean = [row["joint_combined_mean_deg"] for row in overall_rows]
    joint_max = [row["joint_combined_max_deg"] for row in overall_rows]
    tcp_mean = [row["tcp_pos_mean_mm"] for row in overall_rows]
    tcp_max = [row["tcp_pos_max_mm"] for row in overall_rows]

    positions = np.arange(len(labels))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=False)

    joint_ax = axes[0]
    joint_success_bars = joint_ax.bar(positions - width, success, width=width, color="tab:blue", label="Success rate (%)")
    joint_ax.set_ylim(0, 110)
    joint_ax.set_yticks(np.arange(0, 101, 20))
    annotate_bars(joint_ax, joint_success_bars, "{:.1f}")
    joint_ax.set_title("Joint Tracking Error")
    joint_ax.set_ylabel("Success rate (%)")
    joint_ax.set_xticks(positions)
    joint_ax.set_xticklabels(labels, rotation=12, ha="right")
    joint_ax.grid(axis="y", linestyle="--", alpha=0.35)

    joint_ax2 = joint_ax.twinx()
    joint_mean_bars = joint_ax2.bar(positions, joint_mean, width=width, color="tab:red", label="Joint mean error (deg)")
    joint_max_bars = joint_ax2.bar(positions + width, joint_max, width=width, color="tab:purple", label="Joint max error (deg)")
    add_bar_headroom(joint_ax2, joint_mean + joint_max, top_padding_ratio=0.18)
    annotate_bars(joint_ax2, joint_mean_bars)
    annotate_bars(joint_ax2, joint_max_bars)
    joint_ax2.set_ylabel("deg")

    joint_handles1, joint_labels1 = joint_ax.get_legend_handles_labels()
    joint_handles2, joint_labels2 = joint_ax2.get_legend_handles_labels()
    joint_ax.legend(joint_handles1 + joint_handles2, joint_labels1 + joint_labels2, loc="upper left", frameon=True)

    tcp_ax = axes[1]
    tcp_success_bars = tcp_ax.bar(positions - width, success, width=width, color="tab:blue", label="Success rate (%)")
    tcp_ax.set_ylim(0, 110)
    tcp_ax.set_yticks(np.arange(0, 101, 20))
    annotate_bars(tcp_ax, tcp_success_bars, "{:.1f}")
    tcp_ax.set_title("TCP Position Error")
    tcp_ax.set_ylabel("Success rate (%)")
    tcp_ax.set_xticks(positions)
    tcp_ax.set_xticklabels(labels, rotation=12, ha="right")
    tcp_ax.grid(axis="y", linestyle="--", alpha=0.35)

    tcp_ax2 = tcp_ax.twinx()
    tcp_mean_bars = tcp_ax2.bar(positions, tcp_mean, width=width, color="tab:orange", label="TCP mean position error (mm)")
    tcp_max_bars = tcp_ax2.bar(positions + width, tcp_max, width=width, color="#f1c40f", label="TCP max position error (mm)")
    add_bar_headroom(tcp_ax2, tcp_mean + tcp_max, top_padding_ratio=0.18)
    annotate_bars(tcp_ax2, tcp_mean_bars)
    annotate_bars(tcp_ax2, tcp_max_bars)
    tcp_ax2.set_ylabel("mm")

    tcp_handles1, tcp_labels1 = tcp_ax.get_legend_handles_labels()
    tcp_handles2, tcp_labels2 = tcp_ax2.get_legend_handles_labels()
    tcp_ax.legend(tcp_handles1 + tcp_handles2, tcp_labels1 + tcp_labels2, loc="upper left", frameon=True)

    fig.suptitle("Success Rate with Joint/TCP Mean and Max Tracking Error", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def generate_plots(overall_rows: List[Dict[str, float]], plots_dir: str, joint_plot_dir: str) -> None:
    plot_variant_metric(
        overall_rows,
        metric_key="tcp_pos_mean_mm",
        ylabel="Mean TCP position tracking error (mm)",
        title="TCP position tracking error comparison",
        output_path=os.path.join(plots_dir, "tcp_position_tracking_error_comparison.png"),
    )
    plot_variant_metric(
        overall_rows,
        metric_key="tcp_pos_max_mm",
        ylabel="Max TCP position tracking error (mm)",
        title="TCP max position tracking error comparison",
        output_path=os.path.join(plots_dir, "tcp_position_tracking_error_max_comparison.png"),
    )
    plot_variant_metric(
        overall_rows,
        metric_key="tcp_ori_mean_deg",
        ylabel="Mean TCP orientation tracking error (deg)",
        title="TCP orientation tracking error comparison",
        output_path=os.path.join(plots_dir, "tcp_orientation_tracking_error_comparison.png"),
    )
    plot_variant_metric(
        overall_rows,
        metric_key="joint_combined_mean_deg",
        ylabel="Mean combined joint tracking error (deg)",
        title="Combined seven-joint tracking error comparison",
        output_path=os.path.join(plots_dir, "joint_tracking_error_combined_comparison.png"),
    )
    plot_all_joints(overall_rows, os.path.join(plots_dir, "joint_tracking_error_all_joints.png"))
    plot_individual_joints(overall_rows, joint_plot_dir)
    plot_success_vs_tracking(overall_rows, os.path.join(plots_dir, "replay_success_vs_joint_tracking.png"))
    plot_success_vs_tcp_position(overall_rows, os.path.join(plots_dir, "replay_success_vs_tcp_position.png"))
    plot_success_vs_tcp_max_position(overall_rows, os.path.join(plots_dir, "replay_success_vs_tcp_max_position.png"))
    plot_success_vs_tracking_and_tcp_position(
        overall_rows,
        os.path.join(plots_dir, "replay_success_vs_joint_tracking_vs_tcp_position.png"),
    )
    plot_joint_tcp_mean_max_comparison(
        overall_rows,
        os.path.join(plots_dir, "joint_tcp_mean_max_comparison.png"),
    )


def resolve_plots_only_paths(output_dir: str) -> Tuple[str, str]:
    default_csv_path = os.path.join(DEFAULT_ANALYSIS_DIR, "controller_track_overall.csv")
    requested_csv_path = os.path.join(output_dir, "controller_track_overall.csv")

    if os.path.isfile(default_csv_path):
        csv_path = default_csv_path
        target_output_dir = DEFAULT_ANALYSIS_DIR
    elif os.path.isfile(requested_csv_path):
        csv_path = requested_csv_path
        target_output_dir = output_dir
    else:
        raise FileNotFoundError(
            "Missing overall CSV for --plots_only. Checked: "
            f"{default_csv_path} and {requested_csv_path}"
        )

    plots_dir = os.path.join(target_output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(os.path.join(plots_dir, "individual_joints"), exist_ok=True)

    return csv_path, plots_dir


def write_discussion(output_path: str, overall_rows: List[Dict[str, float]]) -> None:
    sorted_by_tcp_pos = sorted(overall_rows, key=lambda row: row["tcp_pos_mean_mm"])
    sorted_by_tcp_pos_max = sorted(overall_rows, key=lambda row: row["tcp_pos_max_mm"])
    sorted_by_tcp_ori = sorted(overall_rows, key=lambda row: row["tcp_ori_mean_deg"])
    sorted_by_joint = sorted(overall_rows, key=lambda row: row["joint_combined_mean_deg"])
    sorted_by_sr = sorted(overall_rows, key=lambda row: row["expected_replay_sr_pct"], reverse=True)

    lines = [
        "Controller trackability discussion",
        "",
        "This analysis compares each variant's humanized target trajectory against its own humanized_sim replay.",
        "TCP tracking is measured as FK(joint_states_human) versus FK(joint_states_sim).",
        "Joint tracking is measured as abs(joint_states_sim - joint_states_human) in degrees.",
        "",
        "Replay result reference:",
    ]
    for row in sorted_by_sr:
        lines.append(
            f"- {row['variant_label']}: expected replay SR = {row['expected_replay_sr_pct']:.1f}%"
        )

    lines.extend(
        [
            "",
            "Ranking by mean TCP position tracking error (lower is better):",
        ]
    )
    for row in sorted_by_tcp_pos:
        lines.append(f"- {row['variant_label']}: {row['tcp_pos_mean_mm']:.4f} mm")

    lines.extend(
        [
            "",
            "Ranking by max TCP position tracking error (lower is better):",
        ]
    )
    for row in sorted_by_tcp_pos_max:
        lines.append(f"- {row['variant_label']}: {row['tcp_pos_max_mm']:.4f} mm")

    lines.extend(
        [
            "",
            "Ranking by mean TCP orientation tracking error (lower is better):",
        ]
    )
    for row in sorted_by_tcp_ori:
        lines.append(f"- {row['variant_label']}: {row['tcp_ori_mean_deg']:.4f} deg")

    lines.extend(
        [
            "",
            "Ranking by combined seven-joint tracking error (lower is better):",
        ]
    )
    for row in sorted_by_joint:
        lines.append(f"- {row['variant_label']}: {row['joint_combined_mean_deg']:.4f} deg")

    best_sr = sorted_by_sr[0]
    lines.extend(
        [
            "",
            (
                f"Highest replay SR variant: {best_sr['variant_label']} "
                f"({best_sr['expected_replay_sr_pct']:.1f}%)."
            ),
            "Compare the tracking rankings above against replay SR to judge whether lower controller tracking error aligns with better replay performance.",
        ]
    )

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, "plots")
    joint_plot_dir = os.path.join(plots_dir, "individual_joints")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(joint_plot_dir, exist_ok=True)

    if args.plots_only:
        overall_csv_path, plots_dir = resolve_plots_only_paths(args.output_dir)
        joint_plot_dir = os.path.join(plots_dir, "individual_joints")
        overall_rows = read_csv_rows(overall_csv_path)
        if not overall_rows:
            raise RuntimeError(f"No rows found in {overall_csv_path}")
        generate_plots(overall_rows, plots_dir, joint_plot_dir)
        print(f"Regenerated plots from: {overall_csv_path}")
        print(f"Saved plots to: {plots_dir}")
        return

    bddl_map = build_task_bddl_map(args.suite)
    requested_tasks = set(args.tasks) if args.tasks else None

    base_tasks = discover_task_dirs(VARIANT_SPECS[0]["root"])
    if requested_tasks is not None:
        base_tasks = [task_dir for task_dir in base_tasks if task_dir[:-5] in requested_tasks]

    per_demo_rows: List[Dict[str, float]] = []
    per_task_rows: List[Dict[str, float]] = []
    overall_rows: List[Dict[str, float]] = []

    for task_dir_name in base_tasks:
        task_name = task_dir_name[:-5]
        if task_name not in bddl_map:
            raise KeyError(f"Cannot map task folder to BDDL path: {task_name}")

        task_model = create_task_model(bddl_map[task_name])
        try:
            for variant_spec in VARIANT_SPECS:
                variant_task_dir = os.path.join(variant_spec["root"], task_dir_name)
                demo_rows_for_task_variant: List[Dict[str, float]] = []
                for demo_dir in iter_demo_dirs(variant_task_dir, args.max_demos_per_task):
                    humanized_npz_path = os.path.join(demo_dir, "humanized.npz")
                    sim_npz_path = os.path.join(demo_dir, "humanized_sim.npz")
                    if not (os.path.isfile(humanized_npz_path) and os.path.isfile(sim_npz_path)):
                        continue

                    row = analyze_demo(task_model, humanized_npz_path, sim_npz_path)
                    row["variant_key"] = variant_spec["key"]
                    row["variant_label"] = variant_spec["label"]
                    row["task_name"] = task_name
                    row["expected_replay_sr_pct"] = float(variant_spec["success_rate"])
                    per_demo_rows.append(row)
                    demo_rows_for_task_variant.append(row)

                if demo_rows_for_task_variant:
                    per_task_rows.append(
                        aggregate_rows(
                            demo_rows_for_task_variant,
                            {
                                "variant_key": variant_spec["key"],
                                "variant_label": variant_spec["label"],
                                "task_name": task_name,
                                "expected_replay_sr_pct": float(variant_spec["success_rate"]),
                            },
                        )
                    )
        finally:
            task_model.env.close()

    for variant_spec in VARIANT_SPECS:
        variant_rows = [row for row in per_demo_rows if row["variant_key"] == variant_spec["key"]]
        if not variant_rows:
            continue
        overall_rows.append(
            aggregate_rows(
                variant_rows,
                {
                    "variant_key": variant_spec["key"],
                    "variant_label": variant_spec["label"],
                    "task_name": "ALL",
                    "expected_replay_sr_pct": float(variant_spec["success_rate"]),
                },
            )
        )

    if not per_demo_rows:
        raise RuntimeError("No demo pairs were found. Check the variant roots and demo folders.")

    write_csv(os.path.join(args.output_dir, "controller_track_per_demo.csv"), per_demo_rows)
    write_csv(os.path.join(args.output_dir, "controller_track_per_task.csv"), per_task_rows)
    write_csv(os.path.join(args.output_dir, "controller_track_overall.csv"), overall_rows)
    write_discussion(os.path.join(args.output_dir, "controller_track_discussion.txt"), overall_rows)
    generate_plots(overall_rows, plots_dir, joint_plot_dir)

    print(f"Saved analysis to: {args.output_dir}")
    print(f"Per-demo rows: {len(per_demo_rows)}")
    print(f"Per-task rows: {len(per_task_rows)}")
    print(f"Overall rows: {len(overall_rows)}")


if __name__ == "__main__":
    main()