#!/usr/bin/env python3
"""Generate replay demonstration videos, snapshots, and phase plots.

This script builds a compact visual package for one selected demo using two
trajectory sources:
  - humanized trajectory from humanized.npz
  - original trajectory from the suite HDF5 demo

For each source it produces:
  - a normal replay video
  - a Soechting-overlay replay video
  - snapshots extracted during replay for both versions

For the humanized source it also writes:
  - approach_blend line plot
  - critical-phase point plot
  - per-timestep CSV record containing blend / phase flags

Default demo:
  KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo / demo_00
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import h5py
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import OffScreenRenderEnv


SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import A_libero_joint_replay as replay_utils
import A_soechting_arm_video as soechting_utils


DEFAULT_TASK_DEMO_DIR = "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo"
DEFAULT_TASK_NAME = "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
DEFAULT_DEMO_IDX = 0
DEFAULT_SUITE = "libero_10"
DEFAULT_CONTROL_FREQ = 20
DEFAULT_RENDER_WIDTH = 640
DEFAULT_RENDER_HEIGHT = 480
DEFAULT_SNAPSHOT_STRIDE = 20
DEFAULT_RESULT_ROOT = os.path.join(SCRIPTS_DIR, "result", "replay_demonstration")
DEFAULT_HUMANIZED_DEMO_DIR = os.path.join(
    SCRIPTS_DIR,
    "result",
    "humanized_npz",
    "libero_10_humanized",
    DEFAULT_TASK_DEMO_DIR,
    "humanized_demo",
    f"demo_{DEFAULT_DEMO_IDX:02d}",
)
DEFAULT_HUMANIZED_NPZ = os.path.join(DEFAULT_HUMANIZED_DEMO_DIR, "humanized.npz")
DEFAULT_ORIGINAL_DEMO_DIR = os.path.join(
    SCRIPTS_DIR,
    "result",
    "original_npz",
    DEFAULT_SUITE,
    DEFAULT_TASK_DEMO_DIR,
    "original_demo",
    f"demo_{DEFAULT_DEMO_IDX:02d}",
)
DEFAULT_ORIGINAL_HDF5 = os.path.join(
    os.path.dirname(SCRIPTS_DIR),
    "libero",
    "datasets",
    DEFAULT_SUITE,
    f"{DEFAULT_TASK_NAME}_demo.hdf5",
)


@dataclass
class TrajectorySource:
    name: str
    label: str
    task_name: str
    demo_idx: int
    joint_states: np.ndarray
    gripper_commands: np.ndarray
    demo_actions: np.ndarray | None
    init_state: np.ndarray | None
    source_path: str
    approach_blend: np.ndarray | None = None
    critical_anchor_mask: np.ndarray | None = None
    object_moved: np.ndarray | None = None
    artic_changed: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=DEFAULT_SUITE)
    parser.add_argument("--task_name", default=DEFAULT_TASK_NAME)
    parser.add_argument("--task_demo_dir", default=DEFAULT_TASK_DEMO_DIR)
    parser.add_argument("--demo_idx", type=int, default=DEFAULT_DEMO_IDX)
    parser.add_argument("--humanized_npz", default=DEFAULT_HUMANIZED_NPZ)
    parser.add_argument("--humanized_demo_dir", default=DEFAULT_HUMANIZED_DEMO_DIR)
    parser.add_argument("--original_demo_dir", default=DEFAULT_ORIGINAL_DEMO_DIR)
    parser.add_argument("--original_hdf5", default=DEFAULT_ORIGINAL_HDF5)
    parser.add_argument("--result_root", default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--control_freq", type=int, default=DEFAULT_CONTROL_FREQ)
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--snapshot_stride", type=int, default=DEFAULT_SNAPSHOT_STRIDE,
                        help="Save one snapshot every N replay frames. Use 1 to save all frames.")
    parser.add_argument("--settle_steps", type=int, default=10,
                        help="Match A_libero_joint_replay.py: number of dummy JOINT_POSITION settle steps after set_init_state.")
    parser.add_argument("--num_steps_wait", type=int, default=20,
                        help="Match run_libero_eval.py: dummy settle steps after set_init_state and before replay.")
    parser.add_argument("--num_steps_wait_after_humanized_pose", type=int, default=20,
                        help="Match run_libero_eval.py: extra dummy settle steps after applying q_human[0].")
    parser.add_argument("--kp_overshoot", type=float, default=2.5,
                        help="Match A_libero_joint_replay.py: outer-loop target overshoot gain.")
    parser.add_argument("--inner_kp", type=float, default=120.0,
                        help="Match A_libero_joint_replay.py: inner PD proportional gain.")
    parser.add_argument("--inner_kd", type=float, default=None,
                        help="Match A_libero_joint_replay.py: inner PD derivative gain. Default is critical damping.")
    parser.add_argument("--clip_margin", type=float, default=50.0,
                        help="Match A_libero_joint_replay.py: dq-limit margin multiplier for controller output_max.")
    return parser.parse_args()


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def normalize_gripper_commands(values: np.ndarray | None, fallback_length: int) -> np.ndarray:
    if values is None:
        return np.ones(fallback_length, dtype=np.float32) * -1.0
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 2:
        return arr[:, 0].astype(np.float32)
    return arr.astype(np.float32)


def derive_gripper_sign_changes(gripper_commands: np.ndarray) -> np.ndarray:
    out = np.zeros(len(gripper_commands), dtype=bool)
    for t in range(1, len(gripper_commands)):
        left = np.sign(gripper_commands[t - 1])
        right = np.sign(gripper_commands[t])
        if left != right and left != 0 and right != 0:
            out[t] = True
    return out


def load_humanized_source(args: argparse.Namespace) -> TrajectorySource:
    file_handle, _demo_group, states, actions, _joint_states_demo, _gripper_states = replay_utils.load_demo(args.original_hdf5, args.demo_idx)
    try:
        init_state = np.array(states[0], copy=True) if states is not None else None
        demo_actions = np.asarray(actions, dtype=np.float32) if actions is not None else None
    finally:
        file_handle.close()

    with np.load(args.humanized_npz, allow_pickle=True) as data:
        task_name = str(data["task_name"].item() if np.ndim(data["task_name"]) == 0 else data["task_name"])
        demo_idx = int(np.array(data["demo_idx"]).item())
        joint_states = np.asarray(data["joint_states_human"], dtype=np.float32)
        gripper_commands = normalize_gripper_commands(data.get("gripper_commands_human"), len(joint_states))
        approach_blend = np.asarray(data["approach_blend"], dtype=np.float64) if "approach_blend" in data else None
        critical_anchor_mask = np.asarray(data["critical_anchor_mask"], dtype=bool) if "critical_anchor_mask" in data else None
        object_moved = np.asarray(data["object_moved"], dtype=bool) if "object_moved" in data else None
        artic_changed = np.asarray(data["artic_changed"], dtype=bool) if "artic_changed" in data else None

    return TrajectorySource(
        name="humanized",
        label="Humanized",
        task_name=task_name,
        demo_idx=demo_idx,
        joint_states=joint_states,
        gripper_commands=gripper_commands,
        demo_actions=demo_actions,
        init_state=init_state,
        source_path=args.humanized_npz,
        approach_blend=approach_blend,
        critical_anchor_mask=critical_anchor_mask,
        object_moved=object_moved,
        artic_changed=artic_changed,
    )


def load_original_source(args: argparse.Namespace) -> TrajectorySource:
    file_handle, _demo_group, states, actions, joint_states, gripper_states = replay_utils.load_demo(args.original_hdf5, args.demo_idx)
    try:
        if joint_states is None:
            raise RuntimeError(f"joint_states missing in {args.original_hdf5}")
        joint_states = np.asarray(joint_states[:, :7], dtype=np.float32)
        if actions is not None and actions.shape[1] >= 7:
            gripper_commands = np.asarray(actions[:, 6], dtype=np.float32)
        elif gripper_states is not None:
            grip_width = replay_utils.gripper_qpos_to_width(np.asarray(gripper_states, dtype=np.float32))
            gripper_commands = np.where(grip_width > np.median(grip_width), 1.0, -1.0).astype(np.float32)
        else:
            gripper_commands = np.ones(len(joint_states), dtype=np.float32) * -1.0
        init_state = np.array(states[0], copy=True) if states is not None else None
        task_name = args.task_name or replay_utils.infer_task_name_from_filename(args.original_hdf5)
        return TrajectorySource(
            name="original",
            label="Original",
            task_name=task_name,
            demo_idx=args.demo_idx,
            joint_states=joint_states,
            gripper_commands=gripper_commands,
            demo_actions=np.asarray(actions, dtype=np.float32) if actions is not None else None,
            init_state=init_state,
            source_path=args.original_hdf5,
        )
    finally:
        file_handle.close()


def render_plain_frame(env, label: str, t: int, total_frames: int, width: int, height: int) -> np.ndarray:
    rgb = env.sim.render(width=width, height=height, camera_name="frontview")
    frame = cv2.flip(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0)
    return frame


def render_soechting_overlay_frame(
    env,
    raw_model,
    raw_data,
    cam_id: int,
    fovy: float,
    width: int,
    height: int,
    label: str,
    t: int,
    total_frames: int,
    actual_color: Tuple[int, int, int],
    shoulder_id: int,
    elbow_id: int,
    wrist_id: int,
) -> np.ndarray:
    rgb = env.sim.render(width=width, height=height, camera_name="frontview")
    frame = cv2.flip(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0)

    shoulder = raw_data.xpos[shoulder_id].copy()
    elbow = raw_data.xpos[elbow_id].copy()
    wrist = raw_data.xpos[wrist_id].copy()
    elbow_pred, _th1, _th2, _th4 = soechting_utils.predict_ideal_elbow(shoulder, wrist)

    cam_pos = raw_data.cam_xpos[cam_id].copy()
    cam_mat = raw_data.cam_xmat[cam_id].reshape(3, 3).copy()
    shoulder_2d = soechting_utils.project_to_pixel(shoulder, cam_pos, cam_mat, fovy, width, height)
    elbow_2d = soechting_utils.project_to_pixel(elbow, cam_pos, cam_mat, fovy, width, height)
    elbow_pred_2d = soechting_utils.project_to_pixel(elbow_pred, cam_pos, cam_mat, fovy, width, height)
    wrist_2d = soechting_utils.project_to_pixel(wrist, cam_pos, cam_mat, fovy, width, height)
    frame = soechting_utils.draw_arm_overlay(frame, shoulder_2d, elbow_2d, elbow_pred_2d, wrist_2d, color_actual=actual_color)
    return frame


def phase_plot_axes(total_frames: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    return (0.0, max(total_frames - 1, 1)), (0.0, 1.05)


def save_phase_csv(source: TrajectorySource, output_path: str) -> None:
    gripper_changes = derive_gripper_sign_changes(source.gripper_commands)
    fieldnames = [
        "timestep",
        "approach_blend",
        "critical_anchor",
        "gripper_status_change",
        "object_moved",
        "object_articulation",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for t in range(len(source.joint_states)):
            writer.writerow(
                {
                    "timestep": t,
                    "approach_blend": float(source.approach_blend[t]) if source.approach_blend is not None else "",
                    "critical_anchor": int(bool(source.critical_anchor_mask[t])) if source.critical_anchor_mask is not None else 0,
                    "gripper_status_change": int(bool(gripper_changes[t])),
                    "object_moved": int(bool(source.object_moved[t])) if source.object_moved is not None else 0,
                    "object_articulation": int(bool(source.artic_changed[t])) if source.artic_changed is not None else 0,
                }
            )


def plot_critical_points(source: TrajectorySource, output_path: str) -> None:
    total_frames = len(source.joint_states)
    x = np.arange(total_frames)
    y = np.ones(total_frames, dtype=np.float64)
    gripper_changes = derive_gripper_sign_changes(source.gripper_commands)
    xlim, ylim = phase_plot_axes(total_frames)

    plt.figure(figsize=(12, 3.5))
    if source.object_moved is not None and np.any(source.object_moved):
        plt.scatter(x[source.object_moved], y[source.object_moved], marker="s", color="#2ca02c", s=24, label="Object movement", zorder=1)
    if source.artic_changed is not None and np.any(source.artic_changed):
        plt.scatter(x[source.artic_changed], y[source.artic_changed], marker="^", color="#1f77b4", s=28, label="Object articulation", zorder=2)
    if np.any(gripper_changes):
        plt.scatter(x[gripper_changes], y[gripper_changes], marker="o", color="#d62728", s=26, label="Gripper status change", zorder=3)
    plt.xlim(*xlim)
    plt.ylim(*ylim)
    plt.yticks([0.0, 0.5, 1.0])
    plt.xlabel("Timestep")
    plt.ylabel("Threshold")
    plt.title("Critical Phase Points")
    plt.grid(True, axis="x", linestyle="--", alpha=0.25)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_approach_blend(source: TrajectorySource, output_path: str) -> None:
    if source.approach_blend is None:
        return
    xlim, ylim = phase_plot_axes(len(source.approach_blend))
    plt.figure(figsize=(12, 3.5))
    plt.plot(np.arange(len(source.approach_blend)), source.approach_blend, color="#ff7f0e", linewidth=2.0)
    plt.xlim(*xlim)
    plt.ylim(*ylim)
    plt.xlabel("Timestep")
    plt.ylabel("Threshold")
    plt.title("Approach Blend")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_phase_and_blend_combined(source: TrajectorySource, output_path: str) -> None:
    if source.approach_blend is None:
        return
    total_frames = len(source.joint_states)
    x = np.arange(total_frames)
    y = np.ones(total_frames, dtype=np.float64)
    gripper_changes = derive_gripper_sign_changes(source.gripper_commands)
    xlim, ylim = phase_plot_axes(total_frames)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, sharey=True)

    top_ax = axes[0]
    if source.object_moved is not None and np.any(source.object_moved):
        top_ax.scatter(x[source.object_moved], y[source.object_moved], marker="s", color="#2ca02c", s=24, label="Object movement", zorder=1)
    if source.artic_changed is not None and np.any(source.artic_changed):
        top_ax.scatter(x[source.artic_changed], y[source.artic_changed], marker="^", color="#1f77b4", s=28, label="Object articulation", zorder=2)
    if np.any(gripper_changes):
        top_ax.scatter(x[gripper_changes], y[gripper_changes], marker="o", color="#d62728", s=26, label="Gripper status change", zorder=3)
    top_ax.set_xlim(*xlim)
    top_ax.set_ylim(*ylim)
    top_ax.set_yticks([0.0, 0.5, 1.0])
    top_ax.set_ylabel("Threshold")
    top_ax.set_title("Critical Phase Points")
    top_ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    top_ax.legend(loc="lower right", frameon=True)

    bottom_ax = axes[1]
    bottom_ax.plot(x, source.approach_blend, color="#ff7f0e", linewidth=2.0)
    bottom_ax.set_xlim(*xlim)
    bottom_ax.set_ylim(*ylim)
    bottom_ax.set_yticks([0.0, 0.5, 1.0])
    bottom_ax.set_xlabel("Timestep")
    bottom_ax.set_ylabel("Threshold")
    bottom_ax.set_title("Approach Blend")
    bottom_ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_approach_plot_frame(source: TrajectorySource, t: int, width: int, height: int) -> np.ndarray:
    if source.approach_blend is None:
        return np.full((height, width, 3), 255, dtype=np.uint8)
    total_frames = len(source.approach_blend)
    x = np.arange(total_frames)
    current_x = x[min(max(t, 0), total_frames - 1)]
    current_y = float(source.approach_blend[min(max(t, 0), total_frames - 1)])
    xlim, ylim = phase_plot_axes(total_frames)

    fig = plt.Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(x, source.approach_blend, color="#ff7f0e", linewidth=2.0)
    ax.scatter([current_x], [current_y], color="#d62728", s=45, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Threshold")
    ax.set_title("Approach Blend")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def make_humanized_replay_with_approach_video(
    source: TrajectorySource,
    replay_video_path: str,
    output_path: str,
    control_freq: int,
    width: int,
    height: int,
) -> None:
    if source.approach_blend is None:
        return
    cap = cv2.VideoCapture(replay_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open replay video: {replay_video_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames = min(frame_count if frame_count > 0 else len(source.approach_blend), len(source.approach_blend))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, control_freq, (width * 2, height))
        try:
            for t in range(total_frames):
                ret, replay_frame = cap.read()
                if not ret:
                    break
                if replay_frame.shape[1] != width or replay_frame.shape[0] != height:
                    replay_frame = cv2.resize(replay_frame, (width, height), interpolation=cv2.INTER_LINEAR)
                plot_frame = build_approach_plot_frame(source, t, width, height)
                writer.write(np.hstack([replay_frame, plot_frame]))
        finally:
            writer.release()
    finally:
        cap.release()


def make_multi_replay_with_approach_video(
    source: TrajectorySource,
    left_video_path: str,
    middle_video_path: str,
    output_path: str,
    control_freq: int,
    width: int,
    height: int,
) -> None:
    if source.approach_blend is None:
        return
    left_cap = cv2.VideoCapture(left_video_path)
    middle_cap = cv2.VideoCapture(middle_video_path)
    if not left_cap.isOpened():
        raise RuntimeError(f"Could not open left video: {left_video_path}")
    if not middle_cap.isOpened():
        raise RuntimeError(f"Could not open middle video: {middle_video_path}")
    try:
        left_count = int(left_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        middle_count = int(middle_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames = min(
            left_count if left_count > 0 else len(source.approach_blend),
            middle_count if middle_count > 0 else len(source.approach_blend),
            len(source.approach_blend),
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, control_freq, (width * 3, height))
        try:
            for t in range(total_frames):
                left_ok, left_frame = left_cap.read()
                middle_ok, middle_frame = middle_cap.read()
                if not left_ok or not middle_ok:
                    break
                if left_frame.shape[1] != width or left_frame.shape[0] != height:
                    left_frame = cv2.resize(left_frame, (width, height), interpolation=cv2.INTER_LINEAR)
                if middle_frame.shape[1] != width or middle_frame.shape[0] != height:
                    middle_frame = cv2.resize(middle_frame, (width, height), interpolation=cv2.INTER_LINEAR)
                plot_frame = build_approach_plot_frame(source, t, width, height)
                writer.write(np.hstack([left_frame, middle_frame, plot_frame]))
        finally:
            writer.release()
    finally:
        left_cap.release()
        middle_cap.release()


def replay_and_render(
    source: TrajectorySource,
    suite: str,
    control_freq: int,
    width: int,
    height: int,
    snapshot_stride: int,
    output_root: str,
    overlay: bool,
    settle_steps: int,
    num_steps_wait: int,
    num_steps_wait_after_humanized_pose: int,
    kp_overshoot: float,
    inner_kp: float,
    inner_kd: float | None,
    clip_margin: float,
) -> Dict[str, object]:
    video_dir = ensure_dir(os.path.join(output_root, "video"))
    snapshot_dir = ensure_dir(os.path.join(output_root, "snapshots"))
    version_name = "soechting" if overlay else "normal"
    video_path = os.path.join(video_dir, f"{source.name}_{version_name}_replay.mp4")

    benchmark = get_benchmark(suite)()
    task_idx = soechting_utils.find_task_index(benchmark, source.task_name)
    bddl_path = benchmark.get_task_bddl_file_path(task_idx)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        gripper_types="default",
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        control_freq=control_freq,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        use_camera_obs=True,
        camera_heights=256,
        camera_widths=256,
        camera_names=["agentview", "robot0_eye_in_hand", "frontview"],
    )
    try:
        env.reset()
        if source.init_state is not None:
            env.set_init_state(np.array(source.init_state, copy=True))

        low, high = replay_utils.get_action_bounds(env)
        action_dim = low.shape[0]

        dummy_action = replay_utils.make_dummy_joint_position_action(action_dim)

        # Align with run_libero_eval.py: first let the benchmark init state settle.
        for _ in range(max(0, num_steps_wait)):
            env.step(dummy_action)

        # For humanized trajectories, align with the eval flow that optionally
        # applies the stored q_human[0] pose and then waits again.
        if source.name == "humanized":
            replay_utils.apply_initial_arm_joint_pose(env, np.asarray(source.joint_states[0], dtype=np.float64))
            try:
                replay_utils.refresh_env_observation(env)
            except Exception:
                pass
            for _ in range(max(0, num_steps_wait_after_humanized_pose)):
                env.step(dummy_action)

        # Keep the replay script's own settle hook as an extra optional stage.
        if settle_steps > 0:
            for _ in range(settle_steps):
                env.step(dummy_action)

        base_env = replay_utils.get_base_env(env)
        robot = base_env.robots[0]
        ctrl = robot.controller
        dq_lim = replay_utils.dq_limits_from_joint_states(source.joint_states, margin=clip_margin)
        ctrl.output_max = np.array(dq_lim, dtype=np.float32)
        ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
        ctrl.output_max[3] *= 2.0
        ctrl.output_min[3] *= 2.0
        inner_kd_value = inner_kd if inner_kd is not None else 2.0 * np.sqrt(inner_kp)
        ctrl.kp = np.ones(7, dtype=np.float32) * inner_kp
        ctrl.kd = np.ones(7, dtype=np.float32) * inner_kd_value

        sim = base_env.sim
        raw_model, raw_data, _mj_forward, _qpos = replay_utils.unwrap_mj(sim)
        shoulder_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
        elbow_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
        wrist_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
        arm_qpos_idx = replay_utils.get_panda_arm_qpos_indices(sim)
        qpos_adrs = np.array(arm_qpos_idx, dtype=np.int32)
        cam_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
        fovy = raw_model.cam_fovy[cam_id]
        dq_max_demo = replay_utils.estimate_dq_scale_from_demo(source.joint_states, source.demo_actions) if source.demo_actions is not None else np.maximum(dq_lim / max(clip_margin, 1e-6), 1e-4)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, control_freq, (width, height))
        task_success = False
        task_success_step = None
        total_frames = len(source.joint_states)
        actual_color = soechting_utils.COLOR_ACTUAL if source.name == "humanized" else soechting_utils.COLOR_DEMO
        snapshot_stride = max(1, snapshot_stride)

        for t, q_target in enumerate(source.joint_states):
            g_cmd = float(source.gripper_commands[t])
            action = replay_utils.joints_target_to_action(
                sim=sim,
                base_env=base_env,
                raw_data=raw_data,
                arm_qpos_idx=arm_qpos_idx,
                q_target_7=q_target,
                dq_max_demo=dq_max_demo,
                g_cmd=g_cmd,
                action_dim=action_dim,
                Kp=kp_overshoot,
            )
            _obs, _rew, done, _info = env.step(action)
            if done and not task_success:
                task_success = True
                task_success_step = t
            mujoco.mj_forward(raw_model, raw_data)

            if overlay:
                frame = render_soechting_overlay_frame(
                    env=env,
                    raw_model=raw_model,
                    raw_data=raw_data,
                    cam_id=cam_id,
                    fovy=fovy,
                    width=width,
                    height=height,
                    label=f"{source.label} | Soechting",
                    t=t,
                    total_frames=total_frames,
                    actual_color=actual_color,
                    shoulder_id=shoulder_id,
                    elbow_id=elbow_id,
                    wrist_id=wrist_id,
                )
            else:
                frame = render_plain_frame(env, f"{source.label} | Replay", t, total_frames, width, height)

            writer.write(frame)
            if t % snapshot_stride == 0 or t == total_frames - 1:
                cv2.imwrite(os.path.join(snapshot_dir, f"frame_{t:04d}.png"), frame)

        writer.release()
        return {
            "video_path": video_path,
            "snapshot_dir": snapshot_dir,
            "task_success": task_success,
            "task_success_step": task_success_step,
            "n_frames": total_frames,
        }
    finally:
        env.close()


def write_summary(output_root: str, humanized_results: Dict[str, Dict[str, object]], original_results: Dict[str, Dict[str, object]], humanized_source: TrajectorySource, original_source: TrajectorySource) -> None:
    summary_path = os.path.join(output_root, "summary.txt")
    lines = [
        f"task_name={humanized_source.task_name}",
        f"demo_idx={humanized_source.demo_idx}",
        f"humanized_source={humanized_source.source_path}",
        f"original_source={original_source.source_path}",
        "",
        "[humanized]",
    ]
    for key, result in humanized_results.items():
        lines.append(f"{key}_video={result['video_path']}")
        lines.append(f"{key}_snapshots={result['snapshot_dir']}")
        lines.append(f"{key}_task_success={result['task_success']}")
        lines.append(f"{key}_task_success_step={result['task_success_step']}")
    lines.extend(["", "[original]"])
    for key, result in original_results.items():
        lines.append(f"{key}_video={result['video_path']}")
        lines.append(f"{key}_snapshots={result['snapshot_dir']}")
        lines.append(f"{key}_task_success={result['task_success']}")
        lines.append(f"{key}_task_success_step={result['task_success_step']}")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    ensure_dir(args.result_root)

    humanized_source = load_humanized_source(args)
    original_source = load_original_source(args)

    humanized_root = ensure_dir(os.path.join(args.result_root, "humanized"))
    original_root = ensure_dir(os.path.join(args.result_root, "original"))
    humanized_normal_root = ensure_dir(os.path.join(humanized_root, "normal"))
    humanized_soechting_root = ensure_dir(os.path.join(humanized_root, "soechting"))
    original_normal_root = ensure_dir(os.path.join(original_root, "normal"))
    original_soechting_root = ensure_dir(os.path.join(original_root, "soechting"))

    print(f"[ReplayDemo] Humanized source: {humanized_source.source_path}")
    print(f"[ReplayDemo] Original HDF5:   {original_source.source_path}")
    print(f"[ReplayDemo] Output root:     {args.result_root}")

    humanized_normal = replay_and_render(
        source=humanized_source,
        suite=args.suite,
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
        snapshot_stride=args.snapshot_stride,
        output_root=humanized_normal_root,
        overlay=False,
        settle_steps=args.settle_steps,
        num_steps_wait=args.num_steps_wait,
        num_steps_wait_after_humanized_pose=args.num_steps_wait_after_humanized_pose,
        kp_overshoot=args.kp_overshoot,
        inner_kp=args.inner_kp,
        inner_kd=args.inner_kd,
        clip_margin=args.clip_margin,
    )
    humanized_soechting = replay_and_render(
        source=humanized_source,
        suite=args.suite,
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
        snapshot_stride=args.snapshot_stride,
        output_root=humanized_soechting_root,
        overlay=True,
        settle_steps=args.settle_steps,
        num_steps_wait=args.num_steps_wait,
        num_steps_wait_after_humanized_pose=args.num_steps_wait_after_humanized_pose,
        kp_overshoot=args.kp_overshoot,
        inner_kp=args.inner_kp,
        inner_kd=args.inner_kd,
        clip_margin=args.clip_margin,
    )
    original_normal = replay_and_render(
        source=original_source,
        suite=args.suite,
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
        snapshot_stride=args.snapshot_stride,
        output_root=original_normal_root,
        overlay=False,
        settle_steps=args.settle_steps,
        num_steps_wait=args.num_steps_wait,
        num_steps_wait_after_humanized_pose=args.num_steps_wait_after_humanized_pose,
        kp_overshoot=args.kp_overshoot,
        inner_kp=args.inner_kp,
        inner_kd=args.inner_kd,
        clip_margin=args.clip_margin,
    )
    original_soechting = replay_and_render(
        source=original_source,
        suite=args.suite,
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
        snapshot_stride=args.snapshot_stride,
        output_root=original_soechting_root,
        overlay=True,
        settle_steps=args.settle_steps,
        num_steps_wait=args.num_steps_wait,
        num_steps_wait_after_humanized_pose=args.num_steps_wait_after_humanized_pose,
        kp_overshoot=args.kp_overshoot,
        inner_kp=args.inner_kp,
        inner_kd=args.inner_kd,
        clip_margin=args.clip_margin,
    )

    humanized_plot_dir = ensure_dir(os.path.join(humanized_root, "plots"))
    humanized_record_dir = ensure_dir(os.path.join(humanized_root, "records"))
    save_phase_csv(humanized_source, os.path.join(humanized_record_dir, "critical_phase_record.csv"))
    plot_critical_points(humanized_source, os.path.join(humanized_plot_dir, "critical_phase_points.png"))
    plot_approach_blend(humanized_source, os.path.join(humanized_plot_dir, "approach_blend_line.png"))
    plot_phase_and_blend_combined(humanized_source, os.path.join(humanized_plot_dir, "critical_phase_and_approach_blend.png"))
    make_humanized_replay_with_approach_video(
        source=humanized_source,
        replay_video_path=humanized_normal["video_path"],
        output_path=os.path.join(humanized_normal_root, "video", "humanized_normal_replay_with_approach.mp4"),
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
    )
    make_humanized_replay_with_approach_video(
        source=humanized_source,
        replay_video_path=humanized_soechting["video_path"],
        output_path=os.path.join(humanized_soechting_root, "video", "humanized_soechting_replay_with_approach.mp4"),
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
    )

    compare_video_dir = ensure_dir(os.path.join(args.result_root, "compare", "video"))
    make_multi_replay_with_approach_video(
        source=humanized_source,
        left_video_path=original_normal["video_path"],
        middle_video_path=humanized_normal["video_path"],
        output_path=os.path.join(compare_video_dir, "original_humanized_normal_with_approach.mp4"),
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
    )
    make_multi_replay_with_approach_video(
        source=humanized_source,
        left_video_path=original_soechting["video_path"],
        middle_video_path=humanized_soechting["video_path"],
        output_path=os.path.join(compare_video_dir, "original_humanized_soechting_with_approach.mp4"),
        control_freq=args.control_freq,
        width=args.width,
        height=args.height,
    )

    write_summary(
        args.result_root,
        humanized_results={"normal": humanized_normal, "soechting": humanized_soechting},
        original_results={"normal": original_normal, "soechting": original_soechting},
        humanized_source=humanized_source,
        original_source=original_source,
    )

    print("[ReplayDemo] Done.")
    print(f"[ReplayDemo] Humanized normal video:   {humanized_normal['video_path']}")
    print(f"[ReplayDemo] Humanized Soechting video:{humanized_soechting['video_path']}")
    print(f"[ReplayDemo] Original normal video:    {original_normal['video_path']}")
    print(f"[ReplayDemo] Original Soechting video: {original_soechting['video_path']}")


if __name__ == "__main__":
    main()