# A_preprocess_human_demo_5.py
# ──────────────────────────────────────────────────────────────
# Simplified approach-aware humanization preprocessor (v5)
#
# Clean rewrite with minimal parameters.  Core pipeline:
#
#   Phase 0 — Detect critical phases
#     Combine TCP speed (slow → near manipulation) and gripper
#     transitions (open↔close) into approach_blend ∈ [0, 1].
#
#   Phase 1 — Per-frame null-space projection
#     Call projector.project() with approach_blend to get human-like
#     joint configs that preserve TCP position.
#
#   Phase 1.5 — Bidirectional EMA smoothing + TCP IK
#     Iterative forward-backward EMA to reduce frame-to-frame jitter,
#     followed by TCP position + approach-scaled orientation correction.
#     Repeats until max delta ≤ threshold or max passes reached.
#
#   Phase 2 — Sequential delta capping + TCP IK correction
#     Walk through frames, cap joint changes to ±MAX_DELTA_DEG/frame,
#     then IK-correct TCP position within the box.
#     If TCP error exceeds threshold, expand the box for that frame.
#
# Key parameters (few, meaningful):
#   w_temporal          Temporal smoothness in projector (default: 15)
#   approach_ori_boost  Orientation correction in critical phases (default: 8)
#   approach_elbow_damp Elbow weight reduction in critical phases (default: 0.9)
#   smooth_alpha        EMA smoothing coefficient (default: 0.15, lower = more)
#   max_delta_deg       Max joint change per frame, degrees (default: 3)
#   gripper_lead/lag    Frames around gripper transitions (default: 10/5)
#   tail_fraction       Last fraction of trajectory as critical (default: 0.05)
# ──────────────────────────────────────────────────────────────

import argparse
import importlib
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import time
import numpy as np
import h5py
import mujoco

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ═══════════════════════════════════════════════════════════════
#  Defaults (sensible for all libero_10 tasks)
# ═══════════════════════════════════════════════════════════════

# Approach detection
SPEED_SMOOTH_WINDOW   = 11       # moving-average for TCP speed
SPEED_THRESH_FRACTION = 0.25     # fraction of max speed → "slow"
SPEED_THRESH_ABS      = 0.0015   # absolute floor (m/frame)
GRIPPER_LEAD_FRAMES   = 16       # frames before gripper transition (SC_notail+smooth default)
GRIPPER_LAG_FRAMES    = 5        # frames after gripper transition
BLEND_SMOOTH_SIGMA    = 5.0      # Gaussian smoothing of blend
TAIL_BLEND_FRACTION   = 0.0      # tail blend disabled (SC_notail+smooth default)
TAIL_BLEND_MAX        = 0.0      # tail blend disabled (SC_notail+smooth default)

# EMA smoothing (Phase 1.5) — SKIPPED by default in SC_notail+smooth
SMOOTH_ALPHA          = 0.15     # EMA coefficient (lower = more smoothing)
MAX_SMOOTH_PASSES     = 4        # max EMA iterations
SMOOTH_DELTA_THRESH   = 5.0      # stop EMA when max delta ≤ this (degrees)
TCP_FIX_ITERS         = 40       # IK iterations for TCP fix after EMA
TCP_FIX_TOL           = 1e-5     # TCP position tolerance (m)
SKIP_EMA_DEFAULT      = True     # skip EMA by default (SC_notail+smooth)

# Delta capping (Phase 2)
MAX_DELTA_DEG         = 3.5      # base max joint change per frame
MAX_DELTA_DEG_EXPAND  = 7.0      # expanded box when TCP error > threshold
TCP_ERR_EXPAND_THRESH = 0.002    # TCP error (m) to trigger box expansion

# Jerk smoothing (Phase 3)
JERK_SMOOTH_SIGMA     = 1.5      # Gaussian sigma for jerk smoothing
JERK_SMOOTH_PASSES    = 2        # number of smooth+IK passes


# ═══════════════════════════════════════════════════════════════
#  Projector import
# ═══════════════════════════════════════════════════════════════

PROJECTOR_MODULES = {
    18: "A_elbow_projector_18",
    19: "A_elbow_projector_19",
    20: "A_elbow_projector_20",
}


def load_projector_class(version: int):
    if version not in PROJECTOR_MODULES:
        raise ValueError(f"Unknown projector {version}. Available: {sorted(PROJECTOR_MODULES.keys())}")
    mod = importlib.import_module(PROJECTOR_MODULES[version])
    return mod.HumanElbowProjector


# ═══════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════

def infer_task_name(hdf5_path: str):
    base = os.path.basename(hdf5_path)
    return base[:-len("_demo.hdf5")] if base.endswith("_demo.hdf5") else base


def load_demo_joints(hdf5_path: str, demo_idx: int):
    with h5py.File(hdf5_path, "r") as f:
        q = np.array(f["data"][f"demo_{demo_idx}"]["obs"]["joint_states"], dtype=np.float32)
    return q[:, :7]


def unwrap_mujoco(sim):
    model, data = sim.model, sim.data
    if hasattr(model, "_model"): model = model._model
    if hasattr(data,  "_data"):  data  = data._data
    return model, data


# ═══════════════════════════════════════════════════════════════
#  Approach detection (clean implementation)
# ═══════════════════════════════════════════════════════════════

def _smooth_1d(signal, window):
    """Centered moving-average."""
    if window <= 1:
        return signal.copy()
    kernel = np.ones(window) / window
    pad = window // 2
    return np.convolve(np.pad(signal, pad, mode='edge'), kernel, mode='valid')[:len(signal)]


def _gaussian_smooth(signal, sigma):
    """1D Gaussian smoothing."""
    if sigma <= 0:
        return signal.copy()
    r = int(3 * sigma)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(signal, r, mode='edge'), k, mode='valid')[:len(signal)]


def compute_approach_blend(tcp_pos, gripper_commands,
                           speed_window=SPEED_SMOOTH_WINDOW,
                           speed_thresh_frac=SPEED_THRESH_FRACTION,
                           speed_thresh_abs=SPEED_THRESH_ABS,
                           gripper_lead=GRIPPER_LEAD_FRAMES,
                           gripper_lag=GRIPPER_LAG_FRAMES,
                           blend_sigma=BLEND_SMOOTH_SIGMA,
                           tail_fraction=TAIL_BLEND_FRACTION,
                           tail_max=TAIL_BLEND_MAX):
    """Compute per-frame approach_blend ∈ [0, 1].

    Combines:
      1. TCP speed (slow → approaching manipulation point)
      2. Gripper transitions (open↔close → grasping/releasing)
      3. Tail boost (end of trajectory)
    """
    T = tcp_pos.shape[0]

    # ── 1. Speed-based blend ──
    speed = np.zeros(T)
    speed[1:] = np.linalg.norm(np.diff(tcp_pos, axis=0), axis=1)
    speed = _smooth_1d(speed, speed_window)

    max_speed = np.max(speed[5:]) if T > 5 else np.max(speed)
    thresh = max(max_speed * speed_thresh_frac, speed_thresh_abs)
    speed_blend = np.clip(1.0 - speed / thresh, 0.0, 1.0)

    # Suppress speed blend before robot starts moving
    first_active = np.argmax(speed > thresh * 0.5)
    if first_active == 0 and speed[0] <= thresh * 0.5:
        speed_blend[:] = 0.0
    else:
        speed_blend[:first_active] = 0.0

    # ── 2. Gripper transition blend ──
    gripper_blend = np.zeros(T)
    for t in range(1, T):
        if np.sign(gripper_commands[t - 1]) != np.sign(gripper_commands[t]) \
           and np.sign(gripper_commands[t - 1]) != 0 \
           and np.sign(gripper_commands[t]) != 0:
            # Ramp around transition
            for dt in range(-gripper_lead, gripper_lag + 1):
                tt = t + dt
                if 0 <= tt < T:
                    if dt < 0:
                        val = 1.0 - abs(dt) / gripper_lead
                    else:
                        val = 1.0 - dt / gripper_lag if gripper_lag > 0 else 1.0
                    gripper_blend[tt] = max(gripper_blend[tt], val)

    # ── 3. Tail blend ──
    # NOTE: DISABLED in SC_notail+smooth config (tail_fraction=0.0, tail_max=0.0).
    #       This code runs but produces zero output.
    tail_blend = np.zeros(T)
    if tail_fraction > 0 and tail_max > 0:
        tail_start = int(T * (1.0 - tail_fraction))
        for t in range(tail_start, T):
            progress = (t - tail_start) / max(1, T - 1 - tail_start)
            tail_blend[t] = tail_max * progress

    # ── Combine: max of all signals + Gaussian smooth ──
    raw = np.maximum(np.maximum(speed_blend, gripper_blend), tail_blend)
    blend = _gaussian_smooth(raw, blend_sigma)
    blend = np.clip(blend, 0.0, 1.0)

    debug = {
        "speed_thresh": thresh,
        "speed_blend": speed_blend,
        "gripper_blend": gripper_blend,
        "tail_blend": tail_blend,
        "smoothed_speed": speed,
    }
    return blend, debug


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Approach-aware humanization preprocessor v5")
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", default="humanized_demos")
    ap.add_argument("--out_name", default=None)
    ap.add_argument("--projector", type=int, default=20, choices=sorted(PROJECTOR_MODULES.keys()))

    # Projector weights (forwarded) — SC_notail+smooth defaults
    ap.add_argument("--w_temporal", type=float, default=30.0)
    ap.add_argument("--w_ori", type=float, default=0.0)
    ap.add_argument("--approach_ori_boost", type=float, default=14.0)
    ap.add_argument("--approach_elbow_damp", type=float, default=0.95)
    ap.add_argument("--w_elbow", type=float, default=36.0)
    ap.add_argument("--w_link7", type=float, default=6.0)
    ap.add_argument("--w_posture", type=float, default=0.05,
                    help="Stay-near-demo posture prior weight (default: 0.05)")

    # Max deviation from demo (hard clamp after projection)
    ap.add_argument("--max_dev_deg", type=float, default=20.0,
                    help="Max per-joint deviation from demo joints, degrees (default: 20, SC_notail+smooth)")
    ap.add_argument("--approach_dev_reduce", type=float, default=0.5,
                    help="Reduce max_dev by this fraction at blend=1.0 (default: 0.5, SC_notail+smooth)")

    # Approach detection
    ap.add_argument("--speed_thresh_frac", type=float, default=SPEED_THRESH_FRACTION)
    ap.add_argument("--gripper_lead", type=int, default=GRIPPER_LEAD_FRAMES)
    ap.add_argument("--gripper_lag", type=int, default=GRIPPER_LAG_FRAMES)
    ap.add_argument("--tail_fraction", type=float, default=TAIL_BLEND_FRACTION)
    ap.add_argument("--tail_max", type=float, default=TAIL_BLEND_MAX)
    ap.add_argument("--blend_sigma", type=float, default=BLEND_SMOOTH_SIGMA)

    # EMA smoothing
    ap.add_argument("--smooth_alpha", type=float, default=SMOOTH_ALPHA,
                    help="EMA coefficient; lower = more smoothing (default: 0.15)")
    ap.add_argument("--skip_ema", action="store_true", default=True,
                    help="Skip EMA smoothing phase (default: True for SC_notail+smooth)")
    ap.add_argument("--no_skip_ema", dest="skip_ema", action="store_false",
                    help="Enable EMA smoothing phase")
    ap.add_argument("--ori_weight", type=float, default=1.0,
                    help="Orientation correction weight in EMA TCP fix (default: 1.0)")

    # Delta capping
    ap.add_argument("--max_delta_deg", type=float, default=MAX_DELTA_DEG)
    ap.add_argument("--max_delta_expand", type=float, default=MAX_DELTA_DEG_EXPAND)
    ap.add_argument("--tcp_err_expand", type=float, default=TCP_ERR_EXPAND_THRESH)

    # Jerk smoothing (Phase 3)
    ap.add_argument("--smooth_jerk", action="store_true", default=True,
                    help="Enable Phase 3 jerk-minimizing smoothing (default: True for SC_notail+smooth)")
    ap.add_argument("--no_smooth_jerk", dest="smooth_jerk", action="store_false",
                    help="Disable Phase 3 jerk-minimizing smoothing")
    ap.add_argument("--jerk_sigma", type=float, default=JERK_SMOOTH_SIGMA,
                    help="Gaussian sigma for jerk smoothing (default: 1.5)")
    ap.add_argument("--jerk_passes", type=int, default=JERK_SMOOTH_PASSES,
                    help="Number of smooth+IK passes (default: 2)")

    args = ap.parse_args()

    # ─── Setup ───
    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Projector: v{args.projector}")
    print(f"[Info] w_temporal={args.w_temporal}, w_posture={args.w_posture}, "
          f"approach_ori_boost={args.approach_ori_boost}, "
          f"approach_elbow_damp={args.approach_elbow_damp}")

    task_name = infer_task_name(args.hdf5)
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    # Output paths
    os.makedirs(args.out_dir, exist_ok=True)
    out_base = args.out_name or f"{task_name}_demo_{args.demo_idx}_humanized"
    out_npz  = os.path.join(args.out_dir, f"{out_base}.npz")
    out_dbg  = os.path.join(args.out_dir, f"{out_base}_debug.txt")

    # ─── Build env + projector ───
    env = ControlEnv(
        bddl_file_name=bddl_path, robots=["Panda"],
        controller="JOINT_POSITION", has_renderer=False,
        use_camera_obs=False, horizon=1000, ignore_done=True, hard_reset=True,
    )
    sim = env.sim
    model, data = unwrap_mujoco(sim)

    projector = HumanElbowProjector(
        arm_joint_names=["robot0_joint1", "robot0_joint2", "robot0_joint3",
                         "robot0_joint4", "robot0_joint5", "robot0_joint6", "robot0_joint7"],
        shoulder_body="robot0_link2", elbow_body="robot0_link4",
        wrist_body="robot0_link6",
        w_temporal=args.w_temporal,
        w_ori=args.w_ori,
        approach_ori_boost=args.approach_ori_boost,
        approach_elbow_damp=args.approach_elbow_damp,
        w_elbow=args.w_elbow,
        w_link7=args.w_link7,
        w_posture=args.w_posture,
    )
    projector.bind(sim)

    # ─── Load demo ───
    q_demo = load_demo_joints(args.hdf5, args.demo_idx)
    T = q_demo.shape[0]
    print(f"[Info] Demo: {T} frames")

    with h5py.File(args.hdf5, "r") as f:
        actions = np.array(f["data"][f"demo_{args.demo_idx}"]["actions"], dtype=np.float32)
        gripper_cmds = actions[:, 6]

    # ─── Body IDs ───
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")

    # ─── Phase 0: Compute approach blend ───
    print("[Phase 0] Detecting critical phases ...")
    tcp_positions = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:] = 0.0; data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()

    approach_blend, blend_debug = compute_approach_blend(
        tcp_positions, gripper_cmds,
        speed_thresh_frac=args.speed_thresh_frac,
        gripper_lead=args.gripper_lead, gripper_lag=args.gripper_lag,
        tail_fraction=args.tail_fraction, tail_max=args.tail_max,
        blend_sigma=args.blend_sigma,
    )

    n_crit = int(np.sum(approach_blend > 0.5))
    print(f"[Phase 0] Critical frames (blend>0.5): {n_crit}/{T} ({100*n_crit/T:.1f}%)")
    print(f"[Phase 0] Speed threshold: {blend_debug['speed_thresh']*1000:.2f} mm/frame")

    # ─── Phase 1: Per-frame projection ───
    print("[Phase 1] Per-frame null-space projection ...")
    t0 = time.time()
    q_human = np.zeros_like(q_demo)

    for t in range(T):
        _t_frame = time.time()
        data.qpos[:7] = q_demo[t]
        model, data = unwrap_mujoco(sim)
        mujoco.mj_fwdPosition(model, data)

        qpos_new, dbg = projector.project(
            (model, data), qpos_in=q_demo[t],
            return_debug=True, approach_blend=approach_blend[t],
        )
        q_human[t] = qpos_new[:7].astype(np.float32)
        _dt_frame = time.time() - _t_frame

        if t % 50 == 0 or t < 3:
            print(f"  t={t}/{T}  TCP_err={dbg['tcp_err']:.5f}  "
                  f"blend={approach_blend[t]:.3f}  ori_err={dbg['ori_err_deg']:.2f}°"
                  f"  frame_time={_dt_frame*1000:.1f}ms",
                  flush=True)

    print(f"[Phase 1] Done ({time.time()-t0:.1f}s)")

    # ─── Phase 1a: Adaptive deviation clamp from demo joints ───
    # In approach phases (blend > 0), reduce allowed deviation to stay closer to demo.
    if args.max_dev_deg > 0:
        MAX_DEV_RAD = np.deg2rad(args.max_dev_deg)
        # Per-frame adaptive max: reduce by approach_dev_reduce * blend
        adapt_factor = 1.0 - args.approach_dev_reduce * approach_blend  # (T,)
        per_frame_max = MAX_DEV_RAD * adapt_factor[:, None]  # (T, 7)

        dev_before = np.abs(q_human - q_demo)
        n_clamped = int(np.sum(dev_before > per_frame_max))
        max_dev_before = np.degrees(dev_before.max())

        q_human = np.clip(q_human, q_demo - per_frame_max, q_demo + per_frame_max)

        dev_after = np.abs(q_human - q_demo)
        max_dev_after = np.degrees(dev_after.max())
        min_allowed = np.degrees(per_frame_max.min())
        print(f"[Phase 1a] Adaptive dev clamp: base ±{args.max_dev_deg}°, "
              f"reduce={args.approach_dev_reduce}, min_allowed={min_allowed:.1f}°")
        print(f"[Phase 1a] max dev {max_dev_before:.1f}° → {max_dev_after:.1f}° "
              f"({n_clamped} values clamped)")

    # ─── Helper functions (shared by Phase 1.5 and Phase 2) ───
    SETTLE = 5
    robot_lo = projector.robot_lo
    robot_hi = projector.robot_hi

    def _jac_pos(body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, projector.dof_adrs]

    def _jac_rot(body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jr[:, projector.dof_adrs]

    def _ori_error(R_target, R_current):
        """Rotation error as axis-angle vector."""
        R_err = R_target @ R_current.T
        trace = np.clip(R_err.trace(), -1.0, 3.0)
        angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        if angle < 1e-8:
            return np.zeros(3)
        w = np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        w_norm = np.linalg.norm(w)
        if w_norm < 1e-10:
            return np.zeros(3)
        return (angle / w_norm) * w

    def fix_tcp_with_ori(q_arm, tcp_target, R_target, ori_weight=1.0):
        """Combined position + orientation IK correction.
        NOTE: Only used by Phase 1.5 (EMA smoothing), which is SKIPPED
              in the default SC_notail+smooth config.
        """
        qa = q_arm.copy()
        I6 = np.eye(6)
        damp = 1e-5
        for _ in range(TCP_FIX_ITERS):
            data.qpos[:] = 0.0; data.qpos[:7] = qa
            mujoco.mj_fwdPosition(model, data)
            e_pos = tcp_target - data.xpos[tcp_id]
            R_cur = data.xmat[tcp_id].reshape(3, 3)
            e_ori = _ori_error(R_target, R_cur) * ori_weight
            e6 = np.concatenate([e_pos, e_ori])
            if np.linalg.norm(e_pos) < TCP_FIX_TOL and np.linalg.norm(e_ori) < 0.01:
                break
            Jp = _jac_pos(tcp_id)
            Jr = _jac_rot(tcp_id)
            J6 = np.vstack([Jp, Jr * ori_weight])
            JJT = J6 @ J6.T + damp * I6
            dq = J6.T @ np.linalg.solve(JJT, e6)
            dq = np.clip(dq, -0.005, 0.005)
            qa = np.clip(qa + dq, robot_lo, robot_hi)
        return qa

    # ─── Pre-compute TCP position AND orientation targets ───
    tcp_targets = np.zeros((T, 3))
    tcp_ori_targets = np.zeros((T, 3, 3))
    for t in range(T):
        data.qpos[:] = 0.0; data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_targets[t] = data.xpos[tcp_id].copy()
        tcp_ori_targets[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    # ─── Phase 1.5: Bidirectional EMA smoothing + TCP IK ───
    # NOTE: SKIPPED by default in SC_notail+smooth config (skip_ema=True).
    #       Phase 1.5 is only used when --no_skip_ema is explicitly passed.
    #       Phase 3 jerk smoothing replaces this with better results.
    if args.skip_ema:
        print("[Phase 1.5] SKIPPED (--skip_ema)")
    else:
        print(f"[Phase 1.5] Bidirectional EMA (alpha={args.smooth_alpha}) ...")
        q_ema = q_human.copy()
        prev_max_delta = float('inf')

        for pass_i in range(MAX_SMOOTH_PASSES):
            dq = np.abs(np.diff(q_ema[SETTLE:], axis=0))
            max_delta_deg = np.degrees(dq.max())

            if max_delta_deg <= SMOOTH_DELTA_THRESH:
                print(f"  [EMA] Pass {pass_i}: max_delta={max_delta_deg:.2f}° "
                      f"≤ {SMOOTH_DELTA_THRESH}° → done")
                break

            if pass_i > 0 and max_delta_deg > prev_max_delta * 1.1:
                print(f"  [EMA] Pass {pass_i}: max_delta={max_delta_deg:.2f}° > "
                      f"prev={prev_max_delta:.2f}° → reverting & stopping")
                q_ema = q_ema_backup.copy()
                break

            q_ema_backup = q_ema.copy()
            prev_max_delta = max_delta_deg
            print(f"  [EMA] Pass {pass_i}: max_delta={max_delta_deg:.2f}° → smoothing",
                  flush=True)

            alpha = args.smooth_alpha

            # Forward EMA
            q_fwd = q_ema.copy()
            for t in range(SETTLE + 1, T):
                q_fwd[t] = alpha * q_ema[t] + (1.0 - alpha) * q_fwd[t - 1]

            # Backward EMA
            q_bwd = q_fwd.copy()
            for t in range(T - 2, SETTLE, -1):
                q_bwd[t] = alpha * q_fwd[t] + (1.0 - alpha) * q_bwd[t + 1]

            # Average + clamp
            q_new = (q_fwd + q_bwd) / 2.0
            q_new[:SETTLE + 1] = q_ema[:SETTLE + 1]  # preserve settle frames
            q_new = np.clip(q_new, robot_lo, robot_hi)

            # TCP IK correction (position + approach-scaled orientation)
            t0_ik = time.time()
            for t in range(SETTLE + 1, T):
                ow_t = args.ori_weight * approach_blend[t]
                q_new[t] = fix_tcp_with_ori(
                    q_new[t], tcp_targets[t], tcp_ori_targets[t], ori_weight=ow_t)

            print(f"  [EMA] Pass {pass_i}: TCP IK fix took {time.time()-t0_ik:.1f}s")
            q_ema = q_new

        q_human = q_ema

    # ─── Phase 2: Sequential delta capping + TCP IK ───
    MAX_DELTA_RAD = np.deg2rad(args.max_delta_deg)
    MAX_DELTA_EXP = np.deg2rad(args.max_delta_expand)
    TCP_EXPAND    = args.tcp_err_expand
    IK_ITERS      = 50

    print(f"[Phase 2] Delta capping: {args.max_delta_deg}°/frame "
          f"(expand to {args.max_delta_expand}° if TCP err > {args.tcp_err_expand*1000:.1f}mm) ...")

    q_capped = q_human.copy()
    n_expanded = 0
    tcp_errs = []
    t0 = time.time()

    I3 = np.eye(3)
    I6 = np.eye(6)
    for t in range(SETTLE + 1, T):
        q_prev = q_capped[t - 1]

        # Adaptive delta cap: larger during approach phases for better IK correction
        blend_t = approach_blend[t]
        adapt_cap = MAX_DELTA_RAD + (MAX_DELTA_EXP - MAX_DELTA_RAD) * blend_t * 0.5
        # At blend=0: 3.5°, at blend=1: ~5.25°

        # Proportional scaling: scale the change vector to fit within the cap
        # instead of per-joint independent clipping (which breaks null-space structure)
        delta = q_human[t] - q_prev
        max_ratio = np.max(np.abs(delta) / adapt_cap)
        if max_ratio > 1.0:
            delta = delta / max_ratio  # scale down proportionally
        qa = np.clip(q_prev + delta, robot_lo, robot_hi)

        # Save projector's intended configuration (before IK distortion)
        q_target = qa.copy()

        # Box constraints for IK correction (keeps IK within delta cap of q_prev)
        box_lo = np.maximum(q_prev - adapt_cap, robot_lo)
        box_hi = np.minimum(q_prev + adapt_cap, robot_hi)

        # Approach-scaled orientation weight for IK
        # Only apply orientation correction in clearly approach phases
        ow_t = args.ori_weight * approach_blend[t]

        I7 = np.eye(7)
        # IK to fix TCP position + orientation (approach-scaled) within box
        # Uses null-space projection to preserve projector's Soechting targeting
        if ow_t > 0.01:
            for _ in range(IK_ITERS):
                data.qpos[:] = 0.0; data.qpos[:7] = qa
                mujoco.mj_fwdPosition(model, data)
                e_pos = tcp_targets[t] - data.xpos[tcp_id]
                pos_err = np.linalg.norm(e_pos)
                if pos_err < 1e-5:
                    break
                R_cur = data.xmat[tcp_id].reshape(3, 3)
                e_ori = _ori_error(tcp_ori_targets[t], R_cur) * ow_t
                e6 = np.concatenate([e_pos, e_ori])
                Jp = _jac_pos(tcp_id)
                Jr = _jac_rot(tcp_id)
                J6 = np.vstack([Jp, Jr * ow_t])
                JJT = J6 @ J6.T + 1e-5 * I6
                J_pinv = J6.T @ np.linalg.solve(JJT, I6)
                dq_tcp = J_pinv @ e6
                # Null-space term: push toward projector's intent without affecting TCP
                N = I7 - J_pinv @ J6
                dq_null = N @ (q_target - qa)
                dq = dq_tcp + 0.5 * dq_null
                dq = np.clip(dq, -0.003, 0.003)
                qa = np.clip(qa + dq, box_lo, box_hi)
        else:
            for _ in range(IK_ITERS):
                data.qpos[:] = 0.0; data.qpos[:7] = qa
                mujoco.mj_fwdPosition(model, data)
                e_pos = tcp_targets[t] - data.xpos[tcp_id]
                if np.linalg.norm(e_pos) < 1e-5:
                    break
                Jp = _jac_pos(tcp_id)
                JJT = Jp @ Jp.T + 1e-5 * I3
                J_pinv = Jp.T @ np.linalg.solve(JJT, I3)
                dq_tcp = J_pinv @ e_pos
                # Null-space term: push toward projector's intent without affecting TCP
                N = I7 - J_pinv @ Jp
                dq_null = N @ (q_target - qa)
                dq = dq_tcp + 0.5 * dq_null
                dq = np.clip(dq, -0.003, 0.003)
                qa = np.clip(qa + dq, box_lo, box_hi)

        # Check TCP error — expand box if needed
        data.qpos[:] = 0.0; data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_err = float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))

        if tcp_err > TCP_EXPAND:
            n_expanded += 1
            # Proportional scaling with expanded cap
            adapt_cap_exp = np.full(7, MAX_DELTA_EXP)
            delta_exp = q_human[t] - q_prev
            max_ratio_exp = np.max(np.abs(delta_exp) / adapt_cap_exp)
            if max_ratio_exp > 1.0:
                delta_exp = delta_exp / max_ratio_exp
            qa = np.clip(q_prev + delta_exp, robot_lo, robot_hi)
            q_target_exp = qa.copy()
            box_lo_exp = np.maximum(q_prev - MAX_DELTA_EXP, robot_lo)
            box_hi_exp = np.minimum(q_prev + MAX_DELTA_EXP, robot_hi)

            for _ in range(IK_ITERS * 2):
                data.qpos[:] = 0.0; data.qpos[:7] = qa
                mujoco.mj_fwdPosition(model, data)
                e_pos = tcp_targets[t] - data.xpos[tcp_id]
                if np.linalg.norm(e_pos) < 5e-6:
                    break
                if ow_t > 0:
                    R_cur = data.xmat[tcp_id].reshape(3, 3)
                    e_ori = _ori_error(tcp_ori_targets[t], R_cur) * ow_t
                    e6 = np.concatenate([e_pos, e_ori])
                    Jp = _jac_pos(tcp_id)
                    Jr = _jac_rot(tcp_id)
                    J6 = np.vstack([Jp, Jr * ow_t])
                    JJT = J6 @ J6.T + 1e-5 * I6
                    J_pinv = J6.T @ np.linalg.solve(JJT, I6)
                    dq_tcp = J_pinv @ e6
                    N = I7 - J_pinv @ J6
                    dq_null = N @ (q_target_exp - qa)
                    dq = dq_tcp + 0.5 * dq_null
                else:
                    Jp = _jac_pos(tcp_id)
                    JJT = Jp @ Jp.T + 1e-5 * I3
                    J_pinv = Jp.T @ np.linalg.solve(JJT, I3)
                    dq_tcp = J_pinv @ e_pos
                    N = I7 - J_pinv @ Jp
                    dq_null = N @ (q_target_exp - qa)
                    dq = dq_tcp + 0.5 * dq_null
                dq = np.clip(dq, -0.005, 0.005)
                qa = np.clip(qa + dq, box_lo_exp, box_hi_exp)

        data.qpos[:] = 0.0; data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_errs.append(float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])))
        q_capped[t] = qa

    q_human = q_capped
    tcp_errs = np.array(tcp_errs)
    dq_final = np.abs(np.diff(q_human[SETTLE:], axis=0))
    print(f"[Phase 2] Done ({time.time()-t0:.1f}s)")
    print(f"[Phase 2] Expanded frames: {n_expanded}/{T}")
    print(f"[Phase 2] Max delta: {np.degrees(dq_final.max()):.2f}°")
    print(f"[Phase 2] TCP err: max={tcp_errs.max()*1000:.3f}mm mean={tcp_errs.mean()*1000:.3f}mm")

    # ─── Phase 3: Jerk-minimizing smoothing ───
    if args.smooth_jerk:
        JERK_SIGMA  = args.jerk_sigma
        JERK_PASSES = args.jerk_passes
        print(f"[Phase 3] Jerk-minimizing smoothing (sigma={JERK_SIGMA}, passes={JERK_PASSES}) ...")
        t0_jerk = time.time()

        # Measure jerk before
        d3_before = np.diff(q_human[SETTLE:], n=3, axis=0)
        raw_jerk_before = np.mean(d3_before**2)

        q_smooth = q_human.copy()

        # Re-cap limit: use expanded delta cap from Phase 2
        JERK_DELTA_CAP = MAX_DELTA_EXP

        for pass_i in range(JERK_PASSES):
            # Step 1: Gaussian smooth each joint independently
            q_gauss = q_smooth.copy()
            for j in range(7):
                seg = q_smooth[SETTLE:, j].copy()
                seg_smooth = _gaussian_smooth(seg, JERK_SIGMA)
                q_gauss[SETTLE:, j] = seg_smooth
            q_gauss[:SETTLE + 1] = q_smooth[:SETTLE + 1]
            q_gauss = np.clip(q_gauss, robot_lo, robot_hi)

            # Step 2: Sequential forward pass — proportional delta re-cap
            #         + box-constrained TCP IK fix (preserves delta budget)
            t0_ik = time.time()
            for t in range(SETTLE + 1, T):
                # Proportional re-cap relative to previous smoothed frame
                delta = q_gauss[t] - q_smooth[t - 1]
                max_ratio = np.max(np.abs(delta) / JERK_DELTA_CAP)
                if max_ratio > 1.0:
                    delta = delta / max_ratio
                qa = np.clip(q_smooth[t - 1] + delta, robot_lo, robot_hi)

                # Box constraints: stay within delta cap of previous frame
                box_lo_t = np.maximum(q_smooth[t - 1] - JERK_DELTA_CAP, robot_lo)
                box_hi_t = np.minimum(q_smooth[t - 1] + JERK_DELTA_CAP, robot_hi)

                # Save smoothed target for null-space push
                q_target_t = qa.copy()

                # Position-only IK within box (fast, 30 iters)
                for _ in range(30):
                    data.qpos[:] = 0.0; data.qpos[:7] = qa
                    mujoco.mj_fwdPosition(model, data)
                    e_pos = tcp_targets[t] - data.xpos[tcp_id]
                    if np.linalg.norm(e_pos) < 1e-5:
                        break
                    Jp = _jac_pos(tcp_id)
                    JJT = Jp @ Jp.T + 1e-5 * I3
                    J_pinv = Jp.T @ np.linalg.solve(JJT, I3)
                    dq_tcp = J_pinv @ e_pos
                    N = I7 - J_pinv @ Jp
                    dq_null = N @ (q_target_t - qa)
                    dq = dq_tcp + 0.3 * dq_null
                    dq = np.clip(dq, -0.003, 0.003)
                    qa = np.clip(qa + dq, box_lo_t, box_hi_t)

                q_smooth[t] = qa

            # Measure improvement this pass
            d3_pass = np.diff(q_smooth[SETTLE:], n=3, axis=0)
            jerk_pass = np.mean(d3_pass**2)
            dq_pass = np.abs(np.diff(q_smooth[SETTLE:], axis=0))
            print(f"  [Phase 3] Pass {pass_i}: jerk {raw_jerk_before:.6f} → {jerk_pass:.6f} "
                  f"({100*(jerk_pass - raw_jerk_before)/max(raw_jerk_before, 1e-12):+.1f}%), "
                  f"max_delta={np.degrees(dq_pass.max()):.2f}°, "
                  f"IK={time.time()-t0_ik:.1f}s", flush=True)

        q_human = q_smooth

        # Final Phase 3 stats
        d3_after = np.diff(q_human[SETTLE:], n=3, axis=0)
        raw_jerk_after = np.mean(d3_after**2)
        dq_final_j = np.abs(np.diff(q_human[SETTLE:], axis=0))
        tcp_errs_j = []
        for t in range(SETTLE + 1, T):
            data.qpos[:] = 0.0; data.qpos[:7] = q_human[t]
            mujoco.mj_fwdPosition(model, data)
            tcp_errs_j.append(float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])))
        tcp_errs_j = np.array(tcp_errs_j)
        print(f"[Phase 3] Done ({time.time()-t0_jerk:.1f}s)")
        print(f"[Phase 3] Raw jerk: {raw_jerk_before:.6f} → {raw_jerk_after:.6f} "
              f"({100*(raw_jerk_after - raw_jerk_before)/max(raw_jerk_before, 1e-12):+.1f}%)")
        print(f"[Phase 3] Max delta: {np.degrees(dq_final_j.max()):.2f}°")
        print(f"[Phase 3] TCP err: max={tcp_errs_j.max()*1000:.3f}mm "
              f"mean={tcp_errs_j.mean()*1000:.3f}mm")
        # Update tcp_errs for debug output
        tcp_errs = tcp_errs_j
    else:
        print("[Phase 3] SKIPPED (no --smooth_jerk)")

    # ─── Save ───
    np.savez(
        out_npz,
        task_name=task_name,
        demo_idx=args.demo_idx,
        joint_states_demo=q_demo,
        joint_states_human=q_human,
        gripper_commands_demo=gripper_cmds,
        gripper_commands_human=gripper_cmds.copy(),
        approach_blend=approach_blend,
        tcp_speed=blend_debug.get("smoothed_speed", np.zeros(T)),
    )

    # ─── Debug file ───
    with open(out_dbg, "w") as f:
        f.write(f"# Preprocessor v5 + Projector v{args.projector}\n")
        f.write(f"# w_temporal={args.w_temporal} approach_ori_boost={args.approach_ori_boost} "
                f"approach_elbow_damp={args.approach_elbow_damp}\n")
        f.write(f"# max_delta={args.max_delta_deg}° expand={args.max_delta_expand}°\n")
        f.write(f"# T={T} critical_frames={n_crit} expanded_frames={n_expanded}\n")
        f.write(f"# TCP_err: max={tcp_errs.max()*1000:.3f}mm mean={tcp_errs.mean()*1000:.3f}mm\n")
        f.write(f"# Max_delta_final: {np.degrees(dq_final.max()):.2f}°\n\n")
        for t in range(T):
            f.write(f"t={t:04d} blend={approach_blend[t]:.3f} "
                    + " ".join(f"j{j+1}={np.degrees(q_human[t,j]):+.4f}" for j in range(7))
                    + "\n")

    print(f"[OK] Saved to {out_npz}")
    print(f"     Debug: {out_dbg}")

    try:
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
