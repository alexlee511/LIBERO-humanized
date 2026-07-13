# A_preprocess_human_demo_14.py
# ──────────────────────────────────────────────────────────────
# Tiered approach-aware humanization preprocessor (v14)
# Based on v13: Fix E kept, terminal blend reverted to 0.40
#
# Fix A: All-phase holding ramp — loop ALL close→open pairs + terminal
# Fix B: Last 10% of each holding ramp linearly increases blend to 1.0
# Fix C: Terminal blend ramp — last 30 frames ramp to 0.40 (reverted from v13's 1.0)
# Fix D: Free-phase deviation cap — 60° max from original per joint
# Fix E: Phase 2/3 box intersection with demo-relative deviation cap
#        (prevents cumulative IK drift beyond Phase 1a limits)
#
# Blend priority: gripper > holding ramp > terminal ramp
#
# Pipeline:
#   Phase 0  — Detect critical phases (no speed tier)
#   Phase 1  — Per-frame null-space projection (projector v20)
#   Phase 1a — 3-tier deviation clamp (free=60° / partial=20° / critical=8°)
#   Phase 2  — Sequential delta capping + TCP IK (5.0°/frame) + dev re-check
#   Phase 3  — Jerk-minimizing Gaussian smoothing + dev re-check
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
#  Defaults
# ═══════════════════════════════════════════════════════════════

# --- Approach detection ---
SPEED_SMOOTH_WINDOW   = 11       # moving-average window for TCP speed
SPEED_THRESH_FRACTION = 0.18     # fraction of max speed → "slow"
SPEED_THRESH_ABS      = 0.0015   # absolute floor (m / frame)
GRIPPER_LEAD_FRAMES   = 50       # frames before gripper transition
GRIPPER_LAG_FRAMES    = 20        # frames after gripper transition
BLEND_SMOOTH_SIGMA    = 5.0      # Gaussian smoothing of final blend

# --- Tiered importance ---
# (Level 1 speed slowdown REMOVED in v8)
HOLDING_BLEND_VALUE   = 0.40     # Level 1.5: peak blend during placing ramp
HOLDING_RAMP_FRACTION = 0.70     # fraction of holding phase where ramp is active (last 70%)
HOLDING_FINAL_FRACTION = 0.10    # last 10% of ramp → blend linearly to 1.0
TERMINAL_RAMP_FRAMES  = 30       # last N frames always ramp blend to terminal_blend_value
TERMINAL_BLEND_VALUE  = 0.40     # max blend at end of trajectory — v14: reverted to 0.4 (v13's 1.0 caused regressions)
FREE_DEV_CAP_DEG      = 60.0     # max deviation from original in free phase (degrees)
PAUSE_BLEND_VALUE     = 0.75     # Level 2: blend for TCP pauses
# Level 3: gripper transition → ramp up to 1.0 (hardcoded)

# --- Pause detection ---
PAUSE_SPEED_FRACTION  = 0.12     # fraction of speed_thresh → "paused"
MIN_PAUSE_FRAMES      = 3        # min consecutive near-zero-speed frames

# --- EMA smoothing (Phase 1.5) — SKIPPED by default ---
SMOOTH_ALPHA          = 0.15
MAX_SMOOTH_PASSES     = 4
SMOOTH_DELTA_THRESH   = 5.0
TCP_FIX_ITERS         = 40
TCP_FIX_TOL           = 1e-5
SKIP_EMA_DEFAULT      = True

# --- Delta capping (Phase 2) ---
MAX_DELTA_DEG         = 5.0      # v11: loosened from 4.0 (combined with 3-tier dev)
MAX_DELTA_DEG_EXPAND  = 7.0      # expanded cap when TCP err > threshold
TCP_ERR_EXPAND_THRESH = 0.002    # TCP error (m) to trigger expansion

# --- Jerk smoothing (Phase 3) ---
JERK_SMOOTH_SIGMA     = 1.5
JERK_SMOOTH_PASSES    = 2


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
        raise ValueError(f"Unknown projector {version}. "
                         f"Available: {sorted(PROJECTOR_MODULES.keys())}")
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
        q = np.array(f["data"][f"demo_{demo_idx}"]["obs"]["joint_states"],
                      dtype=np.float32)
    return q[:, :7]


def unwrap_mujoco(sim):
    model, data = sim.model, sim.data
    if hasattr(model, "_model"): model = model._model
    if hasattr(data,  "_data"):  data  = data._data
    return model, data


# ═══════════════════════════════════════════════════════════════
#  Signal processing
# ═══════════════════════════════════════════════════════════════

def _smooth_1d(signal, window):
    """Centred moving-average."""
    if window <= 1:
        return signal.copy()
    kernel = np.ones(window) / window
    pad = window // 2
    return np.convolve(np.pad(signal, pad, mode='edge'),
                       kernel, mode='valid')[:len(signal)]


def _gaussian_smooth(signal, sigma):
    """1-D Gaussian smoothing."""
    if sigma <= 0:
        return signal.copy()
    r = int(3 * sigma)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(signal, r, mode='edge'),
                       k, mode='valid')[:len(signal)]


# ═══════════════════════════════════════════════════════════════
#  Approach detection — tiered importance (v6)
# ═══════════════════════════════════════════════════════════════

def compute_approach_blend(tcp_pos, gripper_commands,
                           speed_window=SPEED_SMOOTH_WINDOW,
                           speed_thresh_frac=SPEED_THRESH_FRACTION,
                           speed_thresh_abs=SPEED_THRESH_ABS,
                           gripper_lead=GRIPPER_LEAD_FRAMES,
                           gripper_lag=GRIPPER_LAG_FRAMES,
                           blend_sigma=BLEND_SMOOTH_SIGMA,
                           holding_blend_value=HOLDING_BLEND_VALUE,
                           holding_ramp_fraction=HOLDING_RAMP_FRACTION,
                           holding_final_fraction=HOLDING_FINAL_FRACTION,
                           terminal_ramp_frames=TERMINAL_RAMP_FRAMES,
                           terminal_blend_value=TERMINAL_BLEND_VALUE,
                           pause_blend_value=PAUSE_BLEND_VALUE,
                           pause_speed_frac=PAUSE_SPEED_FRACTION,
                           min_pause_frames=MIN_PAUSE_FRAMES):
    """Per-frame approach_blend ∈ [0, 1] with importance tiers (v12).

    Level 3   (max 1.0)  — Gripper phase change (open ↔ close)
    Level 2   (max 0.75) — TCP pause (near-standstill ≥ min_pause_frames)
    Level 1.5 (max 1.0)  — Holding ramp (ALL phases; last 10% ramps to 1.0)
    Level 1   (max 0.40) — Terminal ramp (last N frames of trajectory)

    Priority: gripper > holding ramp > terminal ramp (combined via max).
    All tiers are combined via element-wise max, then Gaussian-smoothed.
    """
    T = tcp_pos.shape[0]

    # ── TCP speed ──
    speed = np.zeros(T)
    speed[1:] = np.linalg.norm(np.diff(tcp_pos, axis=0), axis=1)
    speed = _smooth_1d(speed, speed_window)

    max_speed = np.max(speed[5:]) if T > 5 else np.max(speed)
    thresh = max(max_speed * speed_thresh_frac, speed_thresh_abs)

    # First active frame — suppress initial stationary pose
    first_active = int(np.argmax(speed > thresh * 0.5))
    if first_active == 0 and speed[0] <= thresh * 0.5:
        first_active = T  # edge case: never active

    # ── Level 1: Speed slowdown — REMOVED in v8 ──
    # (speed_blend is always zero; kept for debug output compatibility)
    speed_blend = np.zeros(T)

    # ── Level 2: Low-speed pause detection ──
    pause_thresh = thresh * pause_speed_frac
    pause_blend = np.zeros(T)

    # Scan for runs of ≥ min_pause_frames consecutive near-zero-speed frames
    # (only AFTER first_active — initial pose is NOT a pause)
    in_pause = False
    run_start = 0
    for t in range(first_active, T):
        if speed[t] < pause_thresh:
            if not in_pause:
                run_start = t
                in_pause = True
        else:
            if in_pause:
                if t - run_start >= min_pause_frames:
                    pause_blend[run_start:t] = pause_blend_value
                in_pause = False
    # Trailing pause at end of trajectory
    if in_pause and T - run_start >= min_pause_frames:
        pause_blend[run_start:T] = pause_blend_value

    # ── Level 3: Gripper transition (max 1.0) ──
    gripper_blend = np.zeros(T)
    gripper_transitions = []
    for t in range(1, T):
        if (np.sign(gripper_commands[t - 1]) != np.sign(gripper_commands[t])
                and np.sign(gripper_commands[t - 1]) != 0
                and np.sign(gripper_commands[t]) != 0):
            gripper_transitions.append(t)
            for dt in range(-gripper_lead, gripper_lag + 1):
                tt = t + dt
                if 0 <= tt < T:
                    if dt < 0:
                        val = 1.0 - abs(dt) / gripper_lead
                    else:
                        val = (1.0 - dt / gripper_lag) if gripper_lag > 0 else 1.0
                    gripper_blend[tt] = max(gripper_blend[tt], val)

    # ── Level 1.5: Holding phase — placing ramp (ALL close→open pairs) ──
    # Ramps blend in the LAST portion of each holding phase (gripper closed).
    # Fix A: loops through ALL close transitions, not just the first.
    # Fix B: last 10% of each ramp linearly increases blend from
    #        holding_blend_value to 1.0.
    holding_blend = np.zeros(T)
    if gripper_transitions and holding_blend_value > 0:
        gripper_closed = gripper_commands > 0
        # Collect ALL close transitions
        close_transitions = [gt for gt in gripper_transitions
                             if gripper_commands[min(gt, T - 1)] > 0]
        for close_t in close_transitions:
            # Find the next open transition after this close, or end of traj
            next_open_t = T
            for gt in gripper_transitions:
                if gt > close_t and gripper_commands[min(gt, T - 1)] < 0:
                    next_open_t = gt
                    break
            holding_len = next_open_t - close_t
            if holding_len <= 0:
                continue
            ramp_start = close_t + int((1.0 - holding_ramp_fraction) * holding_len)
            ramp_end = next_open_t  # exclusive
            ramp_len = ramp_end - ramp_start
            # Fix B: last holding_final_fraction of the ramp → blend to 1.0
            final_start = ramp_end - max(1, int(holding_final_fraction * ramp_len))
            for t in range(ramp_start, ramp_end):
                if gripper_closed[t]:
                    progress = (t - ramp_start) / max(1, ramp_end - 1 - ramp_start)
                    if t >= final_start:
                        # Linearly ramp from holding_blend_value to 1.0
                        final_progress = (t - final_start) / max(1, ramp_end - 1 - final_start)
                        val = holding_blend_value + (1.0 - holding_blend_value) * final_progress
                    else:
                        val = holding_blend_value * progress
                    holding_blend[t] = max(holding_blend[t], val)

    # ── Level 1: Terminal blend ramp (last N frames) ──
    # Fix C: always ramp blend during last terminal_ramp_frames regardless
    # of gripper state, to catch push/slide actions at trajectory end.
    terminal_blend = np.zeros(T)
    if terminal_ramp_frames > 0 and terminal_blend_value > 0:
        ramp_start_t = max(0, T - terminal_ramp_frames)
        for t in range(ramp_start_t, T):
            progress = (t - ramp_start_t) / max(1, T - 1 - ramp_start_t)
            terminal_blend[t] = terminal_blend_value * progress

    # ── Combine (max of tiers) + Gaussian smooth ──
    # Priority: gripper > holding > terminal (all via element-wise max)
    raw = np.maximum(np.maximum(np.maximum(holding_blend, terminal_blend),
                                pause_blend), gripper_blend)
    blend = _gaussian_smooth(raw, blend_sigma)
    blend = np.clip(blend, 0.0, 1.0)

    n_pause_frames    = int(np.sum(pause_blend > 0))
    n_gripper_frames  = int(np.sum(gripper_blend > 0.5))
    n_holding_frames  = int(np.sum(holding_blend > 0))
    n_terminal_frames = int(np.sum(terminal_blend > 0))

    debug = {
        "speed_thresh":      thresh,
        "pause_thresh":      pause_thresh,
        "first_active":      first_active,
        "speed_blend":       speed_blend,
        "holding_blend":     holding_blend,
        "terminal_blend":    terminal_blend,
        "pause_blend":       pause_blend,
        "gripper_blend":     gripper_blend,
        "smoothed_speed":    speed,
        "n_pause_frames":    n_pause_frames,
        "n_gripper_frames":  n_gripper_frames,
        "n_holding_frames":  n_holding_frames,
        "n_terminal_frames": n_terminal_frames,
    }
    return blend, debug


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Tiered approach-aware humanization preprocessor v14")

    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", default="humanized_demos")
    ap.add_argument("--out_name", default=None)
    ap.add_argument("--projector", type=int, default=20,
                    choices=sorted(PROJECTOR_MODULES.keys()))

    # Projector weights (forwarded)
    ap.add_argument("--w_temporal", type=float, default=30.0)
    ap.add_argument("--w_ori", type=float, default=0.0)
    ap.add_argument("--approach_ori_boost", type=float, default=14.0)
    ap.add_argument("--approach_elbow_damp", type=float, default=0.95)
    ap.add_argument("--w_elbow", type=float, default=36.0)
    ap.add_argument("--w_link7", type=float, default=6.0)
    ap.add_argument("--w_posture", type=float, default=0.05,
                    help="Stay-near-demo posture prior weight")

    # Phase 1a — 3-tier deviation clamp
    ap.add_argument("--max_dev_deg", type=float, default=25.0,
                    help="(Legacy) Max per-joint deviation from demo (degrees). "
                         "Overridden by dev_free/partial/critical if set.")
    ap.add_argument("--approach_dev_reduce", type=float, default=0.6,
                    help="(Legacy) Reduce max_dev by this fraction at blend=1.0.")
    ap.add_argument("--dev_free_deg", type=float, default=60.0,
                    help="Max deviation in free phase (blend<0.05). "
                         "0 = unlimited. Default: 60.0 (Fix D cap).")
    ap.add_argument("--dev_partial_deg", type=float, default=20.0,
                    help="Max deviation at blend=0.5 (partial phase). "
                         "Default: 20.0.")
    ap.add_argument("--dev_critical_deg", type=float, default=8.0,
                    help="Max deviation at blend=1.0 (critical phase). "
                         "Default: 8.0.")

    # Approach detection
    ap.add_argument("--speed_thresh_frac", type=float,
                    default=SPEED_THRESH_FRACTION)
    ap.add_argument("--gripper_lead", type=int, default=GRIPPER_LEAD_FRAMES)
    ap.add_argument("--gripper_lag", type=int, default=GRIPPER_LAG_FRAMES)
    ap.add_argument("--blend_sigma", type=float, default=BLEND_SMOOTH_SIGMA)

    # Tiered importance (no speed_blend_max in v8)
    ap.add_argument("--pause_blend_value", type=float, default=PAUSE_BLEND_VALUE,
                    help="Blend value for TCP pause tier (Level 2)")
    ap.add_argument("--pause_speed_frac", type=float,
                    default=PAUSE_SPEED_FRACTION,
                    help="Fraction of speed_thresh for pause detection")
    ap.add_argument("--min_pause_frames", type=int, default=MIN_PAUSE_FRAMES,
                    help="Min consecutive near-zero-speed frames for pause")
    ap.add_argument("--holding_ramp_fraction", type=float,
                    default=HOLDING_RAMP_FRACTION,
                    help="Fraction of holding phase where ramp is active (last N%%)")
    ap.add_argument("--holding_blend_value", type=float,
                    default=HOLDING_BLEND_VALUE,
                    help="Peak blend value during holding ramp")
    ap.add_argument("--holding_final_fraction", type=float,
                    default=HOLDING_FINAL_FRACTION,
                    help="Last N%% of holding ramp ramps blend to 1.0")
    ap.add_argument("--terminal_ramp_frames", type=int,
                    default=TERMINAL_RAMP_FRAMES,
                    help="Last N frames always ramp blend to terminal value")
    ap.add_argument("--terminal_blend_value", type=float,
                    default=TERMINAL_BLEND_VALUE,
                    help="Max blend at end of trajectory (terminal ramp)")

    # EMA smoothing (Phase 1.5)
    ap.add_argument("--smooth_alpha", type=float, default=SMOOTH_ALPHA)
    ap.add_argument("--skip_ema", action="store_true", default=True,
                    help="Skip EMA smoothing (default: True)")
    ap.add_argument("--no_skip_ema", dest="skip_ema", action="store_false",
                    help="Enable EMA smoothing")
    ap.add_argument("--ori_weight", type=float, default=1.0,
                    help="Orientation correction weight in EMA TCP fix")

    # Delta capping (Phase 2)
    ap.add_argument("--max_delta_deg", type=float, default=MAX_DELTA_DEG,
                    help="Base max joint change per frame (degrees). "
                         "v6 default: 4.0 (up from 3.5 in v5).")
    ap.add_argument("--max_delta_expand", type=float, default=MAX_DELTA_DEG_EXPAND)
    ap.add_argument("--tcp_err_expand", type=float,
                    default=TCP_ERR_EXPAND_THRESH)

    # Jerk smoothing (Phase 3)
    ap.add_argument("--smooth_jerk", action="store_true", default=True)
    ap.add_argument("--no_smooth_jerk", dest="smooth_jerk",
                    action="store_false")
    ap.add_argument("--jerk_sigma", type=float, default=JERK_SMOOTH_SIGMA)
    ap.add_argument("--jerk_passes", type=int, default=JERK_SMOOTH_PASSES)

    args = ap.parse_args()

    # ─── Setup ───
    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Preprocessor v14 + Projector v{args.projector}")
    print(f"[Info] w_temporal={args.w_temporal}, w_posture={args.w_posture}, "
          f"approach_ori_boost={args.approach_ori_boost}, "
          f"approach_elbow_damp={args.approach_elbow_damp}")
    print(f"[Info] Tiered importance: pause={args.pause_blend_value}, "
          f"gripper=1.0 (speed tier REMOVED)")
    if args.dev_free_deg >= 0 or args.dev_partial_deg >= 0 or args.dev_critical_deg >= 0:
        _f = 'unlimited' if args.dev_free_deg == 0 else (str(args.dev_free_deg)+'°' if args.dev_free_deg > 0 else 'legacy')
        _p = str(args.dev_partial_deg)+'°' if args.dev_partial_deg >= 0 else 'legacy'
        _c = str(args.dev_critical_deg)+'°' if args.dev_critical_deg >= 0 else 'legacy'
        print(f"[Info] 3-tier deviation: free={_f}, partial={_p}, critical={_c}")
    else:
        print(f"[Info] Free-phase: max_dev={args.max_dev_deg}°, "
              f"reduce={args.approach_dev_reduce}")
    print(f"[Info] max_delta={args.max_delta_deg}°/frame")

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
        use_camera_obs=False, horizon=1000, ignore_done=True,
        hard_reset=True,
    )
    sim = env.sim
    model, data = unwrap_mujoco(sim)

    projector = HumanElbowProjector(
        arm_joint_names=[f"robot0_joint{i}" for i in range(1, 8)],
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
        actions = np.array(f["data"][f"demo_{args.demo_idx}"]["actions"],
                           dtype=np.float32)
        gripper_cmds = actions[:, 6]

    # ─── Body IDs ───
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                "gripper0_eef")

    # ══════════════════════════════════════════════════════════
    #  Phase 0 — Detect critical phases (tiered)
    # ══════════════════════════════════════════════════════════
    print("[Phase 0] Detecting critical phases (tiered) ...")
    tcp_positions = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()

    approach_blend, blend_debug = compute_approach_blend(
        tcp_positions, gripper_cmds,
        speed_thresh_frac=args.speed_thresh_frac,
        gripper_lead=args.gripper_lead, gripper_lag=args.gripper_lag,
        blend_sigma=args.blend_sigma,
        holding_blend_value=args.holding_blend_value,
        holding_ramp_fraction=args.holding_ramp_fraction,
        holding_final_fraction=args.holding_final_fraction,
        terminal_ramp_frames=args.terminal_ramp_frames,
        terminal_blend_value=args.terminal_blend_value,
        pause_blend_value=args.pause_blend_value,
        pause_speed_frac=args.pause_speed_frac,
        min_pause_frames=args.min_pause_frames,
    )

    n_crit  = int(np.sum(approach_blend > 0.5))
    n_free  = int(np.sum(approach_blend < 0.05))
    n_pause = blend_debug["n_pause_frames"]
    n_grip  = blend_debug["n_gripper_frames"]
    print(f"[Phase 0] Speed thresh: {blend_debug['speed_thresh']*1000:.2f} mm/frame, "
          f"pause thresh: {blend_debug['pause_thresh']*1000:.3f} mm/frame")
    n_hold = blend_debug["n_holding_frames"]
    n_term = blend_debug["n_terminal_frames"]
    print(f"[Phase 0] Critical (blend>0.5): {n_crit}/{T} ({100*n_crit/T:.1f}%)")
    print(f"[Phase 0] Free (blend<0.05): {n_free}/{T} ({100*n_free/T:.1f}%)")
    print(f"[Phase 0] Pause: {n_pause}, Gripper: {n_grip}, Holding: {n_hold}, Terminal: {n_term}")

    # ══════════════════════════════════════════════════════════
    #  Phase 1 — Per-frame null-space projection
    # ══════════════════════════════════════════════════════════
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
                  f"blend={approach_blend[t]:.3f}  "
                  f"ori_err={dbg['ori_err_deg']:.2f}°"
                  f"  frame_time={_dt_frame*1000:.1f}ms",
                  flush=True)

    print(f"[Phase 1] Done ({time.time()-t0:.1f}s)")

    # ══════════════════════════════════════════════════════════
    #  Phase 1a — 3-tier deviation clamp from demo joints
    # ══════════════════════════════════════════════════════════
    # Free (blend<0.05):  unlimited or dev_free_deg
    # Partial (0.05≤blend≤0.5): dev_partial_deg (flat)
    # Critical (blend>0.5): dev_critical_deg (flat)
    # Smooth transition at boundaries using cosine blend (5 frames)
    use_3tier = (args.dev_free_deg >= 0 or args.dev_partial_deg >= 0
                 or args.dev_critical_deg >= 0)

    if use_3tier:
        # 3-tier deviation clamp with flat zones
        free_rad = np.deg2rad(args.dev_free_deg) if args.dev_free_deg > 0 else 1e6
        partial_rad = np.deg2rad(args.dev_partial_deg) if args.dev_partial_deg >= 0 else np.deg2rad(30)
        critical_rad = np.deg2rad(args.dev_critical_deg) if args.dev_critical_deg >= 0 else np.deg2rad(5)

        per_frame_max = np.zeros((T, 7))
        for t in range(T):
            b = approach_blend[t]
            if b < 0.02:
                allowed = free_rad           # fully free
            elif b < 0.10:
                # Smooth transition free → partial
                frac = (b - 0.02) / 0.08
                frac = 0.5 * (1 - np.cos(np.pi * frac))  # cosine ease
                allowed = free_rad * (1 - frac) + partial_rad * frac
            elif b <= 0.45:
                allowed = partial_rad        # flat partial zone
            elif b < 0.55:
                # Smooth transition partial → critical
                frac = (b - 0.45) / 0.10
                frac = 0.5 * (1 - np.cos(np.pi * frac))
                allowed = partial_rad * (1 - frac) + critical_rad * frac
            else:
                allowed = critical_rad       # flat critical zone
            per_frame_max[t, :] = allowed

        dev_before = np.abs(q_human - q_demo)
        n_clamped = int(np.sum(dev_before > per_frame_max))
        max_dev_before = np.degrees(dev_before.max())

        q_human = np.clip(q_human, q_demo - per_frame_max,
                          q_demo + per_frame_max)

        dev_after = np.abs(q_human - q_demo)
        max_dev_after = np.degrees(dev_after.max())
        min_allowed = np.degrees(per_frame_max.min())
        print(f"[Phase 1a] 3-tier dev clamp: "
              f"free={'unlimited' if args.dev_free_deg == 0 else str(args.dev_free_deg)+'°'}, "
              f"partial={args.dev_partial_deg}°, critical={args.dev_critical_deg}°")
        print(f"[Phase 1a] max dev {max_dev_before:.1f}° → {max_dev_after:.1f}° "
              f"({n_clamped} values clamped, min_allowed={min_allowed:.1f}°)")

    elif args.max_dev_deg > 0:
        # Legacy 2-parameter clamp
        MAX_DEV_RAD = np.deg2rad(args.max_dev_deg)
        adapt_factor = 1.0 - args.approach_dev_reduce * approach_blend  # (T,)
        per_frame_max = MAX_DEV_RAD * adapt_factor[:, None]             # (T, 7)

        dev_before = np.abs(q_human - q_demo)
        n_clamped = int(np.sum(dev_before > per_frame_max))
        max_dev_before = np.degrees(dev_before.max())

        q_human = np.clip(q_human, q_demo - per_frame_max,
                          q_demo + per_frame_max)

        dev_after = np.abs(q_human - q_demo)
        max_dev_after = np.degrees(dev_after.max())
        min_allowed = np.degrees(per_frame_max.min())
        print(f"[Phase 1a] Legacy dev clamp: base ±{args.max_dev_deg}°, "
              f"reduce={args.approach_dev_reduce}, min_allowed={min_allowed:.1f}°")
        print(f"[Phase 1a] max dev {max_dev_before:.1f}° → {max_dev_after:.1f}° "
              f"({n_clamped} values clamped)")

    # ─── Helper functions (shared by Phase 1.5 and Phase 2) ───
    SETTLE = 0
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
        Only used by Phase 1.5 (EMA), which is SKIPPED by default.
        """
        qa = q_arm.copy()
        I6 = np.eye(6)
        damp = 1e-5
        for _ in range(TCP_FIX_ITERS):
            data.qpos[:] = 0.0
            data.qpos[:7] = qa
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
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_targets[t] = data.xpos[tcp_id].copy()
        tcp_ori_targets[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    # ══════════════════════════════════════════════════════════
    #  Phase 1b — TCP correction for initial frames (null-space)
    #  Fixes TCP displacement while preserving humanized posture
    # ══════════════════════════════════════════════════════════
    TCP_INIT_FIX_FRAMES = 6   # fix frames 0..5
    I3_init = np.eye(3)
    I7_init = np.eye(7)
    print(f"[Phase 1b] Fixing TCP for frames 0-{TCP_INIT_FIX_FRAMES-1} ...")
    for t in range(min(TCP_INIT_FIX_FRAMES, T)):
        qa = q_human[t].copy()
        q_humanized_target = q_human[t].copy()  # preserve humanized posture
        data.qpos[:] = 0.0
        data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_err_before = np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])
        for _ in range(100):
            data.qpos[:] = 0.0
            data.qpos[:7] = qa
            mujoco.mj_fwdPosition(model, data)
            e_pos = tcp_targets[t] - data.xpos[tcp_id]
            if np.linalg.norm(e_pos) < 1e-5:
                break
            Jp = _jac_pos(tcp_id)
            JJT = Jp @ Jp.T + 1e-5 * I3_init
            J_pinv = Jp.T @ np.linalg.solve(JJT, I3_init)
            dq_tcp = J_pinv @ e_pos
            N = I7_init - J_pinv @ Jp
            dq_null = N @ (q_humanized_target - qa)
            dq = dq_tcp + 0.5 * dq_null
            dq = np.clip(dq, -0.01, 0.01)
            qa = np.clip(qa + dq, robot_lo, robot_hi)
        q_human[t] = qa
        data.qpos[:] = 0.0
        data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_err_after = np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])
        print(f"  frame {t}: TCP err {tcp_err_before*1000:.1f}mm → {tcp_err_after*1000:.3f}mm")

    # ══════════════════════════════════════════════════════════
    #  Phase 1.5 — Bidirectional EMA smoothing + TCP IK
    # ══════════════════════════════════════════════════════════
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
            print(f"  [EMA] Pass {pass_i}: max_delta={max_delta_deg:.2f}° → "
                  f"smoothing", flush=True)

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
            q_new[:SETTLE + 1] = q_ema[:SETTLE + 1]
            q_new = np.clip(q_new, robot_lo, robot_hi)

            # TCP IK correction
            t0_ik = time.time()
            for t in range(SETTLE + 1, T):
                ow_t = args.ori_weight * approach_blend[t]
                q_new[t] = fix_tcp_with_ori(
                    q_new[t], tcp_targets[t], tcp_ori_targets[t],
                    ori_weight=ow_t)

            print(f"  [EMA] Pass {pass_i}: TCP IK fix took "
                  f"{time.time()-t0_ik:.1f}s")
            q_ema = q_new

        q_human = q_ema

    # ══════════════════════════════════════════════════════════
    #  Phase 2 — Sequential delta capping + TCP IK
    # ══════════════════════════════════════════════════════════
    MAX_DELTA_RAD = np.deg2rad(args.max_delta_deg)
    MAX_DELTA_EXP = np.deg2rad(args.max_delta_expand)
    TCP_EXPAND    = args.tcp_err_expand
    IK_ITERS      = 50

    print(f"[Phase 2] Delta capping: {args.max_delta_deg}°/frame "
          f"(expand to {args.max_delta_expand}° if TCP err > "
          f"{args.tcp_err_expand*1000:.1f}mm) ...")

    q_capped = q_human.copy()
    n_expanded = 0
    tcp_errs = []
    t0 = time.time()

    I3 = np.eye(3)
    I6 = np.eye(6)
    I7 = np.eye(7)
    for t in range(SETTLE + 1, T):
        q_prev = q_capped[t - 1]

        # Adaptive delta cap: larger during approach for IK correction room
        blend_t = approach_blend[t]
        adapt_cap = MAX_DELTA_RAD + (MAX_DELTA_EXP - MAX_DELTA_RAD) * blend_t * 0.5

        # Proportional scaling (preserves null-space structure)
        delta = q_human[t] - q_prev
        max_ratio = np.max(np.abs(delta) / adapt_cap)
        if max_ratio > 1.0:
            delta = delta / max_ratio
        qa = np.clip(q_prev + delta, robot_lo, robot_hi)

        # Save projector's intended config (before IK distortion)
        q_target = qa.copy()

        # Box constraints for IK
        box_lo = np.maximum(q_prev - adapt_cap, robot_lo)
        box_hi = np.minimum(q_prev + adapt_cap, robot_hi)

        # Fix E: intersect with demo-relative deviation cap
        if use_3tier:
            box_lo = np.maximum(box_lo, q_demo[t] - per_frame_max[t])
            box_hi = np.minimum(box_hi, q_demo[t] + per_frame_max[t])

        # Approach-scaled orientation weight
        ow_t = args.ori_weight * approach_blend[t]

        # IK: fix TCP + null-space push toward projector's intent
        if ow_t > 0.01:
            for _ in range(IK_ITERS):
                data.qpos[:] = 0.0
                data.qpos[:7] = qa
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
                N = I7 - J_pinv @ J6
                dq_null = N @ (q_target - qa)
                dq = dq_tcp + 0.5 * dq_null
                dq = np.clip(dq, -0.003, 0.003)
                qa = np.clip(qa + dq, box_lo, box_hi)
        else:
            for _ in range(IK_ITERS):
                data.qpos[:] = 0.0
                data.qpos[:7] = qa
                mujoco.mj_fwdPosition(model, data)
                e_pos = tcp_targets[t] - data.xpos[tcp_id]
                if np.linalg.norm(e_pos) < 1e-5:
                    break
                Jp = _jac_pos(tcp_id)
                JJT = Jp @ Jp.T + 1e-5 * I3
                J_pinv = Jp.T @ np.linalg.solve(JJT, I3)
                dq_tcp = J_pinv @ e_pos
                N = I7 - J_pinv @ Jp
                dq_null = N @ (q_target - qa)
                dq = dq_tcp + 0.5 * dq_null
                dq = np.clip(dq, -0.003, 0.003)
                qa = np.clip(qa + dq, box_lo, box_hi)

        # Check TCP error — expand box if needed
        data.qpos[:] = 0.0
        data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_err = float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))

        if tcp_err > TCP_EXPAND:
            n_expanded += 1
            adapt_cap_exp = np.full(7, MAX_DELTA_EXP)
            delta_exp = q_human[t] - q_prev
            max_ratio_exp = np.max(np.abs(delta_exp) / adapt_cap_exp)
            if max_ratio_exp > 1.0:
                delta_exp = delta_exp / max_ratio_exp
            qa = np.clip(q_prev + delta_exp, robot_lo, robot_hi)
            q_target_exp = qa.copy()
            box_lo_exp = np.maximum(q_prev - MAX_DELTA_EXP, robot_lo)
            box_hi_exp = np.minimum(q_prev + MAX_DELTA_EXP, robot_hi)

            # Fix E: intersect expanded box with demo-relative deviation cap
            if use_3tier:
                box_lo_exp = np.maximum(box_lo_exp, q_demo[t] - per_frame_max[t])
                box_hi_exp = np.minimum(box_hi_exp, q_demo[t] + per_frame_max[t])

            for _ in range(IK_ITERS * 2):
                data.qpos[:] = 0.0
                data.qpos[:7] = qa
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

        data.qpos[:] = 0.0
        data.qpos[:7] = qa
        mujoco.mj_fwdPosition(model, data)
        tcp_errs.append(
            float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])))
        q_capped[t] = qa

    q_human = q_capped
    tcp_errs = np.array(tcp_errs)
    dq_final = np.abs(np.diff(q_human[SETTLE:], axis=0))
    print(f"[Phase 2] Done ({time.time()-t0:.1f}s)")
    print(f"[Phase 2] Expanded frames: {n_expanded}/{T}")
    print(f"[Phase 2] Max delta: {np.degrees(dq_final.max()):.2f}°")
    print(f"[Phase 2] TCP err: max={tcp_errs.max()*1000:.3f}mm "
          f"mean={tcp_errs.mean()*1000:.3f}mm")

    # ══════════════════════════════════════════════════════════
    #  Phase 3 — Jerk-minimizing smoothing
    # ══════════════════════════════════════════════════════════
    if args.smooth_jerk:
        JERK_SIGMA  = args.jerk_sigma
        JERK_PASSES = args.jerk_passes
        print(f"[Phase 3] Jerk-minimizing smoothing "
              f"(sigma={JERK_SIGMA}, passes={JERK_PASSES}) ...")
        t0_jerk = time.time()

        d3_before = np.diff(q_human[SETTLE:], n=3, axis=0)
        raw_jerk_before = np.mean(d3_before**2)

        q_smooth = q_human.copy()
        JERK_DELTA_CAP = MAX_DELTA_EXP

        for pass_i in range(JERK_PASSES):
            # Step 1: Gaussian smooth each joint
            q_gauss = q_smooth.copy()
            for j in range(7):
                seg = q_smooth[SETTLE:, j].copy()
                seg_smooth = _gaussian_smooth(seg, JERK_SIGMA)
                q_gauss[SETTLE:, j] = seg_smooth
            q_gauss[:SETTLE + 1] = q_smooth[:SETTLE + 1]
            q_gauss = np.clip(q_gauss, robot_lo, robot_hi)

            # Step 2: Sequential re-cap + box-constrained TCP IK
            t0_ik = time.time()
            for t in range(SETTLE + 1, T):
                delta = q_gauss[t] - q_smooth[t - 1]
                max_ratio = np.max(np.abs(delta) / JERK_DELTA_CAP)
                if max_ratio > 1.0:
                    delta = delta / max_ratio
                qa = np.clip(q_smooth[t - 1] + delta, robot_lo, robot_hi)

                box_lo_t = np.maximum(q_smooth[t - 1] - JERK_DELTA_CAP,
                                      robot_lo)
                box_hi_t = np.minimum(q_smooth[t - 1] + JERK_DELTA_CAP,
                                      robot_hi)

                # Fix E: intersect with demo-relative deviation cap
                if use_3tier:
                    box_lo_t = np.maximum(box_lo_t, q_demo[t] - per_frame_max[t])
                    box_hi_t = np.minimum(box_hi_t, q_demo[t] + per_frame_max[t])

                q_target_t = qa.copy()

                # Position-only IK within box (fast, 30 iters)
                for _ in range(30):
                    data.qpos[:] = 0.0
                    data.qpos[:7] = qa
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

            d3_pass = np.diff(q_smooth[SETTLE:], n=3, axis=0)
            jerk_pass = np.mean(d3_pass**2)
            dq_pass = np.abs(np.diff(q_smooth[SETTLE:], axis=0))
            print(f"  [Phase 3] Pass {pass_i}: "
                  f"jerk {raw_jerk_before:.6f} → {jerk_pass:.6f} "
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
            data.qpos[:] = 0.0
            data.qpos[:7] = q_human[t]
            mujoco.mj_fwdPosition(model, data)
            tcp_errs_j.append(
                float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])))
        tcp_errs_j = np.array(tcp_errs_j)
        print(f"[Phase 3] Done ({time.time()-t0_jerk:.1f}s)")
        print(f"[Phase 3] Raw jerk: {raw_jerk_before:.6f} → "
              f"{raw_jerk_after:.6f} "
              f"({100*(raw_jerk_after - raw_jerk_before)/max(raw_jerk_before, 1e-12):+.1f}%)")
        print(f"[Phase 3] Max delta: {np.degrees(dq_final_j.max()):.2f}°")
        print(f"[Phase 3] TCP err: max={tcp_errs_j.max()*1000:.3f}mm "
              f"mean={tcp_errs_j.mean()*1000:.3f}mm")
        tcp_errs = tcp_errs_j
    else:
        print("[Phase 3] SKIPPED (no --smooth_jerk)")

    # ══════════════════════════════════════════════════════════
    #  Save
    # ══════════════════════════════════════════════════════════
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
        pause_blend=blend_debug.get("pause_blend", np.zeros(T)),
    )

    # ─── Debug file ───
    with open(out_dbg, "w") as f:
        f.write(f"# Preprocessor v14 + Projector v{args.projector}\n")
        f.write(f"# TIERED: (no speed) "
                f"pause={args.pause_blend_value} gripper=1.0\n")
        f.write(f"# w_temporal={args.w_temporal} "
                f"approach_ori_boost={args.approach_ori_boost} "
                f"approach_elbow_damp={args.approach_elbow_damp}\n")
        f.write(f"# max_dev={args.max_dev_deg}° "
                f"max_delta={args.max_delta_deg}° "
                f"expand={args.max_delta_expand}°\n")
        f.write(f"# T={T} critical(>0.5)={n_crit} "
                f"free(<0.05)={n_free} "
                f"pause_frames={n_pause} gripper_frames={n_grip}\n")
        f.write(f"# TCP_err: max={tcp_errs.max()*1000:.3f}mm "
                f"mean={tcp_errs.mean()*1000:.3f}mm\n")
        f.write(f"# Max_delta_final: {np.degrees(dq_final.max()):.2f}°\n\n")
        for t in range(T):
            f.write(f"t={t:04d} blend={approach_blend[t]:.3f} "
                    + " ".join(f"j{j+1}={np.degrees(q_human[t,j]):+.4f}"
                               for j in range(7))
                    + "\n")

    print(f"\n[OK] Saved to {out_npz}")
    print(f"     Debug: {out_dbg}")

    try:
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
