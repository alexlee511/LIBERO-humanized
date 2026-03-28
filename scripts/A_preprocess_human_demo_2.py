# A_preprocess_human_demo_2.py
# ──────────────────────────────────────────────────────────────
# Approach-aware humanisation preprocessor (v2)
#
# Extension of A_preprocess_human_demo.py with:
#   1. Pre-pass: compute TCP positions & velocities from demo FK
#   2. Approach detection using TCP speed + gripper transitions
#   3. Per-frame approach_blend passed to projector v17
#   4. Same post-processing (EMA + TCP fix + anti-jerk)
#
# The approach_blend schedule is saved in the NPZ for debugging.
# ──────────────────────────────────────────────────────────────

import argparse
import importlib
import os
import time
import numpy as np
import h5py
import mujoco

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ───────────────────────────────────────────────────────────────
#  Approach detection parameters (tunable)
# ───────────────────────────────────────────────────────────────

# TCP speed analysis
SPEED_SMOOTH_WINDOW   = 11     # moving-average window (frames) for speed
SPEED_THRESH_FRACTION = 0.25   # fraction of max speed → "slow"
SPEED_THRESH_ABS      = 0.0015 # absolute floor (m/frame) ≈ 30 mm/s at 20 Hz

# Gripper transition lead/lag (frames)
GRIPPER_LEAD_FRAMES = 10       # 0.5 s before gripper transition
GRIPPER_LAG_FRAMES  = 5        # 0.25 s after gripper transition

# Final blend smoothing (Gaussian)
BLEND_SMOOTH_SIGMA = 5.0       # frames

# Blend deadzone: values below this snap to 0.0
BLEND_DEADZONE = 0.3

# End-of-trajectory tail boost
TAIL_BLEND_FRACTION = 0.05     # last 5% of trajectory counts as approach
TAIL_BLEND_MAX      = 0.7      # max tail blend value (ramps from 0)

# ───────────────────────────────────────────────────────────────
#  Dynamic projector import (same mapping as original)
# ───────────────────────────────────────────────────────────────

PROJECTOR_MODULES = {
    8:  "A_elbow_projector_8",
    9:  "A_elbow_projector_9",
    10: "A_elbow_projector_10",
    11: "A_elbow_projector_11",
    12: "A_elbow_projector_12",
    13: "A_elbow_projector_13",
    14: "A_elbow_projector_14",
    15: "A_elbow_projector_15",
    16: "A_elbow_projector_16",
    17: "A_elbow_projector_17",
    18: "A_elbow_projector_18",
}


def load_projector_class(version: int):
    if version not in PROJECTOR_MODULES:
        raise ValueError(f"Unknown projector version {version}. "
                         f"Available: {sorted(PROJECTOR_MODULES.keys())}")
    mod = importlib.import_module(PROJECTOR_MODULES[version])
    return mod.HumanElbowProjector


# ───────────────────────────────────────────────────────────────
#  Utilities
# ───────────────────────────────────────────────────────────────

def infer_task_name_from_filename(hdf5_path: str):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        base = base[:-len("_demo.hdf5")]
    return base


def load_demo_joint_states(hdf5_path: str, demo_idx: int):
    with h5py.File(hdf5_path, "r") as f:
        demo = f["data"][f"demo_{demo_idx}"]
        q = np.array(demo["obs"]["joint_states"], dtype=np.float32)
    return q[:, :7]


def unwrap_mujoco(sim):
    model = sim.model
    data  = sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data
    return model, data


def _rad2deg(rad):
    return float(rad) * 180.0 / np.pi


# ═══════════════════════════════════════════════════════════════
#  Approach detection
# ═══════════════════════════════════════════════════════════════

def compute_tcp_positions(q_demo, model, data, tcp_id):
    """Forward kinematics for all frames → TCP positions (T, 3)."""
    T = q_demo.shape[0]
    tcp_pos = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_forward(model, data)
        tcp_pos[t] = data.xpos[tcp_id].copy()
    return tcp_pos


def compute_tcp_speed(tcp_pos):
    """Per-frame TCP speed (T,). speed[0] = 0."""
    T = tcp_pos.shape[0]
    speed = np.zeros(T)
    speed[1:] = np.linalg.norm(np.diff(tcp_pos, axis=0), axis=1)
    return speed


def smooth_1d(signal, window):
    """Centered moving-average smoothing (handles edges)."""
    if window <= 1:
        return signal.copy()
    kernel = np.ones(window) / window
    # Pad to handle edges
    pad = window // 2
    padded = np.pad(signal, pad, mode='edge')
    smoothed = np.convolve(padded, kernel, mode='valid')
    return smoothed[:len(signal)]


def gaussian_smooth_1d(signal, sigma):
    """1D Gaussian smoothing."""
    if sigma <= 0:
        return signal.copy()
    radius = int(3 * sigma)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    pad = radius
    padded = np.pad(signal, pad, mode='edge')
    smoothed = np.convolve(padded, kernel, mode='valid')
    return smoothed[:len(signal)]


def detect_gripper_transitions(gripper_commands):
    """Find frames where gripper state changes (open↔close).

    Returns list of (frame_idx, direction) where direction is
    'close' (open→close, pick-up) or 'open' (close→open, release).
    """
    transitions = []
    T = len(gripper_commands)
    # Gripper convention: -1 = open, +1 = close (or vice versa)
    # Detect sign changes
    for t in range(1, T):
        prev_sign = np.sign(gripper_commands[t - 1])
        curr_sign = np.sign(gripper_commands[t])
        if prev_sign != curr_sign and prev_sign != 0 and curr_sign != 0:
            direction = "close" if curr_sign > 0 else "open"
            transitions.append((t, direction))
    return transitions


def compute_approach_blend(tcp_pos, gripper_commands, dt=0.05,
                           speed_smooth_window=None,
                           speed_thresh_fraction=None,
                           speed_thresh_abs=None,
                           gripper_lead_frames=None,
                           gripper_lag_frames=None,
                           blend_smooth_sigma=None,
                           tail_blend_fraction=None,
                           tail_blend_max=None,
                           blend_deadzone=None):
    """Compute per-frame approach_blend ∈ [0, 1].

    Combines two signals:
      1. TCP speed (low speed → near manipulation point)
      2. Gripper transitions (frames near open↔close → manipulation)

    Returns:
        approach_blend: (T,) array of floats in [0, 1]
        debug_info: dict with intermediate signals for debugging
    """
    # Use module defaults when not overridden
    _ssw  = speed_smooth_window  if speed_smooth_window  is not None else SPEED_SMOOTH_WINDOW
    _stf  = speed_thresh_fraction if speed_thresh_fraction is not None else SPEED_THRESH_FRACTION
    _sta  = speed_thresh_abs     if speed_thresh_abs     is not None else SPEED_THRESH_ABS
    _glf  = gripper_lead_frames  if gripper_lead_frames  is not None else GRIPPER_LEAD_FRAMES
    _glag = gripper_lag_frames   if gripper_lag_frames   is not None else GRIPPER_LAG_FRAMES
    _bss  = blend_smooth_sigma   if blend_smooth_sigma   is not None else BLEND_SMOOTH_SIGMA
    _tbf  = tail_blend_fraction  if tail_blend_fraction  is not None else TAIL_BLEND_FRACTION
    _tbm  = tail_blend_max       if tail_blend_max       is not None else TAIL_BLEND_MAX
    _bdz  = blend_deadzone       if blend_deadzone       is not None else BLEND_DEADZONE

    T = tcp_pos.shape[0]

    # ── Signal 1: TCP speed ──
    raw_speed = compute_tcp_speed(tcp_pos)
    smoothed_speed = smooth_1d(raw_speed, _ssw)

    # Adaptive threshold: fraction of max speed, with absolute floor
    max_speed = np.max(smoothed_speed[5:])  # skip first few frames
    speed_thresh = max(max_speed * _stf, _sta)

    # Speed-based blend: 1.0 when speed=0, 0.0 when speed≥threshold
    speed_blend = np.clip(1.0 - smoothed_speed / speed_thresh, 0.0, 1.0)

    # Gate: suppress speed-based approach at trajectory start/end where
    # the robot is simply stationary (not approaching a target).
    # Only activate speed_blend AFTER the first time speed exceeds threshold
    # (i.e. the robot has started moving at least once).
    first_active = np.argmax(smoothed_speed > speed_thresh * 0.5)
    if first_active == 0 and smoothed_speed[0] <= speed_thresh * 0.5:
        # Never exceeded — suppress speed blend entirely
        speed_blend[:] = 0.0
    else:
        speed_blend[:first_active] = 0.0

    # ── Signal 2: Gripper transition proximity ──
    gripper_blend = np.zeros(T)
    transitions = detect_gripper_transitions(gripper_commands)

    for t_trans, direction in transitions:
        # Create a ramp around each transition
        for t in range(T):
            dist = t - t_trans
            if -_glf <= dist <= _glag:
                if dist < 0:
                    # Ramp up: approach
                    val = 1.0 - abs(dist) / _glf
                else:
                    # Ramp down: settling
                    val = 1.0 - dist / _glag
                gripper_blend[t] = max(gripper_blend[t], val)

    # ── Signal 3: End-of-trajectory tail boost ──
    tail_blend = np.zeros(T)
    if _tbf > 0 and _tbm > 0:
        tail_start = int(T * (1.0 - _tbf))
        for t in range(tail_start, T):
            progress = (t - tail_start) / max(1, T - 1 - tail_start)
            tail_blend[t] = _tbm * progress

    # ── Combine: take the max of all signals ──
    raw_blend = np.maximum(np.maximum(speed_blend, gripper_blend), tail_blend)

    # ── Smooth the final blend for gradual transitions ──
    approach_blend = gaussian_smooth_1d(raw_blend, _bss)
    approach_blend = np.clip(approach_blend, 0.0, 1.0)

    # ── Apply deadzone: small blend values snap to 0.0 ──
    if _bdz > 0:
        approach_blend[approach_blend < _bdz] = 0.0

    debug_info = {
        "raw_speed": raw_speed,
        "smoothed_speed": smoothed_speed,
        "speed_thresh": speed_thresh,
        "speed_blend": speed_blend,
        "gripper_transitions": transitions,
        "gripper_blend": gripper_blend,
        "tail_blend": tail_blend,
        "raw_blend": raw_blend,
        "approach_blend": approach_blend,
    }

    return approach_blend, debug_info


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Approach-aware humanisation preprocessor v2")
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="humanized_demos")
    ap.add_argument("--projector", type=int, default=17,
                    choices=sorted(PROJECTOR_MODULES.keys()),
                    help="Projector version (default: 17)")
    ap.add_argument("--out_name", type=str, default=None,
                    help="Override output base name (e.g., 'humanized').")
    # Approach detection overrides
    ap.add_argument("--speed_thresh_frac", type=float,
                    default=SPEED_THRESH_FRACTION,
                    help="Fraction of max TCP speed as 'slow' threshold")
    ap.add_argument("--gripper_lead", type=int,
                    default=GRIPPER_LEAD_FRAMES,
                    help="Frames before gripper transition to start approach")
    ap.add_argument("--gripper_lag", type=int,
                    default=GRIPPER_LAG_FRAMES,
                    help="Frames after gripper transition for settling")
    ap.add_argument("--blend_sigma", type=float,
                    default=BLEND_SMOOTH_SIGMA,
                    help="Gaussian sigma for approach_blend smoothing")
    ap.add_argument("--blend_deadzone", type=float,
                    default=BLEND_DEADZONE,
                    help="Blend values below this snap to 0.0 (default: 0.1)")
    ap.add_argument("--tail_fraction", type=float,
                    default=TAIL_BLEND_FRACTION,
                    help="Last fraction of trajectory to boost approach blend")
    ap.add_argument("--tail_blend_max", type=float,
                    default=TAIL_BLEND_MAX,
                    help="Max tail blend value (ramps 0→this)")
    # Projector overrides
    ap.add_argument("--w_ori", type=float, default=None,
                    help="Override projector w_ori (baseline orientation weight)")
    ap.add_argument("--approach_ori_boost", type=float, default=None,
                    help="Override projector approach_ori_boost")
    ap.add_argument("--approach_elbow_damp", type=float, default=None,
                    help="Override projector approach_elbow_damp")
    # Postprocess overrides
    ap.add_argument("--ori_weight", type=float, default=0.5,
                    help="Orientation weight in postprocess IK (default: 0.5)")
    ap.add_argument("--ori_weight_antijerk", type=float, default=0.3,
                    help="Orientation weight in anti-jerk IK (default: 0.3)")
    args = ap.parse_args()

    # Store resolved approach params (avoid global mutation)
    _speed_thresh_frac = args.speed_thresh_frac
    _gripper_lead      = args.gripper_lead
    _gripper_lag       = args.gripper_lag
    _blend_sigma       = args.blend_sigma
    _blend_deadzone    = args.blend_deadzone
    _tail_fraction     = args.tail_fraction
    _tail_blend_max    = args.tail_blend_max

    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Using projector v{args.projector} ({PROJECTOR_MODULES[args.projector]})")
    HAS_SMOOTH = hasattr(HumanElbowProjector, 'smooth_trajectory')
    # Check if projector supports approach_blend
    import inspect
    _project_sig = inspect.signature(HumanElbowProjector.project)
    HAS_APPROACH = 'approach_blend' in _project_sig.parameters
    if HAS_APPROACH:
        print("[Info] Projector supports approach_blend — will use speed-adaptive weighting")
    else:
        print("[Info] Projector does NOT support approach_blend — using constant weights (v16 compat)")

    task_name = infer_task_name_from_filename(args.hdf5)

    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.out_name:
        out_base = args.out_name
    else:
        out_base = f"{task_name}_demo_{args.demo_idx}_humanized"
    out_path       = os.path.join(args.out_dir, f"{out_base}.npz")
    debug_txt_path = os.path.join(args.out_dir, f"{out_base}_debug.txt")
    joint_txt_path = os.path.join(args.out_dir, f"{out_base}_joint_angle.txt")

    debug_f = open(debug_txt_path, "w")
    joint_f = open(joint_txt_path, "w")
    joint_f.write("# t  joint1  joint2  joint3  joint4  joint5  joint6  joint7  approach_blend\n")

    def fmt(v):
        return f"[{v[0]:+.5f} {v[1]:+.5f} {v[2]:+.5f}]"

    # ───────────────────────────────────────────────────────
    #  Build env
    # ───────────────────────────────────────────────────────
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
    model, data = unwrap_mujoco(sim)

    # ───────────────────────────────────────────────────────
    #  Setup projector
    # ───────────────────────────────────────────────────────
    projector_kwargs = {}
    if args.w_ori is not None:
        projector_kwargs['w_ori'] = args.w_ori
    if args.approach_ori_boost is not None:
        projector_kwargs['approach_ori_boost'] = args.approach_ori_boost
    if args.approach_elbow_damp is not None:
        projector_kwargs['approach_elbow_damp'] = args.approach_elbow_damp
    if projector_kwargs:
        print(f"[Info] Projector overrides: {projector_kwargs}")

    projector = HumanElbowProjector(
        arm_joint_names=[
            "robot0_joint1", "robot0_joint2", "robot0_joint3",
            "robot0_joint4", "robot0_joint5", "robot0_joint6", "robot0_joint7"
        ],
        shoulder_body="robot0_link2",
        elbow_body="robot0_link4",
        wrist_body="robot0_link6",
        **projector_kwargs,
    )
    projector.bind(sim)

    # ───────────────────────────────────────────────────────
    #  Load demo
    # ───────────────────────────────────────────────────────
    q_demo = load_demo_joint_states(args.hdf5, args.demo_idx)
    T = q_demo.shape[0]
    print(f"[Info] Demo shape: {q_demo.shape}")

    # Load gripper commands
    with h5py.File(args.hdf5, "r") as f:
        demo = f["data"][f"demo_{args.demo_idx}"]
        actions = np.array(demo["actions"], dtype=np.float32)
        gripper_commands_demo = actions[:, 6]

    # ───────────────────────────────────────────────────────
    #  Phase 0: Compute TCP positions and approach schedule
    # ───────────────────────────────────────────────────────
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")

    print("[Phase 0] Computing TCP positions from demo FK ...")
    tcp_positions = compute_tcp_positions(q_demo, model, data, tcp_id)

    if HAS_APPROACH:
        print("[Phase 0] Detecting approach phases ...")
        approach_blend, approach_debug = compute_approach_blend(
            tcp_positions, gripper_commands_demo,
            speed_thresh_fraction=_speed_thresh_frac,
            gripper_lead_frames=_gripper_lead,
            gripper_lag_frames=_gripper_lag,
            blend_smooth_sigma=_blend_sigma,
            tail_blend_fraction=_tail_fraction,
            tail_blend_max=_tail_blend_max,
            blend_deadzone=_blend_deadzone)

        # Log approach detection summary
        n_approach = np.sum(approach_blend > 0.5)
        n_high = np.sum(approach_blend > 0.8)
        debug_f.write("# Approach Detection Summary\n")
        debug_f.write(f"speed_thresh = {approach_debug['speed_thresh']:.6f} m/frame\n")
        debug_f.write(f"gripper_transitions = {approach_debug['gripper_transitions']}\n")
        debug_f.write(f"approach frames (blend>0.5): {n_approach}/{T} ({100*n_approach/T:.1f}%)\n")
        debug_f.write(f"high approach frames (blend>0.8): {n_high}/{T} ({100*n_high/T:.1f}%)\n\n")

        print(f"[Phase 0] Speed threshold: {approach_debug['speed_thresh']*1000:.2f} mm/frame")
        print(f"[Phase 0] Gripper transitions: {approach_debug['gripper_transitions']}")
        print(f"[Phase 0] Approach frames (blend>0.5): {n_approach}/{T} ({100*n_approach/T:.1f}%)")
    else:
        approach_blend = np.zeros(T)
        approach_debug = {}

    # ───────────────────────────────────────────────────────
    #  Phase 1: Per-frame projection with approach_blend
    # ───────────────────────────────────────────────────────
    print("[Phase 1] Running per-frame projection ...")
    q_human = []
    _phase1_t0 = time.time()
    _last_heartbeat = _phase1_t0

    for t, q in enumerate(q_demo):
        # Set demo posture
        data.qpos[:7] = q
        model, data = unwrap_mujoco(sim)
        mujoco.mj_forward(model, data)

        # Project with approach_blend
        if HAS_APPROACH:
            qpos_new, dbg = projector.project(
                (model, data),
                qpos_in=q,
                return_debug=True,
                approach_blend=approach_blend[t],
            )
        else:
            qpos_new, dbg = projector.project(
                (model, data),
                qpos_in=q,
                return_debug=True,
            )

        q_human.append(qpos_new[:7].astype(np.float32))

        # ── Debug logging ──
        data.qpos[:] = 0.0
        data.qpos[:7] = qpos_new[:7]
        mujoco.mj_forward(model, data)

        human_shoulder = data.xpos[shoulder_id].copy()
        human_elbow    = data.xpos[elbow_id].copy()
        human_wrist    = data.xpos[wrist_id].copy()
        human_tcp      = data.xpos[tcp_id].copy()

        debug_f.write(f"\n[t={t:04d}] approach_blend={approach_blend[t]:.3f}\n")
        debug_f.write(f"human_shoulder:{fmt(human_shoulder)}\n")
        debug_f.write(f"human_elbow  : {fmt(human_elbow)}\n")
        debug_f.write(f"human_wrist  : {fmt(human_wrist)}\n")
        debug_f.write(f"human_tcp    : {fmt(human_tcp)}\n")
        if 'w_link7_eff' in dbg:
            debug_f.write(f"w_link7_eff  : {dbg['w_link7_eff']:.2f}\n")
            debug_f.write(f"w_elbow_eff  : {dbg['w_elbow_eff']:.2f}\n")
        if 'w_ori_eff' in dbg:
            debug_f.write(f"w_ori_eff    : {dbg['w_ori_eff']:.2f}\n")
        if 'ori_err_deg' in dbg:
            debug_f.write(f"ori_err_deg  : {dbg['ori_err_deg']:.3f}\n")

        joint_angles_deg = [_rad2deg(v) for v in qpos_new[:7]]
        joint_f.write(
            f"{t:04d} "
            + " ".join(f"{a:+.6f}" for a in joint_angles_deg)
            + f" {approach_blend[t]:.4f}\n"
        )

        if t % 25 == 0:
            ab = approach_blend[t]
            print(f"  t={t}/{T}  TCP_err={dbg['tcp_err']:.4f}  appr={ab:.3f}"
                  + (f"  w_l7={dbg.get('w_link7_eff', 0):.1f}" if 'w_link7_eff' in dbg else ""),
                  flush=True)
        elif time.time() - _last_heartbeat >= 60.0:
            _elapsed = time.time() - _phase1_t0
            print(f"  [Phase1 heartbeat] t={t}/{T} ({100*t/T:.0f}%)  "
                  f"elapsed={_elapsed:.0f}s", flush=True)
            _last_heartbeat = time.time()

    q_human_raw = np.stack(q_human, axis=0)

    # ───────────────────────────────────────────────────────
    #  Phase 2: Post-processing (same as A_preprocess_human_demo.py)
    # ───────────────────────────────────────────────────────
    print("[Phase 2] Post-processing: smoothing + TCP re-correction ...")

    # Pre-compute demo TCP targets (position + orientation)
    tcp_targets = np.zeros((T, 3))
    tcp_ori_targets = np.zeros((T, 3, 3))  # rotation matrices
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_forward(model, data)
        tcp_targets[t] = data.xpos[tcp_id].copy()
        tcp_ori_targets[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    robot_lo = projector.robot_lo
    robot_hi = projector.robot_hi
    SETTLE_FRAMES = 5

    if HAS_SMOOTH:
        print("[Smooth] Using projector's smooth_trajectory ...")
        q_human = projector.smooth_trajectory(
            q_human_raw, q_demo, tcp_targets,
            sg_window=11, lam=5.0, settle_frames=SETTLE_FRAMES)
    else:
        # Bidirectional EMA + TCP IK fix
        DELTA_THRESH_DEG = 5.0
        SMOOTH_ALPHA = 0.3
        MAX_SMOOTH_PASSES = 5
        TCP_FIX_ITERS = 80
        TCP_FIX_TOL = 1e-6

        def _jac_pos_pp(body_id):
            Jp = np.zeros((3, model.nv))
            Jr = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
            return Jp[:, projector.dof_adrs]

        def fix_tcp(q_arm, tcp_target):
            qa = q_arm.copy()
            I3 = np.eye(3)
            damp = 1e-6
            for _ in range(TCP_FIX_ITERS):
                data.qpos[:] = 0.0
                data.qpos[:7] = qa
                mujoco.mj_forward(model, data)
                e = tcp_target - data.xpos[tcp_id]
                if np.linalg.norm(e) < TCP_FIX_TOL:
                    break
                J = _jac_pos_pp(tcp_id)
                JJT = J @ J.T + damp * I3
                dq = J.T @ np.linalg.solve(JJT, e)
                dq = np.clip(dq, -0.005, 0.005)
                qa += dq
                qa = np.clip(qa, robot_lo, robot_hi)
            return qa

        def _jac_rot_pp(body_id):
            """Rotational Jacobian for a body."""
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

            Solves the 6-DoF task (3 pos + 3 ori) using damped least squares,
            keeping TCP position exact while pulling orientation toward demo.
            """
            qa = q_arm.copy()
            I6 = np.eye(6)
            damp = 1e-5
            for _ in range(TCP_FIX_ITERS):
                data.qpos[:] = 0.0
                data.qpos[:7] = qa
                mujoco.mj_forward(model, data)
                # Position error
                e_pos = tcp_target - data.xpos[tcp_id]
                # Orientation error
                R_cur = data.xmat[tcp_id].reshape(3, 3)
                e_ori = _ori_error(R_target, R_cur) * ori_weight
                # Stack into 6D task
                e6 = np.concatenate([e_pos, e_ori])
                if np.linalg.norm(e_pos) < TCP_FIX_TOL and np.linalg.norm(e_ori) < 0.01:
                    break
                Jp = _jac_pos_pp(tcp_id)
                Jr = _jac_rot_pp(tcp_id)
                J6 = np.vstack([Jp, Jr * ori_weight])
                JJT = J6 @ J6.T + damp * I6
                dq = J6.T @ np.linalg.solve(JJT, e6)
                dq = np.clip(dq, -0.005, 0.005)
                qa += dq
                qa = np.clip(qa, robot_lo, robot_hi)
            return qa

        q_human = q_human_raw.copy()
        for pass_i in range(MAX_SMOOTH_PASSES):
            dq = np.abs(np.diff(q_human[SETTLE_FRAMES:], axis=0))
            max_delta_deg = np.degrees(dq.max())
            if max_delta_deg <= DELTA_THRESH_DEG:
                print(f"[Smooth] Pass {pass_i}: max_delta={max_delta_deg:.2f}° ≤ {DELTA_THRESH_DEG}° → done")
                break
            print(f"[Smooth] Pass {pass_i}: max_delta={max_delta_deg:.2f}° → smoothing",
                  flush=True)

            q_fwd = q_human.copy()
            for t in range(SETTLE_FRAMES + 1, T):
                q_fwd[t] = SMOOTH_ALPHA * q_human[t] + (1.0 - SMOOTH_ALPHA) * q_fwd[t - 1]
            q_bwd = q_fwd.copy()
            for t in range(T - 2, SETTLE_FRAMES, -1):
                q_bwd[t] = SMOOTH_ALPHA * q_fwd[t] + (1.0 - SMOOTH_ALPHA) * q_bwd[t + 1]
            q_new = (q_fwd + q_bwd) / 2.0
            q_new[:SETTLE_FRAMES + 1] = q_human[:SETTLE_FRAMES + 1]

            _smooth_t0 = time.time()
            _smooth_hb = _smooth_t0
            for t in range(SETTLE_FRAMES + 1, T):
                # Scale ori_weight by approach_blend: full during pick/place, zero in free motion
                ow_t = args.ori_weight * approach_blend[t]
                q_new[t] = fix_tcp_with_ori(q_new[t], tcp_targets[t],
                                            tcp_ori_targets[t], ori_weight=ow_t)
                if time.time() - _smooth_hb >= 60.0:
                    _sel = time.time() - _smooth_t0
                    print(f"  [Smooth pass {pass_i}] t={t}/{T} ({100*t/T:.0f}%) "
                          f"elapsed={_sel:.0f}s", flush=True)
                    _smooth_hb = time.time()
            q_human = q_new

    # ── Anti-jerk post-smoothing ──
    if not HAS_SMOOTH:
        JERK_THRESH = 0.01
        JERK_PASSES = 3
        MA_WINDOW   = 5
        prev_jerk = float('inf')

        for jp in range(JERK_PASSES):
            dq3 = np.diff(q_human[SETTLE_FRAMES:], n=3, axis=0)
            jerk_per_joint = np.abs(dq3).mean(axis=0)
            mean_jerk = np.linalg.norm(dq3, axis=1).mean()

            if mean_jerk <= JERK_THRESH:
                print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f} → done")
                break

            # Revert if jerk got worse (amplification guard)
            if jp > 0 and mean_jerk > prev_jerk * 1.2:
                print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f} > "
                      f"prev={prev_jerk:.6f} → reverting & stopping")
                q_human = q_human_backup.copy()
                break

            q_human_backup = q_human.copy()
            prev_jerk = mean_jerk

            if mean_jerk <= JERK_THRESH:
                print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f} → done")
                break

            avg_jj = jerk_per_joint.mean()
            high_jerk_joints = np.where(jerk_per_joint > avg_jj * 1.5)[0]
            if len(high_jerk_joints) == 0:
                break

            print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f}, "
                  f"high-jerk joints={high_jerk_joints.tolist()}")

            hw = MA_WINDOW
            q_smooth = q_human.copy()
            for j in high_jerk_joints:
                for t in range(SETTLE_FRAMES + 1, T):
                    lo = max(SETTLE_FRAMES, t - hw)
                    hi_t = min(T - 1, t + hw)
                    q_smooth[t, j] = q_human[lo:hi_t + 1, j].mean()
            q_smooth = np.clip(q_smooth, robot_lo, robot_hi)

            freeze_mask = np.zeros(7, dtype=bool)
            freeze_mask[high_jerk_joints] = True

            def _jac_partial(body_id):
                """Return (Jp_partial, Jr_partial) with frozen columns zeroed."""
                Jp_full = np.zeros((3, model.nv))
                Jr_full = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, Jp_full, Jr_full, body_id)
                Jp = Jp_full[:, projector.dof_adrs].copy()
                Jr = Jr_full[:, projector.dof_adrs].copy()
                Jp[:, freeze_mask] = 0.0
                Jr[:, freeze_mask] = 0.0
                return Jp, Jr

            I6 = np.eye(6)
            damp = 1e-6
            _aj_t0 = time.time()
            _aj_hb = _aj_t0
            for t in range(SETTLE_FRAMES + 1, T):
                # Scale ori weight by approach_blend (zero in free motion)
                ORI_W_t = args.ori_weight_antijerk * approach_blend[t]
                qa = q_smooth[t].copy()
                for _ in range(TCP_FIX_ITERS):
                    data.qpos[:] = 0.0
                    data.qpos[:7] = qa
                    mujoco.mj_forward(model, data)
                    e_pos = tcp_targets[t] - data.xpos[tcp_id]
                    R_cur = data.xmat[tcp_id].reshape(3, 3)
                    e_ori = _ori_error(R_cur, tcp_ori_targets[t])
                    if np.linalg.norm(e_pos) < TCP_FIX_TOL:
                        break
                    Jp, Jr = _jac_partial(tcp_id)
                    J6 = np.vstack([Jp, ORI_W_t * Jr])
                    e6 = np.concatenate([e_pos, ORI_W_t * e_ori])
                    JJT = J6 @ J6.T + damp * I6
                    dq_step = J6.T @ np.linalg.solve(JJT, e6)
                    dq_step = np.clip(dq_step, -0.005, 0.005)
                    qa += dq_step
                    qa = np.clip(qa, robot_lo, robot_hi)
                q_smooth[t] = qa
                if time.time() - _aj_hb >= 60.0:
                    _aje = time.time() - _aj_t0
                    print(f"  [AntiJerk pass {jp}] t={t}/{T} ({100*t/T:.0f}%) "
                          f"elapsed={_aje:.0f}s", flush=True)
                    _aj_hb = time.time()
            q_human = q_smooth

    # ── Final stats ──
    dq_final = np.abs(np.diff(q_human[SETTLE_FRAMES:], axis=0))
    print(f"[Smooth] Final max_delta: {np.degrees(dq_final.max()):.2f}° "
          f"per-joint: {np.degrees(dq_final.max(axis=0)).round(2)}")

    tcp_errs = []
    ori_errs = []
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_human[t]
        mujoco.mj_forward(model, data)
        tcp_errs.append(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))
        R_cur = data.xmat[tcp_id].reshape(3, 3)
        ori_errs.append(np.degrees(np.linalg.norm(_ori_error(R_cur, tcp_ori_targets[t]))))
    tcp_errs = np.array(tcp_errs)
    ori_errs = np.array(ori_errs)
    print(f"[Smooth] TCP err: max={tcp_errs.max()*1000:.4f}mm mean={tcp_errs.mean()*1000:.4f}mm")
    print(f"[Smooth] Ori err: max={ori_errs.max():.2f}° mean={ori_errs.mean():.2f}°")

    # ───────────────────────────────────────────────────────
    #  Save
    # ───────────────────────────────────────────────────────
    gripper_commands_human = gripper_commands_demo.copy()

    np.savez(
        out_path,
        task_name=task_name,
        demo_idx=args.demo_idx,
        joint_states_demo=q_demo,
        joint_states_human=q_human,
        gripper_commands_demo=gripper_commands_demo,
        gripper_commands_human=gripper_commands_human,
        approach_blend=approach_blend,
        tcp_speed=approach_debug.get("smoothed_speed", np.zeros(T)),
    )

    print(f"[OK] Saved to {out_path}")
    print(f"     demo shape  : {q_demo.shape}")
    print(f"     human shape : {q_human.shape}")

    try:
        debug_f.close()
        joint_f.close()
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
