# A_preprocess_human_demo_20.py
# ──────────────────────────────────────────────────────────────
# Physics-grounded phase detection preprocessor (v20)
#
# Based on v17, but replaces Gaussian approach-blend smoothing with a
# constrained smoothing optimization that keeps critical anchor frames
# fixed at blend = 1.
#
# Key changes from v14:
#   1. REMOVED terminal ramp — was a heuristic, not physics-based
#   2. REMOVED TCP pause detection — replaced by env state detection
#   3. ADDED env state detection from sim_states:
#      - Free-body object movement (quaternion norm heuristic)
#      - Articulation joint changes (buttons, knobs, doors)
#      These directly detect manipulation success → reliable blend
#   4. Projector v24 support (blend-dependent EEF constraint)
#   5. Relaxed deviation cap: 45° safety net (projector handles task)
#
# Blend hierarchy (priority via element-wise max):
#   Level 3   (max 1.0)  — Gripper transition (open ↔ close)
#   Level 2.5 (max 1.0)  — Articulation change (knobs, doors, drawers)
#   Level 2   (max 0.85) — Object position change (free-body movement)
#   Level 1.5 (max 1.0)  — Holding ramp (COMMENTED OUT — artic covers it)
#   (NO terminal ramp, NO pause detection)
#
# Pipeline:
#   Phase 0  — Detect critical phases (configurable: gripper / object / articulation)
#   Phase 1  — Per-frame null-space projection (projector v24)
#   Phase 1a — 3-tier deviation clamp (free=90° / partial=45° / critical=25°)
#   Phase 1b — TCP correction for initial frames
#   Phase 2  — Sequential delta capping + TCP IK (optional)
#   Phase 3  — Jerk-minimizing Gaussian smoothing (optional)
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
from scipy.optimize import minimize as scipy_minimize

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ═══════════════════════════════════════════════════════════════
#  Defaults
# ═══════════════════════════════════════════════════════════════

# --- Approach detection ---
SPEED_SMOOTH_WINDOW   = 11
SPEED_THRESH_FRACTION = 0.18
SPEED_THRESH_ABS      = 0.0015
GRIPPER_LEAD_FRAMES   = 50
GRIPPER_LAG_FRAMES    = 10
BLEND_SMOOTH_SIGMA    = 5.0
BLEND_CURVATURE_LAMBDA = 10.0
BLEND_OPT_MAXITER     = 500
BLEND_OPT_FTOL        = 1e-9
BLEND_ANCHOR_EPS      = 1e-9

# --- Tiered importance ---
HOLDING_BLEND_VALUE   = 0.40
HOLDING_RAMP_FRACTION = 0.70
HOLDING_FINAL_FRACTION = 0.10

# --- Articulation detection (Level 2.5) ---
ARTIC_BLEND_VALUE     = 1.0      # max blend for articulation change
ARTIC_LEAD_FRAMES     = 50       # frames before detected artic change
ARTIC_LAG_FRAMES      = 20       # frames after detected artic change

# --- Object position detection (Level 2) ---
OBJ_POS_BLEND_VALUE   = 1.0      # max blend at placement end (ramps to this)
OBJ_POS_TAIL_FRAC     = 0.30     # only blend last 30% of each movement segment
OBJ_POS_LAG_FRAMES    = 10       # frames after movement segment ends
OBJ_MOVE_THRESH       = 0.005   # m, minimum position change for free-body
OBJ_QUAT_THRESH       = 0.02    # quaternion diff norm for free-body rotation
ARTIC_THRESH          = 0.002   # per-frame change (rad for hinge, m for slide)

# --- Deviation clamp (relaxed from v14) ---
DEV_FREE_DEG          = 90.0    # widened: null-space projection preserves EEF
DEV_PARTIAL_DEG       = 45.0    # widened: let Soechting model express itself
DEV_CRITICAL_DEG      = 25.0    # widened: 10→25 to allow more humanization

# --- EMA smoothing (Phase 1.5) — SKIPPED by default ---
SMOOTH_ALPHA          = 0.15
MAX_SMOOTH_PASSES     = 4
SMOOTH_DELTA_THRESH   = 5.0
TCP_FIX_ITERS         = 40
TCP_FIX_TOL           = 1e-5
SKIP_EMA_DEFAULT      = True

# --- Delta capping (Phase 2) ---
MAX_DELTA_DEG         = 5.0
MAX_DELTA_DEG_EXPAND  = 7.0
TCP_ERR_EXPAND_THRESH = 0.002

# --- Jerk smoothing (Phase 3) ---
JERK_SMOOTH_SIGMA     = 1.5
JERK_SMOOTH_PASSES    = 2

PHASE_DETECT_CHOICES = ("gripper", "object", "articulation")
CONTROL_SMOOTH_CHOICES = ("cap", "smooth")


# ═══════════════════════════════════════════════════════════════
#  Projector import
# ═══════════════════════════════════════════════════════════════

PROJECTOR_MODULES = {
    18: "A_elbow_projector_18",
    19: "A_elbow_projector_19",
    20: "A_elbow_projector_20",
    22: "A_elbow_projector_22",
    24: "A_elbow_projector_24",
    25: "A_elbow_projector_25",
    26: "A_elbow_projector_26",
    27: "A_elbow_projector_27",
    28: "A_elbow_projector_28",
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


def _normalize_multi_choice_args(values, valid_choices, arg_name):
    if values is None:
        values = list(valid_choices)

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


def _constrained_blend_smooth(raw, sigma,
                              curvature_lambda=BLEND_CURVATURE_LAMBDA,
                              anchor_eps=BLEND_ANCHOR_EPS,
                              maxiter=BLEND_OPT_MAXITER,
                              ftol=BLEND_OPT_FTOL):
    """Smooth raw blend while keeping anchor frames fixed at 1.

    Solves:

        min_b  sum_t (b_t - raw_t)^2
             + lambda sum_t (b_{t+1} - 2 b_t + b_{t-1})^2

        s.t.   b_t = 1    for anchor frames raw_t >= 1 - eps
               0 <= b_t <= 1
    """
    raw = np.asarray(raw, dtype=np.float64)
    T = raw.shape[0]
    if T == 0:
        return raw.copy(), {
            "success": True,
            "status": 0,
            "message": "empty signal",
            "n_anchor_frames": 0,
        }

    x0 = _gaussian_smooth(raw, sigma)
    x0 = np.clip(x0, 0.0, 1.0)

    anchors = raw >= (1.0 - anchor_eps)
    if np.any(anchors):
        x0[anchors] = 1.0

    def _objective(b):
        data_term = np.sum((b - raw) ** 2)
        if T < 3:
            return float(data_term)
        second_diff = b[2:] - 2.0 * b[1:-1] + b[:-2]
        smooth_term = curvature_lambda * np.sum(second_diff ** 2)
        return float(data_term + smooth_term)

    constraints = [
        {
            'type': 'eq',
            'fun': (lambda b, idx=idx: b[idx] - 1.0),
        }
        for idx in np.where(anchors)[0]
    ]
    bounds = [(0.0, 1.0)] * T

    result = scipy_minimize(
        _objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': maxiter, 'ftol': ftol},
    )

    blend = np.clip(result.x if result.success else x0, 0.0, 1.0)
    if np.any(anchors):
        blend[anchors] = 1.0

    return blend, {
        "success": bool(result.success),
        "status": int(getattr(result, "status", 0)),
        "message": str(getattr(result, "message", "")),
        "n_anchor_frames": int(np.sum(anchors)),
        "anchor_mask": anchors,
    }


# ═══════════════════════════════════════════════════════════════
#  Env state detection — physics-grounded phase detection (v16)
# ═══════════════════════════════════════════════════════════════

def detect_env_state_changes(sim_states, robot_nq,
                             obj_move_thresh=OBJ_MOVE_THRESH,
                             obj_quat_thresh=OBJ_QUAT_THRESH,
                             artic_thresh=ARTIC_THRESH):
    """Detect environment state changes from sim_states.

    State layout: [time(1), qpos(nq_total), qvel(nv)]
      - time:  simulation time (1 dim)
      - qpos:  robot_nq joint positions + env object/articulation positions
      - qvel:  joint velocities (must be excluded from detection)

    Returns:
        object_moved: (T,) bool — any free-body object moved at frame t
        artic_changed: (T,) bool — any articulation joint changed at frame t
        env_change_frames: list of frame indices with detected changes
    """
    T = sim_states.shape[0]
    total_dim = sim_states.shape[1]

    object_moved  = np.zeros(T, dtype=bool)
    artic_changed = np.zeros(T, dtype=bool)

    # Strip time column (index 0) and robot qpos
    env_with_vel = sim_states[:, 1 + robot_nq:]
    D_full = env_with_vel.shape[1]

    if D_full == 0:
        return object_moved, artic_changed, []

    # Count free bodies via quaternion heuristic to find qpos/qvel boundary.
    # State formula: total = 1 + nq + nv, where nv = nq - n_free
    # (free joints: 7 qpos, 6 qvel; hinge/slide: 1 qpos, 1 qvel)
    n_free = 0
    i = 0
    while i < D_full:
        if i + 6 < D_full:
            quat_candidate = env_with_vel[0, i+3:i+7]
            quat_norm = np.linalg.norm(quat_candidate)
            if abs(quat_norm - 1.0) < 0.1:
                n_free += 1
                i += 7
                continue
        i += 1

    nq_total = (total_dim - 1 + n_free) // 2
    env_qpos_dim = nq_total - robot_nq

    if env_qpos_dim <= 0 or env_qpos_dim > D_full:
        # Fallback: can't determine boundary, use full data
        env_qpos_dim = D_full

    # Only analyze env qpos (exclude qvel)
    env_states = env_with_vel[:, :env_qpos_dim]
    D = env_qpos_dim

    # Identify free-body objects (pos[3] + quat[4] = 7 per body)
    # and articulation joints (1 DOF each, remaining after free bodies)
    free_body_slices = []
    artic_indices = []

    i = 0
    while i < D:
        if i + 6 < D:
            quat_candidate = env_states[0, i+3:i+7]
            quat_norm = np.linalg.norm(quat_candidate)
            if abs(quat_norm - 1.0) < 0.1:
                free_body_slices.append((i, i+3))
                i += 7
                continue
        artic_indices.append(i)
        i += 1

    # Detect free-body object movement
    for pos_start, quat_start in free_body_slices:
        for t in range(1, T):
            pos_diff = np.linalg.norm(
                env_states[t, pos_start:pos_start+3] -
                env_states[t-1, pos_start:pos_start+3])
            quat_diff = np.linalg.norm(
                env_states[t, quat_start:quat_start+4] -
                env_states[t-1, quat_start:quat_start+4])
            if pos_diff > obj_move_thresh or quat_diff > obj_quat_thresh:
                object_moved[t] = True

    # Detect articulation joint changes
    for idx in artic_indices:
        for t in range(1, T):
            if abs(env_states[t, idx] - env_states[t-1, idx]) > artic_thresh:
                artic_changed[t] = True

    env_change_frames = list(np.where(object_moved | artic_changed)[0])
    return object_moved, artic_changed, env_change_frames


# ═══════════════════════════════════════════════════════════════
#  Approach detection — physics-grounded (v16)
# ═══════════════════════════════════════════════════════════════

def compute_approach_blend(tcp_pos, gripper_commands, sim_states=None,
                           robot_nq=9,
                           use_gripper_detect=True,
                           use_object_detect=True,
                           use_articulation_detect=True,
                           speed_window=SPEED_SMOOTH_WINDOW,
                           speed_thresh_frac=SPEED_THRESH_FRACTION,
                           speed_thresh_abs=SPEED_THRESH_ABS,
                           gripper_lead=GRIPPER_LEAD_FRAMES,
                           gripper_lag=GRIPPER_LAG_FRAMES,
                           blend_sigma=BLEND_SMOOTH_SIGMA,
                           holding_blend_value=HOLDING_BLEND_VALUE,
                           holding_ramp_fraction=HOLDING_RAMP_FRACTION,
                           holding_final_fraction=HOLDING_FINAL_FRACTION,
                           artic_blend_value=ARTIC_BLEND_VALUE,
                           artic_lead=ARTIC_LEAD_FRAMES,
                           artic_lag=ARTIC_LAG_FRAMES,
                           obj_pos_blend_value=OBJ_POS_BLEND_VALUE,
                           obj_pos_tail_frac=OBJ_POS_TAIL_FRAC,
                           obj_pos_lag=OBJ_POS_LAG_FRAMES,
                           obj_move_thresh=OBJ_MOVE_THRESH,
                           obj_quat_thresh=OBJ_QUAT_THRESH,
                           artic_thresh=ARTIC_THRESH,
                           blend_curvature_lambda=BLEND_CURVATURE_LAMBDA,
                           blend_opt_maxiter=BLEND_OPT_MAXITER,
                           blend_opt_ftol=BLEND_OPT_FTOL,
                           blend_anchor_eps=BLEND_ANCHOR_EPS):
    """Per-frame approach_blend ∈ [0, 1] with physics-grounded tiers (v18).

    Level 3   (max 1.0)  — Gripper phase change (open ↔ close)
    Level 2.5 (max 1.0)  — Articulation change (knobs, doors, drawers)
    Level 2   (max 1.0)  — Object placement ramp (last 30% of movement segment)
    Level 1.5 (COMMENTED OUT) — Holding ramp (artic covers it)

    Priority: combined via element-wise max, then constrained-smoothed
    with anchor frames fixed at blend = 1.
    """
    T = tcp_pos.shape[0]

    # ── TCP speed (for debug output and first_active detection) ──
    speed = np.zeros(T)
    speed[1:] = np.linalg.norm(np.diff(tcp_pos, axis=0), axis=1)
    speed = _smooth_1d(speed, speed_window)

    max_speed = np.max(speed[5:]) if T > 5 else np.max(speed)
    thresh = max(max_speed * speed_thresh_frac, speed_thresh_abs)

    first_active = int(np.argmax(speed > thresh * 0.5))
    if first_active == 0 and speed[0] <= thresh * 0.5:
        first_active = T

    gripper_blend = np.zeros(T)
    gripper_transitions = []
    if use_gripper_detect:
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

    # ── Level 2.5: Articulation change (knobs, doors, drawers — max 1.0) ──
    artic_blend = np.zeros(T)
    # ── Level 2: Object position change (free-body movement — max 0.85) ──
    obj_pos_blend = np.zeros(T)
    object_moved = np.zeros(T, dtype=bool)
    artic_changed = np.zeros(T, dtype=bool)
    n_artic_change_frames = 0
    n_obj_move_frames = 0

    if sim_states is not None and (use_object_detect or use_articulation_detect):
        object_moved, artic_changed, env_change_frames = \
            detect_env_state_changes(sim_states, robot_nq,
                                     obj_move_thresh, obj_quat_thresh,
                                     artic_thresh)

        if use_articulation_detect:
            artic_change_frames = list(np.where(artic_changed)[0])
            n_artic_change_frames = len(artic_change_frames)
            for t_change in artic_change_frames:
                for dt in range(-artic_lead, artic_lag + 1):
                    tt = t_change + dt
                    if 0 <= tt < T:
                        if dt < 0:
                            val = artic_blend_value * (1.0 - abs(dt) / artic_lead)
                        else:
                            val = artic_blend_value * (
                                (1.0 - dt / artic_lag) if artic_lag > 0 else 1.0)
                        artic_blend[tt] = max(artic_blend[tt], val)

        if use_object_detect:
            obj_move_frames = list(np.where(object_moved)[0])
            n_obj_move_frames = len(obj_move_frames)

            segments = []
            if obj_move_frames:
                seg_start = obj_move_frames[0]
                seg_end = obj_move_frames[0]
                for f in obj_move_frames[1:]:
                    if f - seg_end <= 3:
                        seg_end = f
                    else:
                        segments.append((seg_start, seg_end))
                        seg_start = f
                        seg_end = f
                segments.append((seg_start, seg_end))

            for seg_start, seg_end in segments:
                seg_len = seg_end - seg_start + 1
                tail_len = max(1, int(seg_len * obj_pos_tail_frac))
                ramp_start = seg_end - tail_len + 1

                for t in range(ramp_start, seg_end + 1):
                    progress = (t - ramp_start) / max(1, tail_len - 1)
                    val = obj_pos_blend_value * progress
                    obj_pos_blend[t] = max(obj_pos_blend[t], val)

                for dt in range(1, obj_pos_lag + 1):
                    tt = seg_end + dt
                    if 0 <= tt < T:
                        val = obj_pos_blend_value * (
                            (1.0 - dt / obj_pos_lag) if obj_pos_lag > 0 else 1.0)
                        obj_pos_blend[tt] = max(obj_pos_blend[tt], val)

    # ── Level 1.5: Holding phase — COMMENTED OUT ──
    # Articulation changes (Level 2.5) fully cover every holding phase
    # across all 10 libero_10 tasks, making this redundant.
    holding_blend = np.zeros(T)
    # if gripper_transitions and holding_blend_value > 0:
    #     gripper_closed = gripper_commands > 0
    #     close_transitions = [gt for gt in gripper_transitions
    #                          if gripper_commands[min(gt, T - 1)] > 0]
    #     for close_t in close_transitions:
    #         next_open_t = T
    #         for gt in gripper_transitions:
    #             if gt > close_t and gripper_commands[min(gt, T - 1)] < 0:
    #                 next_open_t = gt
    #                 break
    #         holding_len = next_open_t - close_t
    #         if holding_len <= 0:
    #             continue
    #         ramp_start = close_t + int((1.0 - holding_ramp_fraction) * holding_len)
    #         ramp_end = next_open_t
    #         ramp_len = ramp_end - ramp_start
    #         final_start = ramp_end - max(1, int(holding_final_fraction * ramp_len))
    #         for t in range(ramp_start, ramp_end):
    #             if gripper_closed[t]:
    #                 progress = (t - ramp_start) / max(1, ramp_end - 1 - ramp_start)
    #                 if t >= final_start:
    #                     final_progress = (t - final_start) / max(1, ramp_end - 1 - final_start)
    #                     val = holding_blend_value + (1.0 - holding_blend_value) * final_progress
    #                 else:
    #                     val = holding_blend_value * progress
    #                 holding_blend[t] = max(holding_blend[t], val)

    # ── Combine (max of all tiers) + constrained smoothing ──
    raw = np.maximum(np.maximum(artic_blend, obj_pos_blend),
                     gripper_blend)
    blend, smooth_info = _constrained_blend_smooth(
        raw,
        blend_sigma,
        curvature_lambda=blend_curvature_lambda,
        anchor_eps=blend_anchor_eps,
        maxiter=blend_opt_maxiter,
        ftol=blend_opt_ftol,
    )
    blend = np.clip(blend, 0.0, 1.0)
    if T > 0:
        # Keep the initial frame fully free and ramp in smoothly.
        blend[0] = 0.0
        for idx, cap in enumerate((0.25, 0.5, 0.75), start=1):
            if idx < T:
                blend[idx] = min(blend[idx], cap)

    n_gripper_frames   = int(np.sum(gripper_blend > 0.5))
    n_holding_frames   = int(np.sum(holding_blend > 0))
    n_artic_frames     = int(np.sum(artic_blend > 0))
    n_obj_pos_frames   = int(np.sum(obj_pos_blend > 0))

    debug = {
        "speed_thresh":       thresh,
        "first_active":       first_active,
        "holding_blend":      holding_blend,
        "gripper_blend":      gripper_blend,
        "artic_blend":        artic_blend,
        "obj_pos_blend":      obj_pos_blend,
        "env_state_blend":    np.maximum(artic_blend, obj_pos_blend),  # compat
        "smoothed_speed":     speed,
        "n_gripper_frames":   n_gripper_frames,
        "n_holding_frames":   n_holding_frames,
        "n_artic_frames":     n_artic_frames,
        "n_obj_pos_frames":   n_obj_pos_frames,
        "n_artic_change_frames": n_artic_change_frames,
        "n_obj_move_frames":  n_obj_move_frames,
        "n_env_state_frames": n_artic_frames + n_obj_pos_frames,  # compat
        "n_env_change_frames": n_artic_change_frames + n_obj_move_frames,
        "object_moved":       object_moved,
        "artic_changed":      artic_changed,
        # Compatibility keys (v14 consumers expect these)
        "n_pause_frames":     0,
        "pause_blend":        np.zeros(T),
        "pause_thresh":       0.0,
        "speed_blend":        np.zeros(T),
        "terminal_blend":     np.zeros(T),
        "n_terminal_frames":  0,
        "raw_blend":          raw,
        "critical_anchor_mask": smooth_info["anchor_mask"],
        "blend_solver_success": smooth_info["success"],
        "blend_solver_status":  smooth_info["status"],
        "blend_solver_message": smooth_info["message"],
        "n_anchor_frames":      smooth_info["n_anchor_frames"],
        "use_gripper_detect": bool(use_gripper_detect),
        "use_object_detect": bool(use_object_detect),
        "use_articulation_detect": bool(use_articulation_detect),
    }
    return blend, debug


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Physics-grounded phase detection preprocessor v20")

    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", default="humanized_demos")
    ap.add_argument("--out_name", default=None)
    ap.add_argument("--projector", type=int, default=27,
                    choices=sorted(PROJECTOR_MODULES.keys()))
    ap.add_argument("--phase_detect", nargs="+", default=list(PHASE_DETECT_CHOICES),
                    help="Phase detectors to enable: gripper, object, articulation. "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--control_smooth", nargs="+", default=list(CONTROL_SMOOTH_CHOICES),
                    help="Control stages to enable: cap (Phase 2), smooth (Phase 3). "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--no_control_smooth", dest="control_smooth",
                    action="store_const", const=[],
                    help="Disable both control stages, i.e. skip Phase 2 cap and Phase 3 smooth.")

    # Projector weights (forwarded)
    ap.add_argument("--w_temporal", type=float, default=30.0)
    ap.add_argument("--w_ori", type=float, default=0.0)
    ap.add_argument("--approach_ori_boost", type=float, default=14.0)
    ap.add_argument("--approach_elbow_damp", type=float, default=0.95)
    ap.add_argument("--w_elbow", type=float, default=36.0)
    ap.add_argument("--w_link7", type=float, default=6.0)
    ap.add_argument("--w_posture", type=float, default=0.05)

    # Phase 1a — 3-tier deviation clamp (relaxed from v14)
    ap.add_argument("--max_dev_deg", type=float, default=25.0,
                    help="(Legacy) Max per-joint deviation from demo.")
    ap.add_argument("--approach_dev_reduce", type=float, default=0.6,
                    help="(Legacy) Reduce max_dev by this fraction at blend=1.0.")
    ap.add_argument("--dev_free_deg", type=float, default=DEV_FREE_DEG,
                    help="Max deviation in free phase (blend<0.05). "
                         "0 = unlimited. Default: 45.0 (relaxed from v14).")
    ap.add_argument("--dev_partial_deg", type=float, default=DEV_PARTIAL_DEG,
                    help="Max deviation at blend=0.5 (partial phase). "
                         "Default: 25.0.")
    ap.add_argument("--dev_critical_deg", type=float, default=DEV_CRITICAL_DEG,
                    help="Max deviation at blend=1.0 (critical phase). "
                         "Default: 10.0 (relaxed from v14's 8.0).")

    # Approach detection
    ap.add_argument("--speed_thresh_frac", type=float,
                    default=SPEED_THRESH_FRACTION)
    ap.add_argument("--gripper_lead", type=int, default=GRIPPER_LEAD_FRAMES)
    ap.add_argument("--gripper_lag", type=int, default=GRIPPER_LAG_FRAMES)
    ap.add_argument("--blend_sigma", type=float, default=BLEND_SMOOTH_SIGMA)
    ap.add_argument("--blend_curvature_lambda", type=float,
                    default=BLEND_CURVATURE_LAMBDA)
    ap.add_argument("--blend_opt_maxiter", type=int,
                    default=BLEND_OPT_MAXITER)
    ap.add_argument("--blend_opt_ftol", type=float,
                    default=BLEND_OPT_FTOL)
    ap.add_argument("--blend_anchor_eps", type=float,
                    default=BLEND_ANCHOR_EPS)

    # Holding ramp (kept from v14)
    ap.add_argument("--holding_ramp_fraction", type=float,
                    default=HOLDING_RAMP_FRACTION)
    ap.add_argument("--holding_blend_value", type=float,
                    default=HOLDING_BLEND_VALUE)
    ap.add_argument("--holding_final_fraction", type=float,
                    default=HOLDING_FINAL_FRACTION)

    # Articulation detection (Level 2.5) and object position (Level 2)
    ap.add_argument("--artic_blend_value", type=float,
                    default=ARTIC_BLEND_VALUE,
                    help="Blend value for articulation change tier (Level 2.5)")
    ap.add_argument("--artic_lead", type=int,
                    default=ARTIC_LEAD_FRAMES,
                    help="Frames before detected articulation change")
    ap.add_argument("--artic_lag", type=int,
                    default=ARTIC_LAG_FRAMES,
                    help="Frames after detected articulation change")
    ap.add_argument("--obj_pos_blend_value", type=float,
                    default=OBJ_POS_BLEND_VALUE,
                    help="Blend value for object position change tier (Level 2)")
    ap.add_argument("--obj_pos_tail_frac", type=float,
                    default=OBJ_POS_TAIL_FRAC,
                    help="Fraction of movement segment tail to ramp blend (0-1)")
    ap.add_argument("--obj_pos_lag", type=int,
                    default=OBJ_POS_LAG_FRAMES,
                    help="Frames after detected object movement")
    ap.add_argument("--obj_move_thresh", type=float,
                    default=OBJ_MOVE_THRESH,
                    help="Min position change for free-body object detection (m)")
    ap.add_argument("--obj_quat_thresh", type=float,
                    default=OBJ_QUAT_THRESH,
                    help="Min quaternion diff for free-body rotation detection")
    ap.add_argument("--artic_thresh", type=float,
                    default=ARTIC_THRESH,
                    help="Min change in articulation joint (rad)")

    # EMA smoothing (Phase 1.5)
    ap.add_argument("--smooth_alpha", type=float, default=SMOOTH_ALPHA)
    ap.add_argument("--skip_ema", action="store_true", default=True)
    ap.add_argument("--no_skip_ema", dest="skip_ema", action="store_false")
    ap.add_argument("--ori_weight", type=float, default=1.0)

    # Delta capping (Phase 2)
    ap.add_argument("--max_delta_deg", type=float, default=MAX_DELTA_DEG)
    ap.add_argument("--max_delta_expand", type=float, default=MAX_DELTA_DEG_EXPAND)
    ap.add_argument("--tcp_err_expand", type=float,
                    default=TCP_ERR_EXPAND_THRESH)
    ap.add_argument("--phase2_ignore_demo_bounds", action="store_true", default=True,
                    help="Default in v19: in Phase 2, use only q_prev-centered delta-cap boxes and robot limits, without intersecting q_demo +/- per_frame_max.")
    ap.add_argument("--phase2_use_demo_bounds", dest="phase2_ignore_demo_bounds",
                    action="store_false",
                    help="Restore v18-style Phase 2 q_demo +/- per_frame_max intersections.")
    ap.add_argument("--save_phase_diagnostics", action="store_true",
                    help="Save Phase 2 joint states and TCP diagnostics into the output NPZ for analysis.")

    # Jerk smoothing (Phase 3)
    ap.add_argument("--smooth_jerk", action="store_true", default=True)
    ap.add_argument("--no_smooth_jerk", dest="smooth_jerk",
                    action="store_false")
    ap.add_argument("--jerk_sigma", type=float, default=JERK_SMOOTH_SIGMA)
    ap.add_argument("--jerk_passes", type=int, default=JERK_SMOOTH_PASSES)
    ap.add_argument("--phase3_ignore_demo_bounds", action="store_true", default=True,
                    help="Default in v19: in Phase 3, smooth under q_prev-centered jerk boxes and robot limits only, without intersecting q_demo +/- per_frame_max.")
    ap.add_argument("--phase3_use_demo_bounds", dest="phase3_ignore_demo_bounds",
                    action="store_false",
                    help="Restore v18-style Phase 3 q_demo +/- per_frame_max intersections.")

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

    use_phase2 = "cap" in args.control_smooth
    use_phase3 = "smooth" in args.control_smooth

    # ─── Setup ───
    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Preprocessor v20 + Projector v{args.projector}")
    print(f"[Info] phase_detect={','.join(args.phase_detect)}")
    print(f"[Info] control_smooth={','.join(args.control_smooth) if args.control_smooth else 'none'}")
    print(f"[Info] w_temporal={args.w_temporal}, w_posture={args.w_posture}, "
          f"approach_ori_boost={args.approach_ori_boost}, "
          f"approach_elbow_damp={args.approach_elbow_damp}")
    print(f"[Info] Env state detection: obj_move={args.obj_move_thresh}m, "
          f"obj_quat={args.obj_quat_thresh}, artic={args.artic_thresh}rad")
    if args.dev_free_deg >= 0 or args.dev_partial_deg >= 0 or args.dev_critical_deg >= 0:
        _f = 'unlimited' if args.dev_free_deg == 0 else (str(args.dev_free_deg)+'°' if args.dev_free_deg > 0 else 'legacy')
        _p = str(args.dev_partial_deg)+'°' if args.dev_partial_deg >= 0 else 'legacy'
        _c = str(args.dev_critical_deg)+'°' if args.dev_critical_deg >= 0 else 'legacy'
        print(f"[Info] 3-tier deviation: free={_f}, partial={_p}, critical={_c}")
    else:
        print(f"[Info] Free-phase: max_dev={args.max_dev_deg}°, "
              f"reduce={args.approach_dev_reduce}")
    print(f"[Info] max_delta={args.max_delta_deg}°/frame")
    if args.phase2_ignore_demo_bounds:
        print("[Info] Phase 2 debug ablation: ignoring q_demo +/- per_frame_max bounds")
    if args.phase3_ignore_demo_bounds:
        print("[Info] Phase 3 debug ablation: ignoring q_demo +/- per_frame_max bounds")

    task_name = infer_task_name(args.hdf5)
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    # Output paths
    output_name_suffix = _build_output_name_suffix(
        args.phase_detect,
        args.control_smooth,
    )
    out_dir = args.out_dir
    if args.out_dir == "humanized_demos" and output_name_suffix:
        out_dir = f"{args.out_dir}{output_name_suffix}"
    os.makedirs(out_dir, exist_ok=True)
    out_base = args.out_name or f"{task_name}_demo_{args.demo_idx}_humanized"
    out_npz  = os.path.join(out_dir, f"{out_base}.npz")
    out_dbg  = os.path.join(out_dir, f"{out_base}_debug.txt")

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
        demo_grp = f["data"][f"demo_{args.demo_idx}"]
        actions = np.array(demo_grp["actions"], dtype=np.float32)
        gripper_cmds = actions[:, 6]

        # Load sim_states for env state detection (v16 feature)
        sim_states = None
        if "states" in demo_grp:
            sim_states = np.array(demo_grp["states"], dtype=np.float32)
        elif "sim_states" in demo_grp:
            sim_states = np.array(demo_grp["sim_states"], dtype=np.float32)

    # Determine robot_nq (robot arm + gripper DOF, NOT total qpos)
    # State layout in HDF5: [time(1), qpos(nq_total), qvel(nv)]
    # robot qpos = 7 arm joints + 2 gripper joints = 9
    robot_nq = 9  # Panda arm (7) + gripper (2)

    # ─── Body IDs ───
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                "gripper0_eef")

    # ══════════════════════════════════════════════════════════
    #  Phase 0 — Detect critical phases (physics-grounded)
    # ══════════════════════════════════════════════════════════
    print("[Phase 0] Detecting critical phases (physics-grounded) ...")
    tcp_positions = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_positions[t] = data.xpos[tcp_id].copy()

    approach_blend, blend_debug = compute_approach_blend(
        tcp_positions, gripper_cmds,
        sim_states=sim_states,
        robot_nq=robot_nq,
        use_gripper_detect=("gripper" in args.phase_detect),
        use_object_detect=("object" in args.phase_detect),
        use_articulation_detect=("articulation" in args.phase_detect),
        speed_thresh_frac=args.speed_thresh_frac,
        gripper_lead=args.gripper_lead, gripper_lag=args.gripper_lag,
        blend_sigma=args.blend_sigma,
        holding_blend_value=args.holding_blend_value,
        holding_ramp_fraction=args.holding_ramp_fraction,
        holding_final_fraction=args.holding_final_fraction,
        artic_blend_value=args.artic_blend_value,
        artic_lead=args.artic_lead,
        artic_lag=args.artic_lag,
        obj_pos_blend_value=args.obj_pos_blend_value,
        obj_pos_tail_frac=args.obj_pos_tail_frac,
        obj_pos_lag=args.obj_pos_lag,
        obj_move_thresh=args.obj_move_thresh,
        obj_quat_thresh=args.obj_quat_thresh,
        artic_thresh=args.artic_thresh,
        blend_curvature_lambda=args.blend_curvature_lambda,
        blend_opt_maxiter=args.blend_opt_maxiter,
        blend_opt_ftol=args.blend_opt_ftol,
        blend_anchor_eps=args.blend_anchor_eps,
    )

    n_crit  = int(np.sum(approach_blend > 0.5))
    n_free  = int(np.sum(approach_blend < 0.05))
    n_grip  = blend_debug["n_gripper_frames"]
    n_hold  = blend_debug["n_holding_frames"]
    n_artic = blend_debug["n_artic_frames"]
    n_objp  = blend_debug["n_obj_pos_frames"]
    n_artic_c = blend_debug["n_artic_change_frames"]
    n_objp_c  = blend_debug["n_obj_move_frames"]
    print(f"[Phase 0] Speed thresh: {blend_debug['speed_thresh']*1000:.2f} mm/frame")
    print(f"[Phase 0] Critical (blend>0.5): {n_crit}/{T} ({100*n_crit/T:.1f}%)")
    print(f"[Phase 0] Free (blend<0.05): {n_free}/{T} ({100*n_free/T:.1f}%)")
    print(f"[Phase 0] Gripper: {n_grip}, Artic: {n_artic} ({n_artic_c} events), "
          f"ObjPos: {n_objp} ({n_objp_c} events)")
    print(f"[Phase 0] Blend solver: success={blend_debug['blend_solver_success']} "
          f"anchors={blend_debug['n_anchor_frames']}")

    if sim_states is None and any(x in args.phase_detect for x in ("object", "articulation")):
        print("[Phase 0] WARNING: No sim_states found in HDF5 — object/articulation detection disabled")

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
    q_projector = q_human.copy()

    # ══════════════════════════════════════════════════════════
    #  Phase 1a — 3-tier deviation clamp from demo joints
    # ══════════════════════════════════════════════════════════
    use_3tier = (args.dev_free_deg >= 0 or args.dev_partial_deg >= 0
                 or args.dev_critical_deg >= 0)

    if use_3tier:
        free_rad = np.deg2rad(args.dev_free_deg) if args.dev_free_deg > 0 else 1e6
        partial_rad = np.deg2rad(args.dev_partial_deg) if args.dev_partial_deg >= 0 else np.deg2rad(30)
        critical_rad = np.deg2rad(args.dev_critical_deg) if args.dev_critical_deg >= 0 else np.deg2rad(5)

        per_frame_max = np.zeros((T, 7))
        for t in range(T):
            b = approach_blend[t]
            if b < 0.02:
                allowed = free_rad
            elif b < 0.10:
                frac = (b - 0.02) / 0.08
                frac = 0.5 * (1 - np.cos(np.pi * frac))
                allowed = free_rad * (1 - frac) + partial_rad * frac
            elif b <= 0.45:
                allowed = partial_rad
            elif b < 0.55:
                frac = (b - 0.45) / 0.10
                frac = 0.5 * (1 - np.cos(np.pi * frac))
                allowed = partial_rad * (1 - frac) + critical_rad * frac
            else:
                allowed = critical_rad
            per_frame_max[t, :] = allowed

        dev_before = np.abs(q_human - q_demo)
        n_clamped = int(np.sum(dev_before > per_frame_max))
        max_dev_before = np.degrees(dev_before.max())

        q_human = np.clip(q_human, q_demo - per_frame_max,
                          q_demo + per_frame_max)

        # ── Human joint limit clamp (free/partial only, skip critical) ──
        # HJL evaluation limits — clip to these when blend < 0.55 so
        # orientation constraint (critical phase) is never disrupted.
        _HJL_LO_RAD = np.deg2rad(np.array([-50,   0,   0, -150,  10, 100, -166], dtype=np.float64))
        _HJL_HI_RAD = np.deg2rad(np.array([130,  98, 180,    0, 170, 250,  166], dtype=np.float64))
        n_hjl_clamped = 0
        for t in range(T):
            if approach_blend[t] < 0.55:          # free + partial only
                lo = _HJL_LO_RAD
                hi = _HJL_HI_RAD
                before = q_human[t].copy()
                q_human[t] = np.clip(q_human[t], lo, hi)
                n_hjl_clamped += int(np.any(q_human[t] != before))
        print(f"[Phase 1a] Human-limit clamp (blend<0.55): {n_hjl_clamped}/{T} frames touched")

        dev_after = np.abs(q_human - q_demo)
        max_dev_after = np.degrees(dev_after.max())
        min_allowed = np.degrees(per_frame_max.min())
        print(f"[Phase 1a] 3-tier dev clamp: "
              f"free={'unlimited' if args.dev_free_deg == 0 else str(args.dev_free_deg)+'°'}, "
              f"partial={args.dev_partial_deg}°, critical={args.dev_critical_deg}°")
        print(f"[Phase 1a] max dev {max_dev_before:.1f}° → {max_dev_after:.1f}° "
              f"({n_clamped} values clamped, min_allowed={min_allowed:.1f}°)")

    elif args.max_dev_deg > 0:
        MAX_DEV_RAD = np.deg2rad(args.max_dev_deg)
        adapt_factor = 1.0 - args.approach_dev_reduce * approach_blend
        per_frame_max = MAX_DEV_RAD * adapt_factor[:, None]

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

    # ─── Helper functions (shared by Phase 1b, Phase 2, Phase 3) ───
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
    # ══════════════════════════════════════════════════════════
    TCP_INIT_FIX_FRAMES = 6
    I3_init = np.eye(3)
    I7_init = np.eye(7)
    print(f"[Phase 1b] Fixing TCP for frames 0-{TCP_INIT_FIX_FRAMES-1} ...")
    for t in range(min(TCP_INIT_FIX_FRAMES, T)):
        qa = q_human[t].copy()
        q_humanized_target = q_human[t].copy()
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
    #  Phase 1.5 — Bidirectional EMA smoothing + TCP IK (SKIPPED by default)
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

            alpha_ema = args.smooth_alpha
            q_fwd = q_ema.copy()
            for t in range(SETTLE + 1, T):
                q_fwd[t] = alpha_ema * q_ema[t] + (1.0 - alpha_ema) * q_fwd[t - 1]
            q_bwd = q_fwd.copy()
            for t in range(T - 2, SETTLE, -1):
                q_bwd[t] = alpha_ema * q_fwd[t] + (1.0 - alpha_ema) * q_bwd[t + 1]
            q_new = (q_fwd + q_bwd) / 2.0
            q_new[:SETTLE + 1] = q_ema[:SETTLE + 1]
            q_new = np.clip(q_new, robot_lo, robot_hi)

            # TCP IK correction after EMA
            t0_ik = time.time()
            I3_ema = np.eye(3)
            I7_ema = np.eye(7)
            for t in range(SETTLE + 1, T):
                qa_t = q_new[t].copy()
                for _ in range(TCP_FIX_ITERS):
                    data.qpos[:] = 0.0
                    data.qpos[:7] = qa_t
                    mujoco.mj_fwdPosition(model, data)
                    e_p = tcp_targets[t] - data.xpos[tcp_id]
                    if np.linalg.norm(e_p) < TCP_FIX_TOL:
                        break
                    Jp = _jac_pos(tcp_id)
                    JJT = Jp @ Jp.T + 1e-5 * I3_ema
                    J_pinv = Jp.T @ np.linalg.solve(JJT, I3_ema)
                    dq_tcp = J_pinv @ e_p
                    N = I7_ema - J_pinv @ Jp
                    dq_null = N @ (q_new[t] - qa_t)
                    dq_step = dq_tcp + 0.5 * dq_null
                    dq_step = np.clip(dq_step, -0.005, 0.005)
                    qa_t = np.clip(qa_t + dq_step, robot_lo, robot_hi)
                q_new[t] = qa_t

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
    I3 = np.eye(3)
    I6 = np.eye(6)
    I7 = np.eye(7)
    phase2_tcp_err_full = np.zeros(T, dtype=np.float64)
    phase2_expanded_mask = np.zeros(T, dtype=bool)

    if use_phase2:
        print(f"[Phase 2] Delta capping: {args.max_delta_deg}°/frame "
              f"(expand to {args.max_delta_expand}° if TCP err > "
              f"{args.tcp_err_expand*1000:.1f}mm) ...")

        q_capped = q_human.copy()
        n_expanded = 0
        tcp_errs = []
        t0 = time.time()

        for t in range(SETTLE + 1, T):
            q_prev = q_capped[t - 1]

            blend_t = approach_blend[t]
            adapt_cap = MAX_DELTA_RAD + (MAX_DELTA_EXP - MAX_DELTA_RAD) * blend_t * 0.5

            delta = q_human[t] - q_prev
            max_ratio = np.max(np.abs(delta) / adapt_cap)
            if max_ratio > 1.0:
                delta = delta / max_ratio
            qa = np.clip(q_prev + delta, robot_lo, robot_hi)

            q_target = qa.copy()

            box_lo = np.maximum(q_prev - adapt_cap, robot_lo)
            box_hi = np.minimum(q_prev + adapt_cap, robot_hi)

            if use_3tier and not args.phase2_ignore_demo_bounds:
                box_lo = np.maximum(box_lo, q_demo[t] - per_frame_max[t])
                box_hi = np.minimum(box_hi, q_demo[t] + per_frame_max[t])

            ow_t = args.ori_weight * approach_blend[t]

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
                    dq_ik = dq_tcp + 0.5 * dq_null
                    dq_ik = np.clip(dq_ik, -0.003, 0.003)
                    qa = np.clip(qa + dq_ik, box_lo, box_hi)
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
                    dq_ik = dq_tcp + 0.5 * dq_null
                    dq_ik = np.clip(dq_ik, -0.003, 0.003)
                    qa = np.clip(qa + dq_ik, box_lo, box_hi)

            data.qpos[:] = 0.0
            data.qpos[:7] = qa
            mujoco.mj_fwdPosition(model, data)
            tcp_err = float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))

            if tcp_err > TCP_EXPAND:
                n_expanded += 1
                phase2_expanded_mask[t] = True
                adapt_cap_exp = np.full(7, MAX_DELTA_EXP)
                delta_exp = q_human[t] - q_prev
                max_ratio_exp = np.max(np.abs(delta_exp) / adapt_cap_exp)
                if max_ratio_exp > 1.0:
                    delta_exp = delta_exp / max_ratio_exp
                qa = np.clip(q_prev + delta_exp, robot_lo, robot_hi)
                q_target_exp = qa.copy()
                box_lo_exp = np.maximum(q_prev - MAX_DELTA_EXP, robot_lo)
                box_hi_exp = np.minimum(q_prev + MAX_DELTA_EXP, robot_hi)

                if use_3tier and not args.phase2_ignore_demo_bounds:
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
                        dq_ik = dq_tcp + 0.5 * dq_null
                    else:
                        Jp = _jac_pos(tcp_id)
                        JJT = Jp @ Jp.T + 1e-5 * I3
                        J_pinv = Jp.T @ np.linalg.solve(JJT, I3)
                        dq_tcp = J_pinv @ e_pos
                        N = I7 - J_pinv @ Jp
                        dq_null = N @ (q_target_exp - qa)
                        dq_ik = dq_tcp + 0.5 * dq_null
                    dq_ik = np.clip(dq_ik, -0.005, 0.005)
                    qa = np.clip(qa + dq_ik, box_lo_exp, box_hi_exp)

            data.qpos[:] = 0.0
            data.qpos[:7] = qa
            mujoco.mj_fwdPosition(model, data)
            tcp_err_final = float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))
            tcp_errs.append(tcp_err_final)
            phase2_tcp_err_full[t] = tcp_err_final
            q_capped[t] = qa

        q_human = q_capped
        q_phase2 = q_capped.copy()
        tcp_errs = np.array(tcp_errs)
        dq_final = np.abs(np.diff(q_human[SETTLE:], axis=0))
        print(f"[Phase 2] Done ({time.time()-t0:.1f}s)")
        print(f"[Phase 2] Expanded frames: {n_expanded}/{T}")
        print(f"[Phase 2] Max delta: {np.degrees(dq_final.max()):.2f}°")
        print(f"[Phase 2] TCP err: max={tcp_errs.max()*1000:.3f}mm "
              f"mean={tcp_errs.mean()*1000:.3f}mm")
    else:
        q_phase2 = q_human.copy()
        for t in range(SETTLE + 1, T):
            data.qpos[:] = 0.0
            data.qpos[:7] = q_human[t]
            mujoco.mj_fwdPosition(model, data)
            phase2_tcp_err_full[t] = float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))
        tcp_errs = phase2_tcp_err_full[SETTLE + 1:]
        dq_final = np.abs(np.diff(q_human[SETTLE:], axis=0))
        print("[Phase 2] SKIPPED (control_smooth does not include 'cap')")

    # ══════════════════════════════════════════════════════════
    #  Phase 3 — Jerk-minimizing smoothing
    # ══════════════════════════════════════════════════════════
    if args.smooth_jerk and use_phase3:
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
            q_gauss = q_smooth.copy()
            for j in range(7):
                seg = q_smooth[SETTLE:, j].copy()
                seg_smooth = _gaussian_smooth(seg, JERK_SIGMA)
                q_gauss[SETTLE:, j] = seg_smooth
            q_gauss[:SETTLE + 1] = q_smooth[:SETTLE + 1]
            q_gauss = np.clip(q_gauss, robot_lo, robot_hi)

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

                if use_3tier and not args.phase3_ignore_demo_bounds:
                    box_lo_t = np.maximum(box_lo_t, q_demo[t] - per_frame_max[t])
                    box_hi_t = np.minimum(box_hi_t, q_demo[t] + per_frame_max[t])

                q_target_t = qa.copy()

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
                    dq_ik = dq_tcp + 0.3 * dq_null
                    dq_ik = np.clip(dq_ik, -0.003, 0.003)
                    qa = np.clip(qa + dq_ik, box_lo_t, box_hi_t)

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
        reason = "control_smooth does not include 'smooth'" if not use_phase3 else "no --smooth_jerk"
        print(f"[Phase 3] SKIPPED ({reason})")

    # ══════════════════════════════════════════════════════════
    #  Save
    # ══════════════════════════════════════════════════════════
    save_dict = dict(
        task_name=task_name,
        demo_idx=args.demo_idx,
        joint_states_demo=q_demo,
        joint_states_projector=q_projector,
        joint_states_human=q_human,
        gripper_commands_demo=gripper_cmds,
        gripper_commands_human=gripper_cmds.copy(),
        approach_blend=approach_blend,
        raw_approach_blend=blend_debug.get("raw_blend", approach_blend),
        tcp_speed=blend_debug.get("smoothed_speed", np.zeros(T)),
        pause_blend=blend_debug.get("pause_blend", np.zeros(T)),
        # v16 extras
        env_state_blend=blend_debug.get("env_state_blend", np.zeros(T)),
        artic_blend=blend_debug.get("artic_blend", np.zeros(T)),
        obj_pos_blend=blend_debug.get("obj_pos_blend", np.zeros(T)),
        object_moved=blend_debug.get("object_moved", np.zeros(T, dtype=bool)),
        artic_changed=blend_debug.get("artic_changed", np.zeros(T, dtype=bool)),
        critical_anchor_mask=blend_debug.get("critical_anchor_mask", np.zeros(T, dtype=bool)),
        phase_detect=np.array(args.phase_detect),
        control_smooth=np.array(args.control_smooth, dtype='<U16'),
    )
    if args.save_phase_diagnostics:
        save_dict.update(
            joint_states_phase2=q_phase2,
            phase2_tcp_err=phase2_tcp_err_full,
            phase2_expanded_mask=phase2_expanded_mask,
            phase2_ignore_demo_bounds=np.array(args.phase2_ignore_demo_bounds, dtype=bool),
            phase3_ignore_demo_bounds=np.array(args.phase3_ignore_demo_bounds, dtype=bool),
        )
    np.savez(out_npz, **save_dict)

    # ─── Debug file ───
    with open(out_dbg, "w") as f:
        f.write(f"# Preprocessor v20 + Projector v{args.projector}\n")
        f.write(f"# phase_detect={','.join(args.phase_detect)}\n")
        f.write(f"# control_smooth={','.join(args.control_smooth) if args.control_smooth else 'none'}\n")
        f.write(f"# Physics-grounded: artic={args.artic_blend_value} obj_pos={args.obj_pos_blend_value} gripper=1.0\n")
        f.write(f"# Blend constrained smoothing: lambda={args.blend_curvature_lambda} "
            f"anchors={blend_debug.get('n_anchor_frames', 0)} "
            f"success={blend_debug.get('blend_solver_success', True)}\n")
        f.write(f"# w_temporal={args.w_temporal} "
                f"approach_ori_boost={args.approach_ori_boost} "
                f"approach_elbow_damp={args.approach_elbow_damp}\n")
        f.write(f"# dev_free={args.dev_free_deg}° "
                f"dev_partial={args.dev_partial_deg}° "
                f"dev_critical={args.dev_critical_deg}°\n")
        f.write(f"# max_delta={args.max_delta_deg}° "
                f"expand={args.max_delta_expand}°\n")
        f.write(f"# T={T} critical(>0.5)={n_crit} "
                f"free(<0.05)={n_free} "
                f"gripper={n_grip} artic={n_artic} obj_pos={n_objp}\n")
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
