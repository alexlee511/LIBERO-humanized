#!/usr/bin/env python3
# A_soechting_arm_video.py
"""
Visualize Soechting-predicted vs actual arm configuration as a video overlay.

For each frame, renders the simulation and overlays:
  - BLUE lines/dots (humanized) or GREEN lines/dots (demo): Actual arm
  - RED  lines/dots: Soechting-predicted arm (shoulder → predicted_elbow → wrist)

The shoulder and wrist positions are shared; only the elbow differs.

--source controls which trajectory to visualize:
  humanized : joint_states_human / joint_states_sim  (blue actual arm)
  demo      : joint_states_demo                      (green actual arm)
  both      : side-by-side video  (left=demo/green, right=humanized/blue)

Supports one, two, or more NPZs for multi-panel comparison (max 3 per row).

Usage:
  # Single NPZ, humanized trajectory (default)
  python A_soechting_arm_video.py \
    --npz /path/to/humanized.npz \
    --suite libero_10 \
    --source humanized

  # Original demo trajectory
  python A_soechting_arm_video.py \
    --npz /path/to/humanized.npz \
    --suite libero_10 \
    --source demo

  # Side-by-side comparison (single NPZ, demo vs humanized)
  python A_soechting_arm_video.py \
    --npz /path/to/humanized.npz \
    --suite libero_10 \
    --source both

  # Multi-NPZ comparison (two or more)
  python A_soechting_arm_video.py \
    --npz /path/to/original_sim.npz /path/to/humanized.npz \
    --sources demo humanized \
    --panel_labels Original Humanized \
    --suite libero_10

  # From a rollout npz (policy rollout — always uses 'humanized' mode)
  python A_soechting_arm_video.py \
    --npz /path/to/episode.npz \
    --suite libero_10
"""

import argparse, os, sys, time
import numpy as np
import cv2
import mujoco
import h5py
from concurrent.futures import ProcessPoolExecutor

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv


# ═══════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════

L_UPPER = np.sqrt(0.316**2 + 0.0825**2)   # true S->E dist: sqrt(d3^2 + a4^2) ~ 0.3266
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)   # true E->W dist: sqrt(d5^2 + a6^2) ~ 0.3928
L_TOTAL = L_UPPER + L_FORE

# Human joint limits (first 6 joints) for HJL
HUMAN_LIMITS_DEG = [
    (-50, 130), (0, 101), (0, 180), (-150, 0), (10, 170), (100, 250),
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]

# Logistic normalisation midpoints and weights
X0 = {"EEA": 0.3, "SOAx": 0.2, "SOAq": 0.34, "HJL": 0.48, "MJE": 0.0002}
WEIGHTS = {"EEA": 0.12, "SOAx": 0.12, "SOAq": 0.12, "HJL": 0.16, "MJE": 0.48}
_NO_MJE_KEYS = ["HJL", "SOAq", "SOAx", "EEA"]
_NO_MJE_SUM  = sum(WEIGHTS[k] for k in _NO_MJE_KEYS)
WEIGHTS_NO_MJE = {k: WEIGHTS[k] / _NO_MJE_SUM for k in _NO_MJE_KEYS}
METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]

# Line/dot drawing colours (BGR for OpenCV)
COLOR_ACTUAL   = (255, 100, 50)    # blue-ish  (humanized)
COLOR_DEMO     = (50,  200, 50)    # green     (original demo)
COLOR_PRED     = (50,  50,  255)   # red       (Soechting predicted)
COLOR_SHOULDER = (200, 200, 200)   # grey
COLOR_WRIST    = (200, 200, 200)   # grey


# ═══════════════════════════════════════════════════════════════════
#  Soechting helpers (same as evaluate scripts)
# ═══════════════════════════════════════════════════════════════════

def mujoco_to_medical(v):
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)

def medical_to_mujoco(v):
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)

def predict_ideal_elbow(S, W):
    """Returns (P_elb_pred, theta1, theta2, theta4) for SOAq computation."""
    v_muj = W - S
    v_med = mujoco_to_medical(v_muj)
    r_actual = np.linalg.norm(v_med)
    if r_actual < 1e-8:
        return S.copy(), 0.0, 0.0, 0.0
    r_cm = r_actual * (0.6 / L_TOTAL) * 100.0
    phi = np.arctan2(v_med[1], -v_med[2]) * 180.0 / np.pi
    chi = np.arcsin(np.clip(v_med[0] / r_actual, -1, 1)) * 180.0 / np.pi
    q_eu = -4.0 + 1.10 * r_cm + 0.90 * phi
    q_yu = 13.2 + 0.86 * chi  + 0.11 * phi
    q_eu_r, q_yu_r = np.deg2rad(q_eu), np.deg2rad(q_yu)
    lu_med = np.array([
        np.sin(q_eu_r) * np.sin(q_yu_r),
        np.sin(q_eu_r) * np.cos(q_yu_r),
        -np.cos(q_eu_r),
    ])
    lu_muj = medical_to_mujoco(lu_med)
    P = S + L_UPPER * lu_muj
    # Soechting predicted angles (for SOAq)
    lux, luy, luz = lu_muj
    theta_1 = np.arctan2(luy, lux)
    theta_2 = np.arccos(np.clip(luz, -1, 1))
    v1, v2 = P - S, W - P
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    e_x = 0.0 if n1 < 1e-8 or n2 < 1e-8 else np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))
    theta_4 = -e_x
    return P, theta_1, theta_2, theta_4


def logistic_normalize(h, x0):
    k = -5.0 / x0
    z = np.clip(-k * (np.asarray(h, dtype=np.float64) - x0), -500, 500)
    return 1.0 / (1.0 + np.exp(z))


def compute_soax(P_pred, P_act):
    return float(np.linalg.norm(P_pred - P_act) / L_UPPER)


def compute_eea(S, W, P_act, P_pred):
    ws = W - S
    if np.linalg.norm(ws) < 1e-8:
        return 0.0
    grav = np.array([0.0, 0.0, -1.0])
    n_ref  = np.cross(ws, grav)
    n_act  = np.cross(ws, P_act  - S)
    n_pred = np.cross(ws, P_pred - S)
    def _a(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return 0.0 if na < 1e-8 or nb < 1e-8 else np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))
    return abs(_a(n_ref, n_act) - _a(n_ref, n_pred))


def compute_soaq(S, P_elb_act, W, th1_pred, th2_pred, th4_pred):
    ua = P_elb_act - S; ua_norm = np.linalg.norm(ua)
    if ua_norm > 1e-8:
        ua_dir = ua / ua_norm
        geo_th1 = np.arctan2(ua_dir[1], ua_dir[0])
        geo_th2 = np.arccos(np.clip(ua_dir[2], -1, 1))
    else:
        geo_th1 = geo_th2 = 0.0
    fa = W - P_elb_act; fa_norm = np.linalg.norm(fa)
    geo_th4 = -np.arccos(np.clip(np.dot(ua, fa) / (ua_norm * fa_norm), -1, 1)) \
              if ua_norm > 1e-8 and fa_norm > 1e-8 else 0.0
    e1 = (geo_th1 - th1_pred)**2
    e2 = (geo_th2 - th2_pred)**2
    e4 = (geo_th4 - th4_pred)**2
    return (e1 + e2 + e4) / 3.0


def compute_hjl(q):
    total = 0.0
    for i in range(min(6, len(q))):
        lo, hi = HUMAN_LIMITS_RAD[i]
        total += max(0.0, lo - q[i], q[i] - hi)
    return total


def compute_mje(q_hist):
    """Third finite difference of 4 consecutive frames."""
    d3q = q_hist[3] - 3*q_hist[2] + 3*q_hist[1] - q_hist[0]
    return float(np.mean(d3q ** 2))


def compute_frame_metrics(q_t, S, P_elb_act, P_elb_pred, W, th1, th2, th4,
                          q_hist_4=None):
    """Compute all raw metrics for a single frame. Returns dict."""
    m = {}
    m["SOAx"] = compute_soax(P_elb_pred, P_elb_act)
    m["EEA"]  = compute_eea(S, W, P_elb_act, P_elb_pred)
    m["SOAq"] = compute_soaq(S, P_elb_act, W, th1, th2, th4)
    m["HJL"]  = compute_hjl(q_t)
    m["MJE"]  = compute_mje(q_hist_4) if q_hist_4 is not None else 0.0
    return m


def compute_running_unified(raw_history):
    """Compute UNIFIED and UNIFIED_noMJE from running mean of raw metrics."""
    n = len(raw_history["SOAx"])
    if n == 0:
        return 0.0, 0.0
    means = {k: np.mean(raw_history[k]) for k in METRIC_KEYS}
    norm = {k: float(logistic_normalize(means[k], X0[k])) for k in METRIC_KEYS}
    u     = sum(WEIGHTS[k] * norm[k] for k in WEIGHTS)
    u_noM = sum(WEIGHTS_NO_MJE[k] * norm[k] for k in WEIGHTS_NO_MJE)
    return u, u_noM


# ═══════════════════════════════════════════════════════════════════
#  MuJoCo helpers
# ═══════════════════════════════════════════════════════════════════

def unwrap_mujoco(sim):
    m, d = sim.model, sim.data
    if hasattr(m, "_model"): m = m._model
    if hasattr(d, "_data"):  d = d._data
    return m, d


def get_panda_arm_qpos_indices(model):
    idx = []
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}")
        idx.append(int(model.jnt_qposadr[jid]))
    return np.array(idx, dtype=np.int32)


# ═══════════════════════════════════════════════════════════════════
#  3D → 2D projection using MuJoCo camera parameters
# ═══════════════════════════════════════════════════════════════════

def project_to_pixel(point_3d, cam_pos, cam_mat, fovy_deg, img_w, img_h):
    """Project a 3D world point to 2D pixel coordinates.

    MuJoCo camera convention: camera looks along its -z axis (in camera frame),
    with x to the right and y up.

    Args:
        point_3d: (3,) world coordinates
        cam_pos: (3,) camera position in world frame
        cam_mat: (3,3) camera rotation matrix (columns are camera axes in world frame)
        fovy_deg: vertical field-of-view in degrees
        img_w, img_h: image dimensions

    Returns:
        (px, py) pixel coordinates, or None if behind camera.
    """
    # Transform to camera frame
    p_world = np.asarray(point_3d) - cam_pos
    # cam_mat columns are camera x,y,z axes in world → R^T gives world→camera
    p_cam = cam_mat.T @ p_world

    # Behind camera check
    if p_cam[2] > -1e-4:
        return None

    # Perspective projection
    fovy_rad = np.deg2rad(fovy_deg)
    f = 1.0 / np.tan(fovy_rad / 2.0)
    aspect = img_w / img_h

    # NDC (normalised device coordinates)
    x_ndc = (p_cam[0] / (-p_cam[2])) * f / aspect
    y_ndc = (p_cam[1] / (-p_cam[2])) * f

    # NDC to pixel (origin top-left after vertical flip)
    px = int((x_ndc + 1.0) / 2.0 * img_w)
    py = int((1.0 - y_ndc) / 2.0 * img_h)

    return (px, py)


def _draw_triangle(frame, center, size, color):
    """Draw a filled triangle (pointing up) centred at `center`."""
    cx, cy = center
    pts = np.array([
        [cx, cy - size],
        [cx - size, cy + size],
        [cx + size, cy + size],
    ], dtype=np.int32)
    cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)


def draw_arm_overlay(frame, shoulder_2d, elbow_actual_2d, elbow_pred_2d, wrist_2d,
                     color_actual=COLOR_ACTUAL):
    """Draw actual and predicted (red) arm segments on frame."""

    # Draw predicted arm (red) — behind actual so actual is on top
    if elbow_pred_2d is not None:
        if shoulder_2d is not None:
            cv2.line(frame, shoulder_2d, elbow_pred_2d, COLOR_PRED, 3, cv2.LINE_AA)
        if wrist_2d is not None:
            cv2.line(frame, elbow_pred_2d, wrist_2d, COLOR_PRED, 3, cv2.LINE_AA)
        cv2.circle(frame, elbow_pred_2d, 7, COLOR_PRED, -1, cv2.LINE_AA)

    # Draw actual arm
    if elbow_actual_2d is not None:
        if shoulder_2d is not None:
            cv2.line(frame, shoulder_2d, elbow_actual_2d, color_actual, 3, cv2.LINE_AA)
        if wrist_2d is not None:
            cv2.line(frame, elbow_actual_2d, wrist_2d, color_actual, 3, cv2.LINE_AA)
        cv2.circle(frame, elbow_actual_2d, 7, color_actual, -1, cv2.LINE_AA)

    # Shared points (shoulder = circle, wrist = triangle)
    if shoulder_2d is not None:
        cv2.circle(frame, shoulder_2d, 5, COLOR_SHOULDER, -1, cv2.LINE_AA)
    if wrist_2d is not None:
        _draw_triangle(frame, wrist_2d, 7, COLOR_WRIST)

    return frame


def draw_legend(frame, metrics=None, unified=None, unified_noMJE=None,
                color_actual=COLOR_ACTUAL, label_actual="Actual elbow"):
    """Draw legend + per-frame metrics at top-left."""
    y = 25
    fs = 0.40  # font scale for metrics
    cv2.circle(frame, (20, y), 6, color_actual, -1)
    cv2.putText(frame, label_actual, (32, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color_actual, 1, cv2.LINE_AA)
    y += 22
    cv2.circle(frame, (20, y), 6, COLOR_PRED, -1)
    cv2.putText(frame, "Soechting predicted", (32, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLOR_PRED, 1, cv2.LINE_AA)

    if metrics is not None:
        y += 22
        for k in ["SOAx", "EEA", "SOAq", "HJL", "MJE"]:
            if k in metrics:
                fmt = f"{k}={metrics[k]:.4f}" if k == "MJE" else f"{k}={metrics[k]:.3f}"
                cv2.putText(frame, fmt, (15, y + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
                y += 17
    if unified is not None:
        cv2.putText(frame, f"U={unified:.3f}", (15, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (180, 230, 255), 1, cv2.LINE_AA)
        y += 17
    if unified_noMJE is not None:
        cv2.putText(frame, f"U*={unified_noMJE:.3f}", (15, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (180, 230, 255), 1, cv2.LINE_AA)
    return frame


# ═══════════════════════════════════════════════════════════════════
#  Task matching helpers
# ═══════════════════════════════════════════════════════════════════

def match_task_to_benchmark(task_desc, benchmark):
    """Match rollout task description to benchmark task name."""
    names = benchmark.get_task_names()
    desc_underscored = task_desc.replace(" ", "_")
    desc_lower = desc_underscored.lower()

    for i, n in enumerate(names):
        if n == desc_underscored:
            return i, n
    for i, n in enumerate(names):
        if n.endswith("_" + desc_underscored) or n.endswith(desc_underscored):
            return i, n
    for i, n in enumerate(names):
        if n.lower().endswith(desc_lower):
            return i, n
    for i, n in enumerate(names):
        if desc_lower in n.lower():
            return i, n
    raise ValueError(f"Cannot match task '{task_desc}' to benchmark.\n"
                     f"  Available: {names}")


def infer_task_name_from_filename(hdf5_path):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[: -len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[: -len(".hdf5")]
    return base


def find_task_index(benchmark, task_name):
    names = benchmark.get_task_names()
    task_name_norm = task_name.strip()
    for i, n in enumerate(names):
        if n == task_name_norm:
            return i
    for i, n in enumerate(names):
        if n.lower() == task_name_norm.lower():
            return i
    raise ValueError(f"Task '{task_name_norm}' not found in suite.")


# ═══════════════════════════════════════════════════════════════════
#  Sim-view replay helpers (from A_libero_sim_view.py)
# ═══════════════════════════════════════════════════════════════════

def get_base_env(env):
    cur = env
    for attr in ["env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"]:
        while hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if nxt is None or nxt is cur:
                break
            cur = nxt
    return cur


def get_panda_arm_qpos_indices_sim(sim):
    model = sim.model
    idx = []
    for i in range(1, 8):
        jid = model.joint_name2id(f"robot0_joint{i}")
        idx.append(int(model.jnt_qposadr[jid]))
    return idx


def get_gripper_qpos_indices(sim):
    model = sim.model
    idx = []
    for jn in ["gripper0_finger_joint1", "gripper0_finger_joint2"]:
        jid = model.joint_name2id(jn)
        idx.append(int(model.jnt_qposadr[jid]))
    return idx


def unwrap_mj(sim):
    def raw(obj, attr):
        return getattr(obj, attr) if hasattr(obj, attr) else obj

    candidates = [sim]
    for a in ["sim", "_sim", "_mj_sim"]:
        if hasattr(sim, a):
            candidates.append(getattr(sim, a))

    for s in candidates:
        m = getattr(s, "model", None) or getattr(s, "_model", None)
        d = getattr(s, "data", None) or getattr(s, "_data", None)
        rm = m._model if m is not None and hasattr(m, "_model") else m
        rd = d._data if d is not None and hasattr(d, "_data") else d
        if rm is not None and rd is not None:
            return rm, rd
    raise RuntimeError(f"Cannot unwrap raw mujoco model/data from sim={type(sim)}")


def get_action_bounds(env):
    for obj in [env, getattr(env, "env", None),
                getattr(env, "_env", None), getattr(env, "unwrapped", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_space"):
            sp = obj.action_space
            if hasattr(sp, "low") and hasattr(sp, "high"):
                return np.array(sp.low, dtype=np.float32), np.array(sp.high, dtype=np.float32)
    for obj in [env, getattr(env, "env", None), getattr(env, "_env", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_dim"):
            dim = int(getattr(obj, "action_dim"))
            return -np.ones(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    raise AttributeError("Cannot find action bounds.")


def joints_target_to_action(sim, base_env, raw_data, arm_qpos_idx,
                            q_target_7, g_cmd, action_dim):
    """Build normalised action for JOINT_POSITION controller."""
    robot = base_env.robots[0]
    ctrl = getattr(robot, "controller", None)
    q_cur = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
    dq_des = np.array(q_target_7, dtype=np.float32) - q_cur

    if ctrl is not None and hasattr(ctrl, "output_max"):
        dq_max = np.array(ctrl.output_max, dtype=np.float32).reshape(-1)[:7]
        dq_max = np.maximum(dq_max, 1e-6)
    else:
        dq_max = np.ones(7, dtype=np.float32) * 0.05

    u = np.clip(dq_des / dq_max, -1.0, 1.0).astype(np.float32)
    action = np.zeros(action_dim, dtype=np.float32)
    action[:7] = u
    action[7] = g_cmd.item() if hasattr(g_cmd, "item") else float(g_cmd)
    return action


def dq_limits_from_joint_states(joint_states, margin=2.0):
    dq = np.abs(joint_states[1:] - joint_states[:-1]).astype(np.float32)
    dq_lim = dq.max(axis=0)
    dq_lim = np.maximum(dq_lim, 1e-4)
    return dq_lim * margin


def _compose_replay_init_state(base_env, init_state, joint_states):
    """Mirror A_libero_joint_replay --init_humanized_pose semantics.

    Keep the original demo/world state from states[0], but replace the Panda arm
    qpos with the first frame of the trajectory being replayed.
    """
    if init_state is None:
        return None

    init_st = np.array(init_state, copy=True)
    q_init = np.asarray(joint_states[0], dtype=np.float64)
    arm_qpos_idx = get_panda_arm_qpos_indices_sim(base_env.sim)

    # Flattened state layout is [time, qpos...], so qpos entries are offset by +1.
    for i, idx in enumerate(arm_qpos_idx):
        init_st[idx + 1] = q_init[i]

    return init_st


# ═══════════════════════════════════════════════════════════════════
#  Data loading / single-pass helpers
# ═══════════════════════════════════════════════════════════════════

def _load_joint_states(npz, source):
    """Load joint states array based on source.

    Returns (T, 7) float32 array.
    """
    if source == "humanized":
        if "joint_states_human" in npz:
            return npz["joint_states_human"].astype(np.float32), "joint_states_human"
        raise KeyError(f"'joint_states_human' not found in npz. Keys: {list(npz.keys())}")
    elif source == "original":
        if "joint_states_original" in npz:
            return npz["joint_states_original"].astype(np.float32), "joint_states_original"
        raise KeyError(f"'joint_states_original' not found in npz. Keys: {list(npz.keys())}")
    elif source == "demo":
        if "joint_states_demo" in npz:
            return npz["joint_states_demo"].astype(np.float32), "joint_states_demo"
        raise KeyError(f"'joint_states_demo' not found in npz. Keys: {list(npz.keys())}")
    else:
        raise ValueError(f"Unknown source: {source}")


def _load_gripper_commands(npz, source, T):
    """Load gripper commands matching the given source."""
    if source == "demo":
        gk_order = ["gripper_commands_demo", "gripper_commands", "gripper_states_sim"]
    elif source == "original":
        gk_order = ["gripper_commands_original"]
    else:  # humanized
        gk_order = ["gripper_commands_human"]

    for gk in gk_order:
        if gk in npz:
            g = npz[gk].astype(np.float32)
            if gk == "gripper_states_sim":
                return np.where(g.mean(axis=1) > 0.02, 1.0, -1.0).astype(np.float32)
            return g[:, 0] if g.ndim == 2 else g

    return np.ones(T, dtype=np.float32) * -1.0  # default open


def _process_frame_fk(raw_model, raw_data, qpos_adrs, q_t,
                      shoulder_id, elbow_id, wrist_id):
    """Set qpos, run FK, return (shoulder, elbow, wrist) 3-D positions."""
    raw_data.qpos[qpos_adrs] = q_t
    mujoco.mj_forward(raw_model, raw_data)
    S   = raw_data.xpos[shoulder_id].copy()
    E   = raw_data.xpos[elbow_id].copy()
    W   = raw_data.xpos[wrist_id].copy()
    return S, E, W


def _render_panel(env, raw_model, raw_data, cam_id, fovy,
                  S, P_elb_act, P_elb_pred, W_pos,
                  metrics, unified, unified_noMJE,
                  t, T, W_px, H_px,
                  color_actual, label_actual, panel_label=None):
    """Render one video panel: simulation frame + arm overlay + legend."""
    frame = env.sim.render(width=W_px, height=H_px, camera_name="frontview")
    frame = cv2.flip(frame, 0)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    cam_pos = raw_data.cam_xpos[cam_id].copy()
    cam_mat = raw_data.cam_xmat[cam_id].reshape(3, 3).copy()

    s_2d  = project_to_pixel(S, cam_pos, cam_mat, fovy, W_px, H_px)
    ea_2d = project_to_pixel(P_elb_act, cam_pos, cam_mat, fovy, W_px, H_px)
    ep_2d = project_to_pixel(P_elb_pred, cam_pos, cam_mat, fovy, W_px, H_px)
    w_2d  = project_to_pixel(W_pos, cam_pos, cam_mat, fovy, W_px, H_px)

    bgr = draw_arm_overlay(bgr, s_2d, ea_2d, ep_2d, w_2d, color_actual=color_actual)
    bgr = draw_legend(bgr, metrics=metrics, unified=unified, unified_noMJE=unified_noMJE,
                      color_actual=color_actual, label_actual=label_actual)

    # Frame counter
    cv2.putText(bgr, f"t={t}/{T}", (W_px - 110, H_px - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Optional panel label (for side-by-side)
    if panel_label is not None:
        cv2.putText(bgr, panel_label, (W_px // 2 - 60, H_px - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return bgr


def _render_panel_from_stored(stored_frame, raw_data, cam_id, fovy,
                              S, P_elb_act, P_elb_pred, W_pos,
                              metrics, unified, unified_noMJE,
                              t, T, W_px, H_px,
                              color_actual, label_actual, panel_label=None):
    """Like _render_panel but uses a pre-stored RGB frame instead of rendering."""
    bgr = cv2.cvtColor(stored_frame, cv2.COLOR_RGB2BGR)

    cam_pos = raw_data.cam_xpos[cam_id].copy()
    cam_mat = raw_data.cam_xmat[cam_id].reshape(3, 3).copy()

    s_2d  = project_to_pixel(S, cam_pos, cam_mat, fovy, W_px, H_px)
    ea_2d = project_to_pixel(P_elb_act, cam_pos, cam_mat, fovy, W_px, H_px)
    ep_2d = project_to_pixel(P_elb_pred, cam_pos, cam_mat, fovy, W_px, H_px)
    w_2d  = project_to_pixel(W_pos, cam_pos, cam_mat, fovy, W_px, H_px)

    bgr = draw_arm_overlay(bgr, s_2d, ea_2d, ep_2d, w_2d, color_actual=color_actual)
    bgr = draw_legend(bgr, metrics=metrics, unified=unified, unified_noMJE=unified_noMJE,
                      color_actual=color_actual, label_actual=label_actual)

    cv2.putText(bgr, f"t={t}/{T}", (W_px - 110, H_px - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if panel_label is not None:
        cv2.putText(bgr, panel_label, (W_px // 2 - 60, H_px - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


def _setup_replay(env, base_env, joint_states, init_state):
    """Configure PD controller limits for replay mode. Returns action_dim."""
    low, high = get_action_bounds(env)
    action_dim = low.shape[0]
    dq_lim = dq_limits_from_joint_states(joint_states, margin=50.0)
    robot = base_env.robots[0]
    ctrl = robot.controller
    ctrl.output_max = np.array(dq_lim, dtype=np.float32)
    ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
    ctrl.output_max[3] *= 2.0
    ctrl.output_min[3] *= 2.0
    replay_init_state = _compose_replay_init_state(base_env, init_state, joint_states)
    if replay_init_state is not None:
        env.set_init_state(replay_init_state)
    return action_dim


def _run_single_pass(env, raw_model, raw_data, cam_id, fovy,
                     joint_states, gripper_commands,
                     shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
                     W, H, mode, base_env=None, action_dim=None,
                     color_actual=COLOR_ACTUAL, label_actual="Actual elbow",
                     panel_label=None, label=""):
    """Run one full pass (replay or FK) and return list of BGR frames + final metrics.

    Returns:
        frames: list of BGR numpy arrays (H, W, 3)
        avg_unified: float
        avg_unified_noMJE: float
        task_success: bool (True if env reported done during replay)
    """
    T = joint_states.shape[0]
    sim = base_env.sim if base_env else None
    frames = []
    raw_history = {k: [] for k in METRIC_KEYS}
    task_success = False

    for t in range(T):
        q_t = joint_states[t]

        if mode == "replay":
            g_cmd = gripper_commands[t]
            action = joints_target_to_action(
                sim=sim, base_env=base_env, raw_data=raw_data,
                arm_qpos_idx=arm_qpos_idx, q_target_7=q_t,
                g_cmd=g_cmd, action_dim=action_dim,
            )
            obs, rew, done, info = env.step(action)
            if done and not task_success:
                task_success = True
            mujoco.mj_forward(raw_model, raw_data)
            S         = raw_data.xpos[shoulder_id].copy()
            P_elb_act = raw_data.xpos[elbow_id].copy()
            W_pos     = raw_data.xpos[wrist_id].copy()
        else:
            S, P_elb_act, W_pos = _process_frame_fk(
                raw_model, raw_data, qpos_adrs, q_t,
                shoulder_id, elbow_id, wrist_id)

        P_elb_pred, th1, th2, th4 = predict_ideal_elbow(S, W_pos)

        # Build 4-frame history for MJE
        q_hist_4 = joint_states[t-3:t+1] if t >= 3 else None

        m = compute_frame_metrics(q_t, S, P_elb_act, P_elb_pred, W_pos,
                                  th1, th2, th4, q_hist_4)
        for k in METRIC_KEYS:
            raw_history[k].append(m[k])

        u, u_noM = compute_running_unified(raw_history)

        bgr = _render_panel(
            env, raw_model, raw_data, cam_id, fovy,
            S, P_elb_act, P_elb_pred, W_pos,
            m, u, u_noM,
            t, T, W, H,
            color_actual, label_actual, panel_label)

        frames.append(bgr)

        if t % 50 == 0:
            print(f"  [{label}] t={t}/{T}  SOAx={m['SOAx']:.4f}  U={u:.3f}  U*={u_noM:.3f}")

    u_final, u_noM_final = compute_running_unified(raw_history)
    return frames, u_final, u_noM_final, task_success


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Generate video with Soechting arm overlay "
                    "(RED = predicted elbow, BLUE/GREEN = actual elbow).\n"
                    "Supports 1, 2, or more NPZs for multi-panel comparison.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--npz", nargs="+", default=None,
                    help="Path(s) to .npz file(s). One for single/both mode, "
                         "two or more for multi-panel comparison. "
                         "Not required when --find_demo is used.")
    ap.add_argument("--hdf5", nargs="*", default=None,
                    help="Original HDF5 demo(s) (for env init state). "
                         "One per NPZ, or a single one shared by all.")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task", default=None,
                    help="Override task name (full benchmark name).")
    ap.add_argument("--source", choices=["humanized", "demo", "both"],
                    default="humanized",
                    help="Which trajectory to visualise (single-NPZ mode). "
                         "'humanized' = joint_states_human/sim (BLUE), "
                         "'demo' = joint_states_demo (GREEN), "
                         "'both' = side-by-side from single NPZ.")
    ap.add_argument("--sources", nargs="+", default=None,
                    help="Per-NPZ source override for multi-NPZ mode "
                         "(humanized/demo). One per NPZ, or omit to auto-detect.")
    ap.add_argument("--panel_labels", nargs="+", default=None,
                    help="Labels for each panel in multi-NPZ mode.")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--out_video", default="soechting_arm.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--max_cols", type=int, default=3,
                    help="Maximum panels per row in multi-panel mode (default: 3).")
    ap.add_argument("--mode", choices=["replay", "fk_only"], default="replay",
                    help="'replay' = step through env with PD controller (accurate physics), "
                         "'fk_only' = just set qpos and render (fast, no physics).")

    # ── find_demo integration args ──
    ap.add_argument("--find_demo", action="store_true",
                    help="Use A_find_demo.py to auto-select demo and NPZ paths.")
    ap.add_argument("--success", nargs="+", default=None,
                    help="[find_demo] Versions that MUST succeed "
                         "(orig, pure_ik, liu_ik, hrr_ik, ours).")
    ap.add_argument("--fail", nargs="+", default=None,
                    help="[find_demo] Versions that MUST fail.")
    ap.add_argument("--gap1", nargs=2, metavar=("HIGHER", "LOWER"), default=None,
                    help="[find_demo] Primary HL gap: maximize HIGHER - LOWER.")
    ap.add_argument("--gap2", nargs=2, metavar=("HIGHER", "LOWER"), default=None,
                    help="[find_demo] Secondary HL gap (tiebreaker).")
    ap.add_argument("--gap3", nargs=2, metavar=("HIGHER", "LOWER"), default=None,
                    help="[find_demo] Tertiary HL gap (tiebreaker).")
    ap.add_argument("--gap4", nargs=2, metavar=("HIGHER", "LOWER"), default=None,
                    help="[find_demo] Quaternary HL gap (tiebreaker).")
    ap.add_argument("--include_task", nargs="+", default=None,
                    help="[find_demo] Only search these tasks. Accepts task short names (e.g. KS6) or full task names.")
    ap.add_argument("--exclude_task", nargs="+", default=None,
                    help="[find_demo] Task short names to exclude.")
    ap.add_argument("--num_demos", type=int, default=50,
                    help="[find_demo] Demos per task to scan (default: 50).")
    ap.add_argument("--versions", nargs="+", default=None,
                    help="[find_demo] Which versions to render (default: all referenced).")
    ap.add_argument("--out_dir", default=None,
                    help="Output directory for individual panel videos.")
    ap.add_argument("--max_retries", type=int, default=10,
                    help="Max retries for success/fail verification during replay (default: 10).")
    ap.add_argument("--no_verify", action="store_true",
                    help="Skip success/fail verification during replay.")
    ap.add_argument("--no_parallel", action="store_true",
                    help="Disable parallel panel rendering (render sequentially).")

    args = ap.parse_args()

    W, H = args.width, args.height

    # ── Route ──
    if args.find_demo:
        _main_find_demo(args, W, H)
    elif args.npz is None:
        ap.error("--npz is required unless --find_demo is used.")
    elif len(args.npz) > 1:
        _main_multi(args, W, H)
    elif args.source == "both":
        _main_single_both(args, W, H)
    else:
        _main_single(args, W, H)


def _auto_detect_source(npz):
    """Auto-detect source from NPZ keys."""
    if "joint_states_original" in npz or "gripper_commands_original" in npz:
        return "original"
    if "joint_states_human" in npz or "joint_states_sim" in npz:
        return "humanized"
    return "demo"


def _resolve_task_name(npz, args, benchmark=None):
    """Resolve task name from NPZ metadata / args."""
    if args.task:
        return args.task

    B = benchmark or get_benchmark(args.suite)()

    if "task_description" in npz:
        td = npz["task_description"]
        task_desc = td.item() if hasattr(td, "item") else str(td)
        _, task_name = match_task_to_benchmark(task_desc, B)
        return task_name
    elif "task_name" in npz:
        tn = npz["task_name"]
        task_name_raw = tn.item() if hasattr(tn, "item") else str(tn)
        names = B.get_task_names()
        if task_name_raw in names:
            return task_name_raw
        td = task_name_raw.replace("_", " ")
        _, task_name = match_task_to_benchmark(td, B)
        return task_name
    elif args.hdf5:
        hdf5_path = args.hdf5[0] if isinstance(args.hdf5, list) else args.hdf5
        return infer_task_name_from_filename(hdf5_path)
    else:
        raise ValueError("Cannot determine task name. Provide --task or ensure npz has task_description.")


def _build_render_env(task_name, args):
    """Build OffScreenRenderEnv for rendering."""
    B = get_benchmark(args.suite)()
    task_idx = find_task_index(B, task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        gripper_types="default",
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        control_freq=args.control_freq,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        use_camera_obs=False,
    )
    return env


def _init_env(env, init_state):
    """Reset env and set init state. Returns (base_env, raw_model, raw_data, ids)."""
    env.reset()
    if init_state is not None:
        env.set_init_state(init_state)

    base_env = get_base_env(env)
    sim = base_env.sim
    raw_model, raw_data = unwrap_mj(sim)

    shoulder_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
    arm_qpos_idx = get_panda_arm_qpos_indices_sim(sim)
    qpos_adrs = np.array(arm_qpos_idx, dtype=np.int32)

    cam_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
    fovy = raw_model.cam_fovy[cam_id]

    return (base_env, raw_model, raw_data,
            shoulder_id, elbow_id, wrist_id, arm_qpos_idx, qpos_adrs,
            cam_id, fovy)


def _load_init_state(hdf5_path, demo_idx):
    """Load initial state from HDF5."""
    if hdf5_path is None:
        return None
    f_hdf5 = h5py.File(hdf5_path, "r")
    d_hdf5 = f_hdf5["data"][f"demo_{demo_idx}"]
    init_state = np.array(d_hdf5["states"])[0] if "states" in d_hdf5 else None
    f_hdf5.close()
    return init_state


_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _find_hdf5_for_task(task_full, suite):
    """Auto-discover HDF5 demo file for a task."""
    workspace_root = os.path.dirname(_SCRIPTS_DIR)
    hdf5_path = os.path.join(workspace_root, "libero", "datasets", suite,
                             f"{task_full}_demo.hdf5")
    if os.path.isfile(hdf5_path):
        return hdf5_path
    return None


# ── Single NPZ, single source ──────────────────────────────────

def _main_single(args, W, H):
    """Original single-source mode (humanized or demo)."""
    print(f"[soechting_arm] Loading {args.npz[0]}")
    npz = np.load(args.npz[0], allow_pickle=True)

    joint_states, jk = _load_joint_states(npz, args.source)
    T = joint_states.shape[0]
    gripper_commands = _load_gripper_commands(npz, args.source, T)
    print(f"[soechting_arm] Loaded {jk} ({joint_states.shape}), T={T}")

    task_name = _resolve_task_name(npz, args)
    print(f"[soechting_arm] Task: {task_name}")

    hdf5_path = args.hdf5[0] if args.hdf5 else None
    init_state = _load_init_state(hdf5_path, args.demo_idx)

    env = _build_render_env(task_name, args)
    env.reset()
    if init_state is not None:
        env.set_init_state(init_state)
        print("[soechting_arm] Set init_state from HDF5")

    base_env = get_base_env(env)
    sim = base_env.sim
    raw_model, raw_data = unwrap_mj(sim)
    shoulder_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
    arm_qpos_idx = get_panda_arm_qpos_indices_sim(sim)
    qpos_adrs = np.array(arm_qpos_idx, dtype=np.int32)
    cam_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
    fovy = raw_model.cam_fovy[cam_id]

    color_actual = COLOR_DEMO if args.source == "demo" else COLOR_ACTUAL
    label_actual = "Demo elbow" if args.source == "demo" else "Actual elbow"

    if args.mode == "replay":
        action_dim = _setup_replay(env, base_env, joint_states, init_state)
    else:
        action_dim = None

    # Video writer
    video_path = args.out_video if args.out_video.endswith(".mp4") else f"{args.out_video}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(video_path, fourcc, args.control_freq, (W, H))

    frames, u_final, u_noM_final, _ = _run_single_pass(
        env, raw_model, raw_data, cam_id, fovy,
        joint_states, gripper_commands,
        shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
        W, H, args.mode, base_env=base_env, action_dim=action_dim,
        color_actual=color_actual, label_actual=label_actual,
        label=args.source)

    for bgr in frames:
        video.write(bgr)

    video.release()
    env.close()
    fsize = os.path.getsize(video_path) / 1e6
    print(f"[soechting_arm] Final: UNIFIED={u_final:.4f}  UNIFIED*={u_noM_final:.4f}")
    print(f"[soechting_arm] Video saved: {video_path} ({fsize:.1f} MB, {W}x{H})")


# ── Single NPZ, source=both ────────────────────────────────────

def _main_single_both(args, W, H):
    """Original 'both' mode: side-by-side demo vs humanized from single NPZ."""
    print(f"[soechting_arm] Loading {args.npz[0]}")
    npz = np.load(args.npz[0], allow_pickle=True)

    js_human, hk = _load_joint_states(npz, "humanized")
    js_demo,  dk = _load_joint_states(npz, "demo")
    T = min(js_human.shape[0], js_demo.shape[0])
    js_human = js_human[:T]
    js_demo  = js_demo[:T]
    gc_human = _load_gripper_commands(npz, "humanized", T)
    gc_demo  = _load_gripper_commands(npz, "demo", T)
    print(f"[soechting_arm] Loaded {hk} + {dk}, T={T}")

    task_name = _resolve_task_name(npz, args)
    print(f"[soechting_arm] Task: {task_name}")

    hdf5_path = args.hdf5[0] if args.hdf5 else None
    init_state = _load_init_state(hdf5_path, args.demo_idx)

    env = _build_render_env(task_name, args)
    env.reset()
    if init_state is not None:
        env.set_init_state(init_state)

    base_env = get_base_env(env)
    sim = base_env.sim
    raw_model, raw_data = unwrap_mj(sim)
    shoulder_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
    arm_qpos_idx = get_panda_arm_qpos_indices_sim(sim)
    qpos_adrs = np.array(arm_qpos_idx, dtype=np.int32)
    cam_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_CAMERA, "frontview")
    fovy = raw_model.cam_fovy[cam_id]

    # Video writer (2 panels side-by-side)
    video_path = args.out_video if args.out_video.endswith(".mp4") else f"{args.out_video}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(video_path, fourcc, args.control_freq, (W * 2, H))

    # Pass 1: demo
    print(f"[soechting_arm] ── Pass 1/2: DEMO ({args.mode}) ──")
    if args.mode == "replay":
        action_dim = _setup_replay(env, base_env, js_demo, init_state)
    else:
        action_dim = None

    frames_demo, u_demo, u_noM_demo, _ = _run_single_pass(
        env, raw_model, raw_data, cam_id, fovy,
        js_demo, gc_demo,
        shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
        W, H, args.mode, base_env=base_env, action_dim=action_dim,
        color_actual=COLOR_DEMO, label_actual="Demo elbow",
        panel_label="DEMO", label="demo")

    # Reset for pass 2
    print(f"[soechting_arm] ── Pass 2/2: HUMANIZED ({args.mode}) ──")
    env.reset()
    if init_state is not None:
        env.set_init_state(init_state)
    base_env = get_base_env(env)
    sim = base_env.sim
    raw_model, raw_data = unwrap_mj(sim)

    if args.mode == "replay":
        action_dim = _setup_replay(env, base_env, js_human, init_state)
    else:
        action_dim = None

    frames_human, u_human, u_noM_human, _ = _run_single_pass(
        env, raw_model, raw_data, cam_id, fovy,
        js_human, gc_human,
        shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
        W, H, args.mode, base_env=base_env, action_dim=action_dim,
        color_actual=COLOR_ACTUAL, label_actual="Actual elbow",
        panel_label="HUMANIZED", label="humanized")

    # Combine side-by-side
    T_min = min(len(frames_demo), len(frames_human))
    for t in range(T_min):
        combined = np.hstack([frames_demo[t], frames_human[t]])
        video.write(combined)

    video.release()
    env.close()
    fsize = os.path.getsize(video_path) / 1e6
    print(f"[soechting_arm] Final: DEMO U={u_demo:.4f}  HUMAN U={u_human:.4f}")
    print(f"[soechting_arm] Video saved: {video_path} ({fsize:.1f} MB, {W*2}x{H})")


# ── Multi-NPZ comparison ───────────────────────────────────────

# Extra colours for multi-panel mode
PANEL_COLORS = [
    (50, 200, 50),    # green
    (255, 100, 50),   # blue
    (50, 200, 200),   # yellow
    (200, 50, 200),   # magenta
    (200, 150, 50),   # teal
    (50, 50, 255),    # red
]


def _main_multi(args, W, H):
    """Multi-NPZ comparison: render each NPZ as a panel, combine into grid."""
    n_panels = len(args.npz)
    max_cols = min(args.max_cols, n_panels)
    n_rows = (n_panels + max_cols - 1) // max_cols
    n_cols = min(n_panels, max_cols)

    # Resolve sources per NPZ
    if args.sources:
        if len(args.sources) == 1:
            sources = args.sources * n_panels
        elif len(args.sources) != n_panels:
            print(f"[ERROR] --sources count ({len(args.sources)}) must match --npz count ({n_panels})")
            sys.exit(1)
        else:
            sources = args.sources
    else:
        sources = [None] * n_panels  # auto-detect

    # Resolve labels
    if args.panel_labels:
        if len(args.panel_labels) != n_panels:
            print(f"[ERROR] --panel_labels count ({len(args.panel_labels)}) must match --npz count ({n_panels})")
            sys.exit(1)
        labels = args.panel_labels
    else:
        labels = [os.path.basename(p).replace(".npz", "") for p in args.npz]

    # Resolve HDF5 paths
    hdf5_paths = [None] * n_panels
    if args.hdf5:
        if len(args.hdf5) == 1:
            hdf5_paths = args.hdf5 * n_panels
        elif len(args.hdf5) == n_panels:
            hdf5_paths = args.hdf5

    # Load all NPZs and determine common task
    npz_data = []
    task_name = None
    for i, npz_path in enumerate(args.npz):
        print(f"[soechting_arm] Loading [{i+1}/{n_panels}] {npz_path}")
        npz = np.load(npz_path, allow_pickle=True)

        src = sources[i] or _auto_detect_source(npz)
        sources[i] = src

        js, jk = _load_joint_states(npz, src)
        gc = _load_gripper_commands(npz, src, js.shape[0])

        # Resolve task name from first NPZ
        if task_name is None:
            task_name = _resolve_task_name(npz, args)

        print(f"  source={src}, key={jk}, T={js.shape[0]}")
        npz_data.append({"npz": npz, "js": js, "gc": gc, "source": src,
                         "label": labels[i], "hdf5": hdf5_paths[i]})

    # Truncate to common length
    T = min(d["js"].shape[0] for d in npz_data)
    for d in npz_data:
        d["js"] = d["js"][:T]
        d["gc"] = d["gc"][:T]

    print(f"[soechting_arm] Task: {task_name}")
    print(f"[soechting_arm] {n_panels} panels, {n_cols}x{n_rows} grid, T={T}")

    # Build env
    env = _build_render_env(task_name, args)

    # Video writer
    video_path = args.out_video if args.out_video.endswith(".mp4") else f"{args.out_video}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vid_W = W * n_cols
    vid_H = H * n_rows
    video = cv2.VideoWriter(video_path, fourcc, args.control_freq, (vid_W, vid_H))

    # Render each panel
    all_frames = []  # list of (list of BGR frames)
    all_unified = []

    for pi, d in enumerate(npz_data):
        print(f"\n[soechting_arm] ── Pass {pi+1}/{n_panels}: {d['label']} ({d['source']}, {args.mode}) ──")

        init_state = _load_init_state(d["hdf5"], args.demo_idx)
        (base_env, raw_model, raw_data,
         shoulder_id, elbow_id, wrist_id, arm_qpos_idx, qpos_adrs,
         cam_id, fovy) = _init_env(env, init_state)

        if args.mode == "replay":
            action_dim = _setup_replay(env, base_env, d["js"], init_state)
        else:
            action_dim = None

        label_elbow = "Actual elbow"

        frames, u_final, u_noM_final, panel_success = _run_single_pass(
            env, raw_model, raw_data, cam_id, fovy,
            d["js"], d["gc"],
            shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
            W, H, args.mode, base_env=base_env, action_dim=action_dim,
            color_actual=COLOR_ACTUAL, label_actual=label_elbow,
            panel_label=d["label"], label=d["label"])

        all_frames.append(frames)
        all_unified.append((d["label"], u_final, u_noM_final, panel_success))
        print(f"  → U={u_final:.4f}  U*={u_noM_final:.4f}")

    # Combine into grid
    print(f"\n[soechting_arm] Combining {T} frames into {n_cols}x{n_rows} grid …")
    blank = np.zeros((H, W, 3), dtype=np.uint8)
    for t in range(T):
        rows = []
        for r in range(n_rows):
            row_panels = []
            for c in range(n_cols):
                idx = r * n_cols + c
                if idx < n_panels and t < len(all_frames[idx]):
                    row_panels.append(all_frames[idx][t])
                else:
                    row_panels.append(blank)
            rows.append(np.hstack(row_panels))
        combined = np.vstack(rows)
        video.write(combined)

    video.release()
    env.close()
    fsize = os.path.getsize(video_path) / 1e6

    print(f"\n[soechting_arm] Results:")
    for label, u, u_nm, succ in all_unified:
        succ_str = "SUCCESS" if succ else "FAIL"
        print(f"  {label}: UNIFIED={u:.4f}  UNIFIED*={u_nm:.4f}  {succ_str}")
    print(f"[soechting_arm] Video saved: {video_path} ({fsize:.1f} MB, {vid_W}x{vid_H})")


# ═══════════════════════════════════════════════════════════════════
#  Parallel panel rendering + find_demo integration
# ═══════════════════════════════════════════════════════════════════

def _render_panel_to_file(task_dict):
    """Render a single panel video to file.  Creates its own env.

    Used by _main_find_demo for parallel (or sequential) rendering.

    Args:
        task_dict: dict with keys:
            npz_path, hdf5_path, source, label, version_key,
            task_name, suite, control_freq, width, height, mode,
            color (list/tuple BGR), out_path, demo_idx,
            expect_success (bool or None), max_retries (int)

    Returns:
        dict with success, unified, unified_noMJE, task_success, out_path,
        label, version_key.
    """
    npz_path      = task_dict['npz_path']
    hdf5_path     = task_dict['hdf5_path']
    source        = task_dict['source']
    label         = task_dict['label']
    version_key   = task_dict['version_key']
    task_name     = task_dict['task_name']
    suite         = task_dict['suite']
    control_freq  = task_dict['control_freq']
    W             = task_dict['width']
    H             = task_dict['height']
    mode          = task_dict['mode']
    color         = tuple(task_dict['color'])
    out_path      = task_dict['out_path']
    demo_idx      = task_dict['demo_idx']
    expect_success = task_dict.get('expect_success')   # True / False / None
    max_retries    = task_dict.get('max_retries', 10)

    # Load trajectory data (outside retry loop — constant across attempts)
    npz = np.load(npz_path, allow_pickle=True)
    joint_states, jk = _load_joint_states(npz, source)
    T = joint_states.shape[0]
    gripper_commands = _load_gripper_commands(npz, source, T)
    init_state = _load_init_state(hdf5_path, demo_idx)
    label_elbow = f"{label} elbow" if label else "Actual elbow"

    # Minimal args object for _build_render_env
    class _A:
        pass
    a = _A()
    a.suite = suite
    a.control_freq = control_freq

    last_task_success = False

    for attempt in range(max_retries):
        env = _build_render_env(task_name, a)
        (base_env, raw_model, raw_data,
         shoulder_id, elbow_id, wrist_id, arm_qpos_idx, qpos_adrs,
         cam_id, fovy) = _init_env(env, init_state)

        if mode == "replay":
            action_dim = _setup_replay(env, base_env, joint_states, init_state)
        else:
            action_dim = None

        frames, u_final, u_noM_final, task_success = _run_single_pass(
            env, raw_model, raw_data, cam_id, fovy,
            joint_states, gripper_commands,
            shoulder_id, elbow_id, wrist_id, qpos_adrs, arm_qpos_idx,
            W, H, mode, base_env=base_env, action_dim=action_dim,
            color_actual=color, label_actual=label_elbow,
            panel_label=label, label=label)

        env.close()
        last_task_success = task_success

        # Verify success / fail expectation
        if expect_success is not None:
            if expect_success and not task_success:
                print(f"  [{label}] attempt {attempt+1}/{max_retries}: "
                      f"expected SUCCESS but got FAIL, retrying …")
                continue
            elif not expect_success and task_success:
                print(f"  [{label}] attempt {attempt+1}/{max_retries}: "
                      f"expected FAIL but got SUCCESS, retrying …")
                continue

        # Passed (or no verification) → write video
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video = cv2.VideoWriter(out_path, fourcc, control_freq, (W, H))
        for bgr in frames:
            video.write(bgr)
        video.release()

        succ_str = "SUCCESS" if task_success else "FAIL"
        print(f"  [{label}] Done (attempt {attempt+1}): "
              f"U={u_final:.4f}  U*={u_noM_final:.4f}  {succ_str} → "
              f"{os.path.basename(out_path)}")

        return {
            'success': True,
            'unified': u_final,
            'unified_noMJE': u_noM_final,
            'task_success': task_success,
            'out_path': out_path,
            'label': label,
            'version_key': version_key,
        }

    # Exhausted retries
    print(f"  [{label}] GAVE UP after {max_retries} attempts")
    return {
        'success': False,
        'unified': 0.0,
        'unified_noMJE': 0.0,
        'task_success': last_task_success,
        'out_path': None,
        'label': label,
        'version_key': version_key,
    }


def _combine_videos_to_grid(panel_results, output_path, W, H, max_cols, fps):
    """Read individual panel video files and combine into a single grid video."""
    valid = [r for r in panel_results if r['success'] and r.get('out_path')]
    if not valid:
        print("[soechting_arm] No successful panels to combine.")
        return

    n_panels = len(valid)
    n_cols = min(max_cols, n_panels)
    n_rows = (n_panels + n_cols - 1) // n_cols

    caps = [cv2.VideoCapture(r['out_path']) for r in valid]
    frame_counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
    T = min(frame_counts) if frame_counts else 0

    vid_W, vid_H = W * n_cols, H * n_rows
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(output_path, fourcc, fps, (vid_W, vid_H))

    blank = np.zeros((H, W, 3), dtype=np.uint8)

    for t in range(T):
        pf = []
        for cap in caps:
            ret, frame = cap.read()
            pf.append(frame if ret else blank)

        rows = []
        for r in range(n_rows):
            row_panels = []
            for c in range(n_cols):
                idx = r * n_cols + c
                row_panels.append(pf[idx] if idx < n_panels else blank)
            rows.append(np.hstack(row_panels))
        video.write(np.vstack(rows))

    video.release()
    for cap in caps:
        cap.release()

    fsize = os.path.getsize(output_path) / 1e6
    print(f"\n[soechting_arm] Grid video: {output_path} "
          f"({fsize:.1f} MB, {vid_W}x{vid_H})")


# ── find_demo mode ──────────────────────────────────────────────

def _main_find_demo(args, W, H):
    """A_find_demo integration: auto-select demo, render panels (parallel), combine."""
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    from A_find_demo import (find_demos, VERSION_REGISTRY as VR,
                             VERSION_KEYS)

    # ── Build fake args for find_demos ──
    class _FA:
        pass
    fa = _FA()
    fa.suite         = args.suite
    fa.num_demos     = args.num_demos
    fa.versions      = args.versions
    fa.success       = args.success
    fa.fail          = args.fail
    fa.gap1          = args.gap1
    fa.gap2          = args.gap2
    fa.gap3          = args.gap3
    fa.gap4          = args.gap4
    fa.include_task  = args.include_task
    fa.exclude_task  = args.exclude_task
    fa.dir_overrides = None

    print("[soechting_arm] Searching for demo via A_find_demo …")
    candidates = find_demos(fa)
    if not candidates:
        print("[soechting_arm] No demos match criteria.")
        sys.exit(1)

    # ── Try candidates until one renders successfully ──
    for ci, best in enumerate(candidates):
        task_short = best["task_short"]
        task_full  = best["task_full"]
        demo_idx   = best["demo_idx"]

        print(f"\n[soechting_arm] Candidate {ci+1}/{len(candidates)}: "
              f"{task_short} demo_{demo_idx:02d}")
        print(f"  task: {task_full}")

        # Decide which versions to render
        if args.versions:
            versions = args.versions
        else:
            versions = sorted(best["npz_paths"].keys())

        for vk in versions:
            npz_p = best["npz_paths"].get(vk, "N/A")
            score = best["scores"].get(vk)
            succ  = "OK" if best["success"].get(vk) else "FAIL"
            s_str = f"HL={score:.4f}" if score is not None else "HL=N/A"
            print(f"  {VR[vk]['label']:15s}: {succ}  {s_str}  {npz_p}")

        # ── Output directory ──
        if args.out_dir:
            out_dir = args.out_dir
        else:
            out_dir = f"{task_short}_demo{demo_idx:02d}_soechting_arm"
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[soechting_arm] Output dir: {out_dir}")

        # ── Determine expected success / fail per version ──
        expect_map = {}
        if not args.no_verify:
            if args.success:
                for vk in args.success:
                    expect_map[vk] = True
            if args.fail:
                for vk in args.fail:
                    expect_map[vk] = False

        # ── HDF5 for init state ──
        hdf5_path = args.hdf5[0] if args.hdf5 else None
        if hdf5_path is None:
            hdf5_path = _find_hdf5_for_task(task_full, args.suite)
        if hdf5_path:
            print(f"[soechting_arm] HDF5: {hdf5_path}")
        else:
            print("[soechting_arm] [WARN] No HDF5 found — using env default init state")

        # ── Build panel tasks ──
        panel_tasks = []
        for pi, vk in enumerate(versions):
            npz_path = best["npz_paths"].get(vk)
            if npz_path is None:
                print(f"  [WARN] No NPZ for {vk}, skipping.")
                continue

            label = VR[vk]["label"]
            safe_label = label.replace(" ", "_").replace("(", "").replace(")", "")
            out_path = os.path.join(out_dir, f"{safe_label}_soechting_arm.mp4")

            # Auto-detect source from NPZ contents
            _npz = np.load(npz_path, allow_pickle=True)
            source = _auto_detect_source(_npz)

            panel_tasks.append({
                'npz_path':       npz_path,
                'hdf5_path':      hdf5_path,
                'source':         source,
                'label':          label,
                'version_key':    vk,
                'task_name':      task_full,
                'suite':          args.suite,
                'control_freq':   args.control_freq,
                'width':          W,
                'height':         H,
                'mode':           args.mode,
                'color':          list(COLOR_ACTUAL),
                'out_path':       out_path,
                'demo_idx':       demo_idx,
                'expect_success': expect_map.get(vk),
                'max_retries':    args.max_retries,
            })

        if not panel_tasks:
            print("[soechting_arm] No panels to render, trying next candidate …")
            continue

        n = len(panel_tasks)
        print(f"\n[soechting_arm] Rendering {n} panels ({args.mode}) …")

        if args.no_parallel or n == 1:
            results = [_render_panel_to_file(t) for t in panel_tasks]
        else:
            with ProcessPoolExecutor(max_workers=n) as pool:
                results = list(pool.map(_render_panel_to_file, panel_tasks))

        # ── Check if any panel with verification requirement failed ──
        any_skipped = any(not r['success'] for r in results)

        # ── Summary ──
        print(f"\n[soechting_arm] Panel results:")
        for r in results:
            if r['success']:
                ss = "SUCCESS" if r['task_success'] else "FAIL"
                print(f"  {r['label']:15s}: U={r['unified']:.4f}  "
                      f"U*={r['unified_noMJE']:.4f}  {ss}  "
                      f"{os.path.basename(r['out_path'])}")
            else:
                print(f"  {r['label']:15s}: SKIPPED (verification failed)")

        if any_skipped and not args.no_verify:
            print(f"\n[soechting_arm] Some panels failed verification — "
                  f"trying next candidate …")
            continue

        # ── Combine into grid ──
        successful = [r for r in results if r['success']]
        if successful:
            if args.out_video != "soechting_arm.mp4":
                grid_path = args.out_video
            else:
                grid_path = os.path.join(
                    out_dir, f"{task_short}_demo{demo_idx:02d}_panel.mp4")
            if not grid_path.endswith(".mp4"):
                grid_path += ".mp4"
            _combine_videos_to_grid(
                successful, grid_path, W, H, args.max_cols, args.control_freq)
        return

    # All candidates exhausted
    print("\n[soechting_arm] All candidates exhausted — "
          "no demo could be fully verified. "
          "Consider using --no_verify.")


if __name__ == "__main__":
    main()
