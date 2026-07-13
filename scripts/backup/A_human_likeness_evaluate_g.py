# A_human_likeness_evaluate.py
"""
Evaluate 5 human-likeness metrics (HJL, MJE, SOAq, SOAx, EEA) on a Panda
arm trajectory, compute a unified score, and output CSV / TXT / plots.

Automatically evaluates BOTH joint_states_demo and joint_states_human from
the NPZ, saves per-key results to eval_demo/ and eval_human/ sub-folders,
and produces combined comparison plots in the root output directory.

Usage:
    python A_human_likeness_evaluate.py \
        --npz humanized_demo/KITCHEN_SCENE3_..._humanized.npz \
        --suite libero_10 \
        --out_dir eval_results
"""

import argparse
import os
import csv
import numpy as np
import mujoco

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ═══════════════════════════════════════════════════════════════
#  Physical constants
# ═══════════════════════════════════════════════════════════════

L_UPPER = 0.316          # upper arm length (m)
L_FORE  = 0.384          # forearm length (m)
L_TOTAL = L_UPPER + L_FORE  # 0.700 m

# Human joint-angle limits (degrees) for J1..J6  (J7 is ignored)
HUMAN_LIMITS_DEG = [
    (-50,  130),    # J1
    (  0,  101),    # J2
    (  0,  180),    # J3
    (-150,   0),    # J4
    ( 10,  170),    # J5
    (100,  250),    # J6
]
HUMAN_LIMITS_RAD = [
    (np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG
]

# Logistic normalisation x₀ (mid-point → score = 0.5)   — Paper 1, Table III
X0 = {
    "EEA":  0.3,
    "SOAx": 0.2,
    "SOAq": 0.34,
    "HJL":  0.48,
    "MJE":  0.0002,
}

# Unified-score weights
WEIGHTS = {
    "EEA":  0.12,
    "SOAx": 0.12,
    "SOAq": 0.12,
    "HJL":  0.16,
    "MJE":  0.48,
}

# Unified-score weights WITHOUT MJE (re-normalised to sum=1)
_NO_MJE_KEYS = ["HJL", "SOAq", "SOAx", "EEA"]
_NO_MJE_SUM = sum(WEIGHTS[k] for k in _NO_MJE_KEYS)
WEIGHTS_NO_MJE = {k: WEIGHTS[k] / _NO_MJE_SUM for k in _NO_MJE_KEYS}
# HJL=0.3077, SOAq=0.2308, SOAx=0.2308, EEA=0.2308

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def unwrap_mujoco(sim):
    model, data = sim.model, sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data
    return model, data


def logistic_normalize(h, x0):
    """Lower h → higher score (closer to 1).  Vectorised & overflow-safe."""
    k = -5.0 / x0
    z = np.clip(-k * (np.asarray(h, dtype=np.float64) - x0), -500, 500)
    return 1.0 / (1.0 + np.exp(z))


# ── coordinate transforms ──────────────────────────────────

def mujoco_to_medical(v):
    """MuJoCo (x,y,z) → Medical (-y, x, z).  Robot faces +muj_x = med_y (anterior).

    Medical frame (Soechting Fig. 6): x=Lateral(right), y=Anterior(forward), z=Up.
    MuJoCo scene: robot faces +muj_x, robot's right = -muj_y.
    """
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)


def medical_to_mujoco(v):
    """Medical (x,y,z) → MuJoCo (y, -x, z).  Inverse of mujoco_to_medical."""
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Soechting ideal-elbow prediction — with 4 candidate solutions
# ═══════════════════════════════════════════════════════════════

def predict_ideal_elbow(S, W):
    """
    Given shoulder S and wrist W in MuJoCo world coordinates, predict where
    a human would place their elbow using the Soechting & Flanders model.

    Uses ONLY the primary upper-arm prediction (q_eu, q_yu) as defined in
    Paper 1 (SOAx metric, Eq.1): pelbow = lu*(sin qeu sin qyu, sin qeu cos qyu, -cos qeu).
    This is the single correct human-like reference — NOT the closest of
    multiple candidates.

    Returns (P_elbow_pred, θ_ideal_1, θ_ideal_2, θ_ideal_4).
    """
    v_muj = W - S
    v_med = mujoco_to_medical(v_muj)

    r_actual = np.linalg.norm(v_med)
    if r_actual < 1e-8:
        return S.copy(), 0.0, 0.0, 0.0

    # Scale r to MMM 1.8 m reference arm (lu+lf = 0.6 m) and convert to cm
    r_cm = r_actual * (0.6 / L_TOTAL) * 100.0

    # Soechting spherical angles (Fig. 6) in degrees
    # φ = elevation from downward vertical in sagittal (y-z) plane
    # χ = lateral deviation from sagittal plane
    phi = np.arctan2(v_med[1], -v_med[2]) * 180.0 / np.pi     # sagittal elevation
    chi = np.arcsin(np.clip(v_med[0] / r_actual, -1, 1)) * 180.0 / np.pi  # lateral deviation

    # Soechting regression — Paper 2, Eq. 26  (degrees)
    q_eu = -4.0 + 1.10 * r_cm + 0.90 * phi     # upper-arm elevation
    q_yu = 13.2 + 0.86 * chi  + 0.11 * phi      # upper-arm yaw

    q_eu_r = np.deg2rad(q_eu)
    q_yu_r = np.deg2rad(q_yu)

    # Ideal upper-arm unit vector in medical coords (Paper 1, Eq. 1)
    lu_med = np.array([
        np.sin(q_eu_r) * np.sin(q_yu_r),
        np.sin(q_eu_r) * np.cos(q_yu_r),
        -np.cos(q_eu_r),
    ])

    lu_muj = medical_to_mujoco(lu_med)
    P_elbow_pred = S + L_UPPER * lu_muj

    # ── Panda joint angles from upper-arm direction ──
    lux, luy, luz = lu_muj
    theta_1 = np.arctan2(luy, lux)                    # J1: base yaw
    theta_2 = np.arccos(np.clip(luz, -1, 1))           # J2: polar from +z

    # Elbow flexion = angle between upper-arm & forearm vectors
    v1 = P_elbow_pred - S
    v2 = W - P_elbow_pred
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        e_x = 0.0
    else:
        e_x = np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))
    theta_4 = -e_x                                     # negative = flexion

    return P_elbow_pred, theta_1, theta_2, theta_4


# ═══════════════════════════════════════════════════════════════
#  Raw metric functions
# ═══════════════════════════════════════════════════════════════

def compute_hjl(q):
    """HJL: total out-of-bounds penalty for joints 1–6 (radians). J7 skipped."""
    h = 0.0
    for i in range(6):
        lo, hi = HUMAN_LIMITS_RAD[i]
        h += max(0.0, lo - q[i], q[i] - hi)
    return h


def compute_mje(q_hist, dt):
    """
    MJE: mean squared third finite-difference across 7 joints.
    q_hist shape (4, 7): rows = [q_{t-3}, q_{t-2}, q_{t-1}, q_t]

    NOTE: We use the discrete third difference WITHOUT dividing by dt³.
    The paper's x₀ = 0.0002 is calibrated for this discrete formulation,
    not for continuous-time jerk (rad/s³).  Dividing by dt³ at 20 Hz
    inflates values by ~6.4×10⁷, making every trajectory score ≈ 0.
    """
    d3q = q_hist[3] - 3*q_hist[2] + 3*q_hist[1] - q_hist[0]
    return float(np.mean(d3q ** 2))


def compute_soaq(geo_th1, geo_th2, geo_th4, soe_th1, soe_th2, soe_th4):
    """
    SOAq: mean squared angle error for the 3 Soechting-predicted DOFs.

    Uses GEOMETRIC angles derived from FK body positions (upper-arm
    direction in world frame), NOT raw Panda joint angles, because Panda
    DH offsets make q[0],q[1],q[3] differ from these geometric angles:
        J1: offset ≈ 0°   (atan2 matches q[0])
        J2: offset ≈ +14.6°  (arccos(z) ≠ q[1])
        J4: offset ≈ −26.8°  (elbow flexion ≠ q[3])
    """
    return float(((geo_th1 - soe_th1)**2
                + (geo_th2 - soe_th2)**2
                + (geo_th4 - soe_th4)**2) / 3.0)


def compute_soax(P_pred, P_act):
    """SOAx: normalised elbow position error."""
    return float(np.linalg.norm(P_pred - P_act) / L_UPPER)


def compute_eea(S, W, P_act, P_pred):
    """EEA: difference in elbow elevation angle (radians)."""
    ws = W - S
    if np.linalg.norm(ws) < 1e-8:
        return 0.0

    gravity_down = np.array([0.0, 0.0, -1.0])
    n_ref  = np.cross(ws, gravity_down)
    n_act  = np.cross(ws, P_act  - S)
    n_pred = np.cross(ws, P_pred - S)

    def _safe_angle(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))

    return abs(_safe_angle(n_ref, n_act) - _safe_angle(n_ref, n_pred))


# ═══════════════════════════════════════════════════════════════
#  Evaluate one trajectory
# ═══════════════════════════════════════════════════════════════

def evaluate_trajectory(joint_states, model, data, shoulder_id, elbow_id,
                        wrist_id, qpos_adrs, dt, label=""):
    """
    Run all 5 metrics over a (T, 7) trajectory.
    Returns (raw, norm, unified, diag) where diag has per-joint breakdowns.
    """
    T = joint_states.shape[0]
    raw = {k: np.zeros(T) for k in METRIC_KEYS}

    # per-joint diagnostics
    soaq_j1 = np.zeros(T)   # (q[0] - th1)^2
    soaq_j2 = np.zeros(T)   # (q[1] - th2)^2
    soaq_j4 = np.zeros(T)   # (q[3] - th4)^2
    hjl_per = np.zeros((T, 6))  # per-joint violation for J1..J6
    elbow_z_act  = np.zeros(T)
    elbow_z_pred = np.zeros(T)

    for t in range(T):
        q = joint_states[t]

        # forward kinematics
        data.qpos[qpos_adrs] = q
        mujoco.mj_forward(model, data)

        S         = data.xpos[shoulder_id].copy()
        P_elb_act = data.xpos[elbow_id].copy()
        W         = data.xpos[wrist_id].copy()

        # Soechting prediction — single primary solution
        P_elb_pred, th1, th2, th4 = predict_ideal_elbow(S, W)

        # ---- Geometric angles from FK (for SOAq) ----
        # These are the actual upper-arm direction angles in world frame,
        # which match what Soechting predicts (both are geometric).
        # Panda joint angles have DH offsets and can't be compared directly.
        ua = P_elb_act - S
        ua_norm = np.linalg.norm(ua)
        if ua_norm > 1e-8:
            ua_dir = ua / ua_norm
            geo_th1 = np.arctan2(ua_dir[1], ua_dir[0])   # yaw
            geo_th2 = np.arccos(np.clip(ua_dir[2], -1, 1))  # polar from +z
        else:
            geo_th1, geo_th2 = 0.0, 0.0

        fa = W - P_elb_act
        fa_norm = np.linalg.norm(fa)
        if ua_norm > 1e-8 and fa_norm > 1e-8:
            geo_th4 = -np.arccos(np.clip(
                np.dot(ua, fa) / (ua_norm * fa_norm), -1, 1))
        else:
            geo_th4 = 0.0

        # ---- HJL (per-joint) ----
        hjl_total = 0.0
        for i in range(6):
            lo, hi = HUMAN_LIMITS_RAD[i]
            v = max(0.0, lo - q[i], q[i] - hi)
            hjl_per[t, i] = v
            hjl_total += v
        raw["HJL"][t] = hjl_total

        # ---- MJE ----
        if t >= 3:
            raw["MJE"][t] = compute_mje(joint_states[t-3:t+1], dt)

        # ---- SOAq (per-joint, using geometric angles) ----
        e1 = (geo_th1 - th1) ** 2
        e2 = (geo_th2 - th2) ** 2
        e4 = (geo_th4 - th4) ** 2
        soaq_j1[t] = e1
        soaq_j2[t] = e2
        soaq_j4[t] = e4
        raw["SOAq"][t] = (e1 + e2 + e4) / 3.0

        # ---- SOAx ----
        raw["SOAx"][t] = compute_soax(P_elb_pred, P_elb_act)

        # ---- EEA ----
        raw["EEA"][t] = compute_eea(S, W, P_elb_act, P_elb_pred)

        # stash elbow z for diagnostics
        elbow_z_act[t]  = P_elb_act[2]
        elbow_z_pred[t] = P_elb_pred[2]

        if t % 50 == 0:
            print(
                f"  [{label}] t={t:04d}/{T}  "
                f"HJL={raw['HJL'][t]:.4f}  "
                f"MJE={raw['MJE'][t]:.6f}  "
                f"SOAq={raw['SOAq'][t]:.4f}  "
                f"SOAx={raw['SOAx'][t]:.4f}  "
                f"EEA={raw['EEA'][t]:.4f}"
            )

    # normalise & unify
    norm = {k: logistic_normalize(raw[k], X0[k]) for k in METRIC_KEYS}
    unified = np.zeros(T)
    for k in WEIGHTS:
        unified += WEIGHTS[k] * norm[k]

    unified_noMJE = np.zeros(T)
    for k in WEIGHTS_NO_MJE:
        unified_noMJE += WEIGHTS_NO_MJE[k] * norm[k]

    diag = {
        "soaq_j1": soaq_j1, "soaq_j2": soaq_j2, "soaq_j4": soaq_j4,
        "hjl_per": hjl_per,
        "elbow_z_act": elbow_z_act, "elbow_z_pred": elbow_z_pred,
    }

    return raw, norm, unified, unified_noMJE, diag


# ═══════════════════════════════════════════════════════════════
#  Save results for one trajectory
# ═══════════════════════════════════════════════════════════════

def save_results(out_dir, raw, norm, unified, unified_noMJE, diag, T,
                 ref_norm=None, ref_unified=None, ref_unified_noMJE=None,
                 ref_T=None, ref_label="Demo"):
    """Write CSVs, TXTs, per-metric plots for a single trajectory.

    If ref_* arguments are provided, each plot also overlays the reference
    trajectory (typically the original demo) as a light grey line.
    """
    os.makedirs(out_dir, exist_ok=True)
    ts = np.arange(T)
    has_ref = ref_norm is not None and ref_T is not None
    ts_ref = np.arange(ref_T) if has_ref else None

    # ---- time_step_metrics.csv ----
    p = os.path.join(out_dir, "time_step_metrics.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"raw_{k}" for k in METRIC_KEYS]
                        + [f"m_{k}" for k in METRIC_KEYS])
        for t in range(T):
            w.writerow([t]
                       + [f"{raw[k][t]:.6f}" for k in METRIC_KEYS]
                       + [f"{norm[k][t]:.6f}" for k in METRIC_KEYS])
    print(f"[OK] {p}")

    # ---- average_metrics.txt ----
    p = os.path.join(out_dir, "average_metrics.txt")
    with open(p, "w") as f:
        f.write("# Average normalised metric scores  (raw avg | x0 | norm avg)\n")
        for key in METRIC_KEYS:
            avg_raw = float(np.mean(raw[key]))
            avg     = float(np.mean(norm[key]))
            f.write(f"m_{key} = {avg:.6f}   (raw_avg={avg_raw:.6f}  x0={X0[key]})\n")
    print(f"[OK] {p}")

    # ---- time_step_unified.csv ----
    p = os.path.join(out_dir, "time_step_unified.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "unified_score"])
        for t in range(T):
            w.writerow([t, f"{unified[t]:.6f}"])
    print(f"[OK] {p}")

    # ---- average_unified.txt ----
    avg_u = float(np.mean(unified))
    avg_u_noMJE = float(np.mean(unified_noMJE))
    p = os.path.join(out_dir, "average_unified.txt")
    with open(p, "w") as f:
        f.write("# Average Unified Human-likeness Score\n")
        f.write(f"unified_score = {avg_u:.6f}\n")
        f.write(f"unified_noMJE = {avg_u_noMJE:.6f}\n")
        f.write(f"# noMJE weights: {WEIGHTS_NO_MJE}\n")
    print(f"[OK] {p}")

    # ---- individual plots ----
    for name in METRIC_KEYS:
        fig, ax = plt.subplots(figsize=(10, 4))
        if has_ref:
            ax.plot(ts_ref, ref_norm[name], linewidth=1.0, color="grey",
                    alpha=0.5, label=ref_label)
        ax.plot(ts, norm[name], linewidth=1.0, label="Current")
        ax.set_xlabel("Time Step")
        ax.set_ylabel(f"m_{name}")
        ax.set_title(f"{name} Score over Time")
        ax.set_ylim(-0.05, 1.05)
        if has_ref:
            ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fp = os.path.join(out_dir, f"plot_{name}.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")

    fig, ax = plt.subplots(figsize=(10, 4))
    if has_ref:
        ax.plot(ts_ref, ref_unified, linewidth=1.0, color="grey",
                alpha=0.5, label=ref_label)
    ax.plot(ts, unified, linewidth=1.0, color="black", label="Current")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Unified Score")
    ax.set_title("Unified Human-likeness Score over Time")
    ax.set_ylim(-0.05, 1.05)
    if has_ref:
        ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(out_dir, "plot_unified.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    fig, ax = plt.subplots(figsize=(10, 4))
    if has_ref:
        ax.plot(ts_ref, ref_unified_noMJE, linewidth=1.0, color="grey",
                alpha=0.5, label=ref_label)
    ax.plot(ts, unified_noMJE, linewidth=1.0, color="darkred", label="Current")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Unified (no MJE)")
    ax.set_title("Unified Score (excluding MJE) over Time")
    ax.set_ylim(-0.05, 1.05)
    if has_ref:
        ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(out_dir, "plot_unified_noMJE.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # ---- per-joint diagnostics CSV ----
    p = os.path.join(out_dir, "diagnostics_per_joint.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t",
                     "SOAq_J1_sq", "SOAq_J2_sq", "SOAq_J4_sq",
                     "HJL_J1", "HJL_J2", "HJL_J3", "HJL_J4", "HJL_J5", "HJL_J6",
                     "elbow_z_act", "elbow_z_pred"])
        for t in range(T):
            w.writerow([t,
                        f"{diag['soaq_j1'][t]:.6f}",
                        f"{diag['soaq_j2'][t]:.6f}",
                        f"{diag['soaq_j4'][t]:.6f}",
                        ] + [f"{diag['hjl_per'][t, j]:.6f}" for j in range(6)]
                        + [f"{diag['elbow_z_act'][t]:.6f}",
                           f"{diag['elbow_z_pred'][t]:.6f}"])
    print(f"[OK] {p}")

    # ---- per-joint diagnostics summary ----
    p = os.path.join(out_dir, "diagnostics_summary.txt")
    with open(p, "w") as f:
        f.write("# Per-joint diagnostics\n\n")

        f.write("## SOAq per-joint avg squared error (rad²)\n")
        for jname, arr in [("J1", diag["soaq_j1"]),
                            ("J2", diag["soaq_j2"]),
                            ("J4", diag["soaq_j4"])]:
            f.write(f"  {jname}:  avg={np.mean(arr):.6f}  "
                    f"max={np.max(arr):.6f}  "
                    f"sqrt_avg={np.sqrt(np.mean(arr))*180/np.pi:.1f}°\n")

        f.write("\n## HJL per-joint avg violation (rad)\n")
        for j in range(6):
            col = diag["hjl_per"][:, j]
            lo_deg, hi_deg = HUMAN_LIMITS_DEG[j]
            pct_viol = 100.0 * np.count_nonzero(col) / T
            f.write(f"  J{j+1} [{lo_deg:>4d}°,{hi_deg:>4d}°]:  "
                    f"avg={np.mean(col):.4f} rad ({np.mean(col)*180/np.pi:.1f}°)  "
                    f"max={np.max(col):.4f} rad ({np.max(col)*180/np.pi:.1f}°)  "
                    f"violating={pct_viol:.0f}% of frames\n")

        f.write(f"\n## Elbow z-coordinate\n")
        f.write(f"  actual:    avg={np.mean(diag['elbow_z_act']):.4f}m  "
                f"min={np.min(diag['elbow_z_act']):.4f}  "
                f"max={np.max(diag['elbow_z_act']):.4f}\n")
        f.write(f"  predicted: avg={np.mean(diag['elbow_z_pred']):.4f}m  "
                f"min={np.min(diag['elbow_z_pred']):.4f}  "
                f"max={np.max(diag['elbow_z_pred']):.4f}\n")
    print(f"[OK] {p}")

    return avg_u, avg_u_noMJE


# ═══════════════════════════════════════════════════════════════
#  Combined comparison plots (demo vs human on same axes)
# ═══════════════════════════════════════════════════════════════

def save_comparison_plots(out_dir, norm_demo, unified_demo, unified_noMJE_demo, T_demo,
                          norm_human, unified_human, unified_noMJE_human, T_human,
                          raw_demo=None, raw_human=None):
    """Overlay demo and human normalised scores on the same plot,
    plus bar charts and an 8-panel all-in-one figure."""
    os.makedirs(out_dir, exist_ok=True)

    ts_d = np.arange(T_demo)
    ts_h = np.arange(T_human)

    for name in METRIC_KEYS:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts_d, norm_demo[name],  linewidth=1.0, label="Original Demo",
                color="tab:blue", alpha=0.8)
        ax.plot(ts_h, norm_human[name], linewidth=1.0, label="Humanized",
                color="tab:orange", alpha=0.8)
        ax.set_xlabel("Time Step")
        ax.set_ylabel(f"m_{name}")
        ax.set_title(f"{name} Score — Demo vs Humanized")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fp = os.path.join(out_dir, f"compare_{name}.png")
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        print(f"[OK] {fp}")

    # unified
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts_d, unified_demo,  linewidth=1.0, label="Original Demo",
            color="tab:blue", alpha=0.8)
    ax.plot(ts_h, unified_human, linewidth=1.0, label="Humanized",
            color="tab:orange", alpha=0.8)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Unified Score")
    ax.set_title("Unified Human-likeness Score — Demo vs Humanized")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(out_dir, "compare_unified.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # unified (no MJE)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts_d, unified_noMJE_demo,  linewidth=1.0, label="Original Demo",
            color="tab:blue", alpha=0.8)
    ax.plot(ts_h, unified_noMJE_human, linewidth=1.0, label="Humanized",
            color="tab:orange", alpha=0.8)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Unified (no MJE)")
    ax.set_title("Unified Score (excluding MJE) — Demo vs Humanized")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(out_dir, "compare_unified_noMJE.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # ── 8-panel all-in-one figure ──
    fig, axes = plt.subplots(2, 4, figsize=(24, 9))
    labels = ["Demo", "Humanized"]
    colors = ["tab:blue", "tab:orange"]
    all_ts  = [ts_d, ts_h]
    all_norm = [norm_demo, norm_human]
    all_uni  = [unified_demo, unified_human]
    all_uni_noMJE = [unified_noMJE_demo, unified_noMJE_human]

    for idx, metric in enumerate(METRIC_KEYS):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        for ts_i, nm_i, lbl, clr in zip(all_ts, all_norm, labels, colors):
            ax.plot(ts_i, nm_i[metric], linewidth=1.0, label=lbl,
                    color=clr, alpha=0.8)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Time Step", fontsize=8)
    # Unified panel
    ax = axes[1, 1]
    for ts_i, u_i, lbl, clr in zip(all_ts, all_uni, labels, colors):
        ax.plot(ts_i, u_i, linewidth=1.0, label=lbl, color=clr, alpha=0.8)
    ax.set_title("UNIFIED", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time Step", fontsize=8)
    # Unified noMJE panel
    ax = axes[1, 2]
    for ts_i, u_i, lbl, clr in zip(all_ts, all_uni_noMJE, labels, colors):
        ax.plot(ts_i, u_i, linewidth=1.0, label=lbl, color=clr, alpha=0.8)
    ax.set_title("UNIFIED (no MJE)", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time Step", fontsize=8)
    axes[1, 3].axis("off")
    fig.suptitle("Human-likeness — Demo vs Humanized", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fp = os.path.join(out_dir, "compare_all_panel.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")

    # ── Bar chart of average scores ──
    avg_demo_norm = {k: float(np.mean(norm_demo[k])) for k in METRIC_KEYS}
    avg_human_norm = {k: float(np.mean(norm_human[k])) for k in METRIC_KEYS}
    avg_demo_uni = float(np.mean(unified_demo))
    avg_human_uni = float(np.mean(unified_human))
    avg_demo_noMJE = float(np.mean(unified_noMJE_demo))
    avg_human_noMJE = float(np.mean(unified_noMJE_human))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: per-metric grouped bars
    ax = axes[0]
    x = np.arange(len(METRIC_KEYS))
    bw = 0.35
    vals_d = [avg_demo_norm[k] for k in METRIC_KEYS]
    vals_h = [avg_human_norm[k] for k in METRIC_KEYS]
    bars_d = ax.bar(x - bw/2, vals_d, bw, label="Demo", color="tab:blue", alpha=0.85)
    bars_h = ax.bar(x + bw/2, vals_h, bw, label="Humanized", color="tab:orange", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_KEYS)
    ax.set_ylabel("Normalized Score (avg)")
    ax.set_title("Per-Metric Average Scores")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars_d, vals_d):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(bars_h, vals_h):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    # Right: unified bars
    ax = axes[1]
    x = np.arange(2)
    uni_vals   = [avg_demo_uni, avg_human_uni]
    noMJE_vals = [avg_demo_noMJE, avg_human_noMJE]
    bw2 = 0.35
    bars1 = ax.bar(x - bw2/2, uni_vals,   bw2, label="UNIFIED",
                   color=["tab:blue", "tab:orange"], alpha=0.85)
    bars2 = ax.bar(x + bw2/2, noMJE_vals, bw2, label="noMJE",
                   color=["tab:blue", "tab:orange"], alpha=0.50, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(["Demo", "Humanized"])
    ax.set_ylabel("Score (avg)")
    ax.set_title("Unified Human-likeness Score")
    ax.set_ylim(0, max(max(uni_vals), max(noMJE_vals)) * 1.3)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars1, uni_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars2, noMJE_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fp = os.path.join(out_dir, "compare_bar_chart.png")
    fig.savefig(fp, dpi=150)
    plt.close(fig)
    print(f"[OK] {fp}")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate human-likeness on demo + humanized trajectories."
    )
    ap.add_argument("--npz", type=str, required=True,
                    help="Path to .npz file (must contain joint_states_demo "
                         "and joint_states_human).")
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--control_freq", type=int, default=20,
                    help="Control frequency in Hz (for MJE dt).")
    ap.add_argument("--out_dir", type=str, default="eval",
                    help="Root output directory.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dt = 1.0 / args.control_freq

    # ── Load NPZ ──
    npz = np.load(args.npz, allow_pickle=True)
    tn = npz["task_name"]
    task_name = tn.item() if hasattr(tn, "item") else str(tn)

    js_demo  = npz["joint_states_demo"].astype(np.float32)
    js_human = npz["joint_states_human"].astype(np.float32)
    T_demo, T_human = js_demo.shape[0], js_human.shape[0]

    print(f"[Info] task  = {task_name}")
    print(f"[Info] T_demo={T_demo}  T_human={T_human}  dt={dt:.4f}s\n")

    # ── Build env (MuJoCo model only, no renderer) ──
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)
    print(f"[Info] bddl = {bddl_path}\n")

    env = ControlEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
    )
    sim = env.sim
    model, data = unwrap_mujoco(sim)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")

    qpos_adrs = []
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}")
        qpos_adrs.append(model.jnt_qposadr[jid])
    qpos_adrs = np.array(qpos_adrs, dtype=np.int32)

    # ═══════════════════════════════════════════════════
    #  Evaluate DEMO
    # ═══════════════════════════════════════════════════
    print("=" * 60)
    print("  Evaluating: Original Demo (joint_states_demo)")
    print("=" * 60)
    raw_d, norm_d, uni_d, uni_d_noMJE, diag_d = evaluate_trajectory(
        js_demo, model, data, shoulder_id, elbow_id, wrist_id,
        qpos_adrs, dt, label="demo"
    )
    dir_demo = os.path.join(args.out_dir, "eval_demo")
    avg_d, avg_d_noMJE = save_results(dir_demo, raw_d, norm_d, uni_d, uni_d_noMJE, diag_d, T_demo)

    # ═══════════════════════════════════════════════════
    #  Evaluate HUMAN
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  Evaluating: Humanized Demo (joint_states_human)")
    print("=" * 60)
    raw_h, norm_h, uni_h, uni_h_noMJE, diag_h = evaluate_trajectory(
        js_human, model, data, shoulder_id, elbow_id, wrist_id,
        qpos_adrs, dt, label="human"
    )
    dir_human = os.path.join(args.out_dir, "eval_human")
    avg_h, avg_h_noMJE = save_results(
        dir_human, raw_h, norm_h, uni_h, uni_h_noMJE, diag_h, T_human,
        ref_norm=norm_d, ref_unified=uni_d, ref_unified_noMJE=uni_d_noMJE,
        ref_T=T_demo, ref_label="Demo"
    )

    # ═══════════════════════════════════════════════════
    #  Combined comparison plots
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  Generating comparison plots")
    print("=" * 60)
    save_comparison_plots(
        args.out_dir, norm_d, uni_d, uni_d_noMJE, T_demo,
        norm_h, uni_h, uni_h_noMJE, T_human,
        raw_demo=raw_d, raw_human=raw_h
    )

    # ═══════════════════════════════════════════════════
    #  Summary table
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 78)
    print("  HUMAN-LIKENESS EVALUATION — SIDE-BY-SIDE COMPARISON")
    print("=" * 78)
    print(f"  {'Metric':<7} {'Wt':>5} {'x0':>7} │"
          f" {'Raw(demo)':>11} {'m(demo)':>9} │"
          f" {'Raw(human)':>11} {'m(human)':>9} │ {'Δm':>7}")
    print("-" * 85)
    for key in METRIC_KEYS:
        rd = float(np.mean(raw_d[key]))
        nd = float(np.mean(norm_d[key]))
        rh = float(np.mean(raw_h[key]))
        nh = float(np.mean(norm_h[key]))
        delta = nh - nd
        sign = "+" if delta >= 0 else ""
        print(f"  {key:<7} {WEIGHTS[key]:>5.2f} {X0[key]:>7.4f} │"
              f" {rd:>11.5f} {nd:>9.4f} │"
              f" {rh:>11.5f} {nh:>9.4f} │ {sign}{delta:>6.4f}")
    print("-" * 85)
    delta_u = avg_h - avg_d
    sign_u = "+" if delta_u >= 0 else ""
    print(f"  {'UNIFIED':<7} {'':>5} {'':>7} │"
          f" {'':>11} {avg_d:>9.4f} │"
          f" {'':>11} {avg_h:>9.4f} │ {sign_u}{delta_u:>6.4f}")
    delta_u2 = avg_h_noMJE - avg_d_noMJE
    sign_u2 = "+" if delta_u2 >= 0 else ""
    print(f"  {'noMJE':<7} {'':>5} {'':>7} │"
          f" {'':>11} {avg_d_noMJE:>9.4f} │"
          f" {'':>11} {avg_h_noMJE:>9.4f} │ {sign_u2}{delta_u2:>6.4f}")
    print("=" * 85)

    # ── Per-joint diagnostics ──
    print("\n  SOAq PER-JOINT (avg squared error, rad²):")
    for jname, kd, kh in [("J1", "soaq_j1", "soaq_j1"),
                           ("J2", "soaq_j2", "soaq_j2"),
                           ("J4", "soaq_j4", "soaq_j4")]:
        vd = np.mean(diag_d[kd])
        vh = np.mean(diag_h[kh])
        dd = np.sqrt(vd) * 180 / np.pi
        dh = np.sqrt(vh) * 180 / np.pi
        better = "<-- human better" if vh < vd else "<-- demo better" if vd < vh else ""
        print(f"    {jname}:  demo={vd:.4f} ({dd:.1f}°)  human={vh:.4f} ({dh:.1f}°)  {better}")

    print("\n  HJL PER-JOINT (avg violation):")
    for j in range(6):
        vd = np.mean(diag_d["hjl_per"][:, j])
        vh = np.mean(diag_h["hjl_per"][:, j])
        lo, hi = HUMAN_LIMITS_DEG[j]
        pct_d = 100.0 * np.count_nonzero(diag_d["hjl_per"][:, j]) / T_demo
        pct_h = 100.0 * np.count_nonzero(diag_h["hjl_per"][:, j]) / T_human
        print(f"    J{j+1} [{lo:>4d}°,{hi:>4d}°]:  "
              f"demo={vd:.4f}rad ({pct_d:.0f}% frames)  "
              f"human={vh:.4f}rad ({pct_h:.0f}% frames)")

    print(f"\n  Elbow z-coordinate:")
    print(f"    demo  actual:  avg={np.mean(diag_d['elbow_z_act']):.4f}m")
    print(f"    human actual:  avg={np.mean(diag_h['elbow_z_act']):.4f}m")
    print(f"    predicted:     avg={np.mean(diag_d['elbow_z_pred']):.4f}m  (same for both — same wrist targets)")

    # Save comparison summary to text file
    p = os.path.join(args.out_dir, "comparison_summary.txt")
    with open(p, "w") as f:
        f.write("# Human-likeness Evaluation — Side-by-side Comparison\n")
        f.write(f"# Task: {task_name}\n\n")
        f.write(f"{'Metric':<7} {'Wt':>5} {'x0':>7}  "
                f"{'Raw(demo)':>11} {'m(demo)':>9}  "
                f"{'Raw(human)':>11} {'m(human)':>9}  {'Dm':>7}\n")
        f.write("-" * 82 + "\n")
        for key in METRIC_KEYS:
            rd = float(np.mean(raw_d[key]))
            nd = float(np.mean(norm_d[key]))
            rh = float(np.mean(raw_h[key]))
            nh = float(np.mean(norm_h[key]))
            delta = nh - nd
            sign = "+" if delta >= 0 else ""
            f.write(f"{key:<7} {WEIGHTS[key]:>5.2f} {X0[key]:>7.4f}  "
                    f"{rd:>11.5f} {nd:>9.4f}  "
                    f"{rh:>11.5f} {nh:>9.4f}  {sign}{delta:>6.4f}\n")
        f.write("-" * 82 + "\n")
        f.write(f"{'UNIFIED':<7} {'':>5} {'':>7}  "
                f"{'':>11} {avg_d:>9.4f}  "
                f"{'':>11} {avg_h:>9.4f}  {sign_u}{delta_u:>6.4f}\n")
        f.write(f"{'noMJE':<7} {'':>5} {'':>7}  "
                f"{'':>11} {avg_d_noMJE:>9.4f}  "
                f"{'':>11} {avg_h_noMJE:>9.4f}  {sign_u2}{delta_u2:>6.4f}\n")
    print(f"[OK] {p}")

    env.close()
    print(f"\n[Done] All outputs in {args.out_dir}/")
    print(f"  ├── eval_demo/       (original demo results)")
    print(f"  ├── eval_human/      (humanized demo results)")
    print(f"  ├── compare_*.png    (side-by-side plots)")
    print(f"  └── comparison_summary.txt")


if __name__ == "__main__":
    main()
