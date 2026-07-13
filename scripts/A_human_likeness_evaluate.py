#!/usr/bin/env python3
# A_human_likeness_evaluate.py
"""
Evaluate 5 human-likeness metrics (HJL, MJE, SOAq, SOAx, EEA) on Panda
arm trajectories, compute unified scores, and output CSV / TXT / plots.

2-way  (--npz only):
  eval_demo/ + eval_human/ + compare_human/ (demo vs human)

3-way  (--npz + --sim_npz):
  eval_demo/ + eval_human/ + eval_sim/
  compare_human/  (demo vs human)
  compare_sim/    (demo vs sim)
  compare_all/    (demo vs human vs sim)

Usage:
  python A_human_likeness_evaluate.py --npz humanized.npz --out_dir eval_out
  python A_human_likeness_evaluate.py --npz humanized.npz --sim_npz humanized_sim.npz --out_dir eval_out
"""

import argparse, os, csv, glob
import numpy as np
import mujoco

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ═══════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════

L_UPPER = np.sqrt(0.316**2 + 0.0825**2)   # true S→E dist: sqrt(d3² + a4²) ≈ 0.3266
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)   # true E→W dist: sqrt(d5² + a6²) ≈ 0.3928
L_TOTAL = L_UPPER + L_FORE

HUMAN_LIMITS_DEG = [
    (-50,  130), (0, 101), (0, 180), (-150, 0), (10, 170), (100, 250),
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]

X0 = {"EEA": 0.3, "SOAx": 0.2, "SOAq": 0.34, "HJL": 0.48, "MJE": 0.0002}
WEIGHTS = {"EEA": 0.12, "SOAx": 0.12, "SOAq": 0.12, "HJL": 0.16, "MJE": 0.48}

_NO_MJE_KEYS = ["HJL", "SOAq", "SOAx", "EEA"]
_NO_MJE_SUM  = sum(WEIGHTS[k] for k in _NO_MJE_KEYS)
WEIGHTS_NO_MJE = {k: WEIGHTS[k] / _NO_MJE_SUM for k in _NO_MJE_KEYS}

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]

STYLE = {
    "demo":  {"color": "tab:blue",   "label": "Original Demo"},
    "human": {"color": "tab:orange", "label": "Humanized"},
    "sim":   {"color": "tab:green",  "label": "Sim Replay"},
}


# ═══════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════

def unwrap_mujoco(sim):
    m, d = sim.model, sim.data
    if hasattr(m, "_model"): m = m._model
    if hasattr(d, "_data"):  d = d._data
    return m, d

def logistic_normalize(h, x0):
    k = -5.0 / x0
    z = np.clip(-k * (np.asarray(h, dtype=np.float64) - x0), -500, 500)
    return 1.0 / (1.0 + np.exp(z))

def mujoco_to_medical(v):
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)

def medical_to_mujoco(v):
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════
#  Soechting ideal-elbow prediction
# ═══════════════════════════════════════════════════════════════════

def predict_ideal_elbow(S, W):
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
    lux, luy, luz = lu_muj
    theta_1 = np.arctan2(luy, lux)
    theta_2 = np.arccos(np.clip(luz, -1, 1))
    v1, v2 = P - S, W - P
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    e_x = 0.0 if n1 < 1e-8 or n2 < 1e-8 else np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))
    theta_4 = -e_x
    return P, theta_1, theta_2, theta_4


# ═══════════════════════════════════════════════════════════════════
#  Raw metric functions
# ═══════════════════════════════════════════════════════════════════

def compute_mje(q_hist, dt):
    d3q = q_hist[3] - 3*q_hist[2] + 3*q_hist[1] - q_hist[0]
    return float(np.mean(d3q ** 2))

def compute_mje_physical(q_hist, dt):
    d3q = q_hist[3] - 3*q_hist[2] + 3*q_hist[1] - q_hist[0]
    jerk = d3q / (dt ** 3)
    return float(np.mean(jerk ** 2))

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


# ═══════════════════════════════════════════════════════════════════
#  Evaluate one trajectory
# ═══════════════════════════════════════════════════════════════════

def evaluate_trajectory(joint_states, model, data, shoulder_id, elbow_id,
                        wrist_id, qpos_adrs, dt, label=""):
    T = joint_states.shape[0]
    raw = {k: np.zeros(T) for k in METRIC_KEYS}
    soaq_j1 = np.zeros(T); soaq_j2 = np.zeros(T); soaq_j4 = np.zeros(T)
    hjl_per = np.zeros((T, 6))
    elbow_z_act = np.zeros(T); elbow_z_pred = np.zeros(T)

    for t in range(T):
        q = joint_states[t]
        data.qpos[qpos_adrs] = q
        mujoco.mj_forward(model, data)
        S         = data.xpos[shoulder_id].copy()
        P_elb_act = data.xpos[elbow_id].copy()
        W         = data.xpos[wrist_id].copy()

        P_elb_pred, th1, th2, th4 = predict_ideal_elbow(S, W)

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

        hjl_total = 0.0
        for i in range(6):
            lo, hi = HUMAN_LIMITS_RAD[i]
            v = max(0.0, lo - q[i], q[i] - hi)
            hjl_per[t, i] = v; hjl_total += v
        raw["HJL"][t] = hjl_total

        if t >= 3:
            raw["MJE"][t] = compute_mje(joint_states[t-3:t+1], dt)
            # raw["MJE"][t] = compute_mje_physical(joint_states[t-3:t+1], dt)

        e1 = (geo_th1 - th1)**2; e2 = (geo_th2 - th2)**2; e4 = (geo_th4 - th4)**2
        soaq_j1[t], soaq_j2[t], soaq_j4[t] = e1, e2, e4
        raw["SOAq"][t] = (e1 + e2 + e4) / 3.0
        raw["SOAx"][t] = compute_soax(P_elb_pred, P_elb_act)
        raw["EEA"][t]  = compute_eea(S, W, P_elb_act, P_elb_pred)
        elbow_z_act[t]  = P_elb_act[2]; elbow_z_pred[t] = P_elb_pred[2]

        if t % 50 == 0:
            print(f"  [{label}] t={t:04d}/{T}  "
                  f"HJL={raw['HJL'][t]:.4f}  MJE={raw['MJE'][t]:.6f}  "
                  f"SOAq={raw['SOAq'][t]:.4f}  SOAx={raw['SOAx'][t]:.4f}  "
                  f"EEA={raw['EEA'][t]:.4f}")

    norm = {k: logistic_normalize(raw[k], X0[k]) for k in METRIC_KEYS}
    unified = sum(WEIGHTS[k] * norm[k] for k in WEIGHTS)
    unified_noMJE = sum(WEIGHTS_NO_MJE[k] * norm[k] for k in WEIGHTS_NO_MJE)

    diag = dict(soaq_j1=soaq_j1, soaq_j2=soaq_j2, soaq_j4=soaq_j4,
                hjl_per=hjl_per, elbow_z_act=elbow_z_act, elbow_z_pred=elbow_z_pred)
    return raw, norm, unified, unified_noMJE, diag


# ═══════════════════════════════════════════════════════════════════
#  Save per-trajectory results (CSVs + individual plots)
# ═══════════════════════════════════════════════════════════════════

def save_results(out_dir, raw, norm, unified, unified_noMJE, diag, T,
                 ref_norm=None, ref_unified=None, ref_unified_noMJE=None,
                 ref_T=None, ref_label="Demo", no_noMJE=False):
    os.makedirs(out_dir, exist_ok=True)
    ts = np.arange(T)
    has_ref = ref_norm is not None and ref_T is not None
    ts_ref = np.arange(ref_T) if has_ref else None

    # time_step_metrics.csv
    p = os.path.join(out_dir, "time_step_metrics.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"raw_{k}" for k in METRIC_KEYS]
                        + [f"m_{k}" for k in METRIC_KEYS])
        for t in range(T):
            w.writerow([t] + [f"{raw[k][t]:.6f}" for k in METRIC_KEYS]
                            + [f"{norm[k][t]:.6f}" for k in METRIC_KEYS])
    print(f"[OK] {p}")

    # average_metrics.txt
    p = os.path.join(out_dir, "average_metrics.txt")
    with open(p, "w") as f:
        f.write("# Average normalised metric scores  (raw avg | x0 | norm avg)\n")
        for key in METRIC_KEYS:
            f.write(f"m_{key} = {float(np.mean(norm[key])):.6f}   "
                    f"(raw_avg={float(np.mean(raw[key])):.6f}  x0={X0[key]})\n")
    print(f"[OK] {p}")

    # time_step_unified.csv
    p = os.path.join(out_dir, "time_step_unified.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "unified_score"])
        for t in range(T):
            w.writerow([t, f"{unified[t]:.6f}"])
    print(f"[OK] {p}")

    # average_unified.txt
    avg_u = float(np.mean(unified))
    avg_u_noMJE = float(np.mean(unified_noMJE))
    p = os.path.join(out_dir, "average_unified.txt")
    with open(p, "w") as f:
        f.write("# Average Unified Human-likeness Score\n")
        f.write(f"unified_score = {avg_u:.6f}\nunified_noMJE = {avg_u_noMJE:.6f}\n")
    print(f"[OK] {p}")

    # per-metric plots
    for name in METRIC_KEYS:
        fig, ax = plt.subplots(figsize=(10, 4))
        if has_ref:
            ax.plot(ts_ref, ref_norm[name], lw=1.0, color="grey", alpha=0.5, label=ref_label)
        ax.plot(ts, norm[name], lw=1.0, label="Current")
        ax.set_xlabel("Time Step"); ax.set_ylabel(f"m_{name}")
        ax.set_title(f"{name} Score over Time"); ax.set_ylim(-0.05, 1.05)
        if has_ref: ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"plot_{name}.png"), dpi=150); plt.close(fig)

    # unified plots
    _unified_items = [
        ("unified",      unified,      ref_unified,      "Unified Score",  "black"),
    ]
    if not no_noMJE:
        _unified_items.append(
            ("unified_noMJE", unified_noMJE, ref_unified_noMJE, "Unified (no MJE)", "darkred"),
        )
    for suffix, arr, ref_arr, ylabel, color in _unified_items:
        fig, ax = plt.subplots(figsize=(10, 4))
        if has_ref and ref_arr is not None:
            ax.plot(ts_ref, ref_arr, lw=1.0, color="grey", alpha=0.5, label=ref_label)
        ax.plot(ts, arr, lw=1.0, color=color, label="Current")
        ax.set_xlabel("Time Step"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} over Time"); ax.set_ylim(-0.05, 1.05)
        if has_ref: ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"plot_{suffix}.png"), dpi=150); plt.close(fig)

    # diagnostics CSV
    p = os.path.join(out_dir, "diagnostics_per_joint.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "SOAq_J1_sq", "SOAq_J2_sq", "SOAq_J4_sq",
                     "HJL_J1", "HJL_J2", "HJL_J3", "HJL_J4", "HJL_J5", "HJL_J6",
                     "elbow_z_act", "elbow_z_pred"])
        for t in range(T):
            w.writerow([t, f"{diag['soaq_j1'][t]:.6f}", f"{diag['soaq_j2'][t]:.6f}",
                         f"{diag['soaq_j4'][t]:.6f}"]
                       + [f"{diag['hjl_per'][t,j]:.6f}" for j in range(6)]
                       + [f"{diag['elbow_z_act'][t]:.6f}", f"{diag['elbow_z_pred'][t]:.6f}"])

    # diagnostics summary
    p = os.path.join(out_dir, "diagnostics_summary.txt")
    with open(p, "w") as f:
        f.write("# Per-joint diagnostics\n\n## SOAq per-joint avg squared error (rad^2)\n")
        for jn, arr in [("J1", diag["soaq_j1"]), ("J2", diag["soaq_j2"]), ("J4", diag["soaq_j4"])]:
            f.write(f"  {jn}: avg={np.mean(arr):.6f} max={np.max(arr):.6f} "
                    f"sqrt_avg={np.sqrt(np.mean(arr))*180/np.pi:.1f} deg\n")
        f.write("\n## HJL per-joint avg violation (rad)\n")
        for j in range(6):
            col = diag["hjl_per"][:, j]
            lo, hi = HUMAN_LIMITS_DEG[j]
            f.write(f"  J{j+1} [{lo:>4d},{hi:>4d} deg]: avg={np.mean(col):.4f} rad "
                    f"max={np.max(col):.4f} rad violating={100*np.count_nonzero(col)/T:.0f}%\n")
        f.write(f"\n## Elbow z: actual avg={np.mean(diag['elbow_z_act']):.4f}m  "
                f"predicted avg={np.mean(diag['elbow_z_pred']):.4f}m\n")
    print(f"[OK] {p}")
    return avg_u, avg_u_noMJE


# ═══════════════════════════════════════════════════════════════════
#  Success file loader
# ═══════════════════════════════════════════════════════════════════

def load_success_info(npz_path):
    folder = os.path.dirname(os.path.abspath(npz_path))
    candidates = sorted(glob.glob(os.path.join(folder, "success_demo_*.txt"))
                        + glob.glob(os.path.join(folder, "success.txt")))
    if not candidates:
        return None
    info = {}
    with open(candidates[0], "r") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, val = line.split("=", 1)
                key, val = key.strip(), val.strip()
                if key == "task_success":
                    info[key] = val.lower() == "true"
                elif key in ("task_success_step", "total_steps", "demo_idx"):
                    info[key] = int(val) if val not in ("None", "-1") else None
                else:
                    info[key] = val
    info["_file"] = candidates[0]
    return info


# ═══════════════════════════════════════════════════════════════════
#  Pairwise / N-way comparison plots  (reusable for any subset)
# ═══════════════════════════════════════════════════════════════════

def _plot_metric_timeseries(out_dir, results, tags, success_info=None, no_noMJE=False):
    """Per-metric + unified time-series PNG files."""
    os.makedirs(out_dir, exist_ok=True)
    # Per metric
    for name in METRIC_KEYS:
        fig, ax = plt.subplots(figsize=(10, 4))
        for tag in tags:
            r = results[tag]
            ax.plot(np.arange(r["T"]), r["norm"][name], lw=1.0,
                    label=STYLE[tag]["label"], color=STYLE[tag]["color"], alpha=0.8)
        ax.set_xlabel("Time Step"); ax.set_ylabel(f"m_{name}")
        ax.set_title(f"{name} -- " + " vs ".join(STYLE[t]["label"] for t in tags))
        ax.set_ylim(-0.05, 1.05); ax.legend(loc="best"); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"compare_{name}.png"), dpi=150); plt.close(fig)

    # Unified / noMJE
    _ts_items = [("unified", "unified", "Unified Score")]
    if not no_noMJE:
        _ts_items.append(("unified_noMJE", "unified_noMJE", "Unified (no MJE)"))
    for suffix, key, ylabel in _ts_items:
        fig, ax = plt.subplots(figsize=(10, 4))
        for tag in tags:
            r = results[tag]
            ax.plot(np.arange(r["T"]), r[key], lw=1.0,
                    label=STYLE[tag]["label"], color=STYLE[tag]["color"], alpha=0.8)
        ax.set_xlabel("Time Step"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} -- " + " vs ".join(STYLE[t]["label"] for t in tags))
        ax.set_ylim(-0.05, 1.05); ax.legend(loc="best"); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"compare_{suffix}.png"), dpi=150); plt.close(fig)


def _plot_panel(out_dir, results, tags, success_info=None, no_noMJE=False):
    """All-in-one 2×4 (or 2×3 if no_noMJE) panel with success info."""
    os.makedirs(out_dir, exist_ok=True)
    n_tags = len(tags)
    ncols = 3 if no_noMJE else 4
    fig, axes = plt.subplots(2, ncols, figsize=(6 * ncols, 9))

    for idx, metric in enumerate(METRIC_KEYS):
        r_, c_ = divmod(idx, ncols)
        ax = axes[r_, c_]
        for tag in tags:
            r = results[tag]
            ax.plot(np.arange(r["T"]), r["norm"][metric], lw=1.0,
                    label=STYLE[tag]["label"], color=STYLE[tag]["color"], alpha=0.8)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3); ax.set_xlabel("Time Step", fontsize=8)

    # Unified panel — position depends on ncols
    uni_col = 2 if ncols == 3 else 1
    ax = axes[1, uni_col]
    for tag in tags:
        r = results[tag]
        ax.plot(np.arange(r["T"]), r["unified"], lw=1.0,
                label=STYLE[tag]["label"], color=STYLE[tag]["color"], alpha=0.8)
    ax.set_title("UNIFIED", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, alpha=0.3); ax.set_xlabel("Time Step", fontsize=8)

    if not no_noMJE:
        ax = axes[1, 2]
        for tag in tags:
            r = results[tag]
            ax.plot(np.arange(r["T"]), r["unified_noMJE"], lw=1.0,
                    label=STYLE[tag]["label"], color=STYLE[tag]["color"], alpha=0.8)
        ax.set_title("UNIFIED (no MJE)", fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3); ax.set_xlabel("Time Step", fontsize=8)

    # Success info panel — only when ncols >= 4 (slot available)
    if not no_noMJE:
        ax = axes[1, ncols - 1]; ax.axis("off")
        if success_info is not None:
            lines = []
            if success_info.get("task_success"):
                lines.append("TASK SUCCESS")
                lines.append("")                       # extra blank line
                step  = success_info.get("task_success_step")
                total = success_info.get("total_steps")
                if step is not None and total is not None:
                    lines.append(f"at step {step} / {total}")
                    lines.append(f"({step/total*100:.1f}% of trajectory)")
            else:
                lines.append("TASK NOT COMPLETED")
                lines.append("")                       # extra blank line
                total = success_info.get("total_steps")
                if total is not None:
                    lines.append(f"after {total} steps")
            lines.append("")                            # trailing blank line
            txt = "\n".join(lines)
            color = "green" if success_info.get("task_success") else "red"
            ax.text(0.5, 0.5, txt, transform=ax.transAxes, fontsize=14,
                    fontweight="bold", color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="lightyellow", alpha=0.8))
        else:
            ax.text(0.5, 0.5, "(no sim success info)", transform=ax.transAxes,
                    fontsize=11, ha="center", va="center", color="grey")

    # Build suptitle — embed success info when no_noMJE (no room for panel)
    suptitle = "Human-likeness -- " + " vs ".join(STYLE[t]["label"] for t in tags)
    if no_noMJE and success_info is not None:
        if success_info.get("task_success"):
            step  = success_info.get("task_success_step")
            total = success_info.get("total_steps")
            suptitle += f"  [TASK SUCCESS at step {step}/{total}]"
        else:
            total = success_info.get("total_steps")
            suptitle += f"  [NOT COMPLETED after {total} steps]"
    fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    panel_name = "compare_all_6panel.png" if no_noMJE else "compare_all_panel.png"
    fig.savefig(os.path.join(out_dir, panel_name), dpi=150); plt.close(fig)


def _plot_bar(out_dir, results, tags, success_info=None, no_noMJE=False):
    """Grouped bar chart: per-metric + unified."""
    os.makedirs(out_dir, exist_ok=True)
    n_tags = len(tags)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    x = np.arange(len(METRIC_KEYS)); bw = 0.8 / n_tags
    for i, tag in enumerate(tags):
        r = results[tag]
        vals = [float(np.mean(r["norm"][k])) for k in METRIC_KEYS]
        offset = (i - (n_tags - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, bw, label=STYLE[tag]["label"],
                      color=STYLE[tag]["color"], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(METRIC_KEYS)
    ax.set_ylabel("Normalized Score (avg)"); ax.set_title("Per-Metric Average Scores")
    ax.set_ylim(0, 1.15); ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    if no_noMJE:
        bar_labels = ["UNIFIED"]
        bar_getter = lambda r: [r["avg"]]
    else:
        bar_labels = ["UNIFIED", "noMJE"]
        bar_getter = lambda r: [r["avg"], r["avg_noMJE"]]
    x2 = np.arange(len(bar_labels))
    bw2 = 0.8 / n_tags
    if len(bar_labels) == 1:          # single cluster → cap width so bars aren't oversized
        bw2 = min(bw2, 0.18)
    for i, tag in enumerate(tags):
        r = results[tag]
        vals = bar_getter(r)
        offset = (i - (n_tags - 1) / 2) * bw2
        bars = ax.bar(x2 + offset, vals, bw2, label=STYLE[tag]["label"],
                      color=STYLE[tag]["color"], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x2); ax.set_xticklabels(bar_labels)
    if len(bar_labels) == 1:
        ax.set_xlim(-0.6, 0.6)       # tighten x-range for single cluster
    ax.set_ylabel("Score (avg)"); ax.set_title("Unified Human-likeness Score")
    ax.set_ylim(0, max(max(r["avg"] for r in results.values()) * 1.3, 1.0))
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    if success_info is not None:
        if success_info.get("task_success"):
            step, total = success_info.get("task_success_step"), success_info.get("total_steps")
            txt = f"Success at step {step}/{total}" if step and total else "Success"
            ax.annotate(txt, xy=(0.5, 0.95), xycoords="axes fraction",
                       fontsize=10, fontweight="bold", color="green", ha="center", va="top")
        else:
            ax.annotate("Not completed", xy=(0.5, 0.95), xycoords="axes fraction",
                       fontsize=10, fontweight="bold", color="red", ha="center", va="top")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "compare_bar_chart.png"), dpi=150); plt.close(fig)


def save_comparison(out_dir, results, tags, success_info=None, no_noMJE=False):
    """Generate all comparison plots for a given set of tags into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    _plot_metric_timeseries(out_dir, results, tags, success_info, no_noMJE=no_noMJE)
    # Always generate BOTH panel variants:
    # 1. Full panel (2x4): HJL, MJE, SOAq, SOAx, EEA, UNIFIED, noMJE, success
    _plot_panel(out_dir, results, tags, success_info, no_noMJE=False)
    # 2. Clean 6-panel (2x3): HJL, MJE, SOAq, SOAx, EEA, UNIFIED
    _plot_panel(out_dir, results, tags, success_info, no_noMJE=True)
    _plot_bar(out_dir, results, tags, success_info, no_noMJE=no_noMJE)
    print(f"[OK] comparison plots -> {out_dir}/")


# ═══════════════════════════════════════════════════════════════════
#  Print & save comparison summary (for one set of tags)
# ═══════════════════════════════════════════════════════════════════

def _summary_table(results, tags, success_info=None, no_noMJE=False):
    """Return summary as a list of lines (strings)."""
    n = len(tags)
    lines = []
    if success_info is not None:
        if success_info.get("task_success"):
            step, total = success_info.get("task_success_step"), success_info.get("total_steps")
            msg = f"SIM REPLAY: TASK SUCCESS at step {step}/{total}" if step and total else "SIM REPLAY: TASK SUCCESS"
        else:
            total = success_info.get("total_steps")
            msg = f"SIM REPLAY: TASK NOT COMPLETED after {total} steps" if total else "SIM REPLAY: TASK NOT COMPLETED"
        lines.append(msg); lines.append("")

    header = f"{'Metric':<7} {'Wt':>5} {'x0':>7}"
    for tag in tags:
        header += f" | {'Raw('+tag+')':>12} {'m('+tag+')':>9}"
    if n >= 2:
        for tag in tags[1:]:
            header += f" | {'D('+tag+'-'+tags[0]+')':>15}"
    lines.append(header)
    lines.append("-" * len(header))

    for key in METRIC_KEYS:
        row = f"{key:<7} {WEIGHTS[key]:>5.2f} {X0[key]:>7.4f}"
        navgs = {}
        for tag in tags:
            rd = float(np.mean(results[tag]["raw"][key]))
            nd = float(np.mean(results[tag]["norm"][key]))
            navgs[tag] = nd
            row += f" | {rd:>12.5f} {nd:>9.4f}"
        if n >= 2:
            for tag in tags[1:]:
                d = navgs[tag] - navgs[tags[0]]
                row += f" | {'+' if d>=0 else ''}{d:>14.4f}"
        lines.append(row)

    lines.append("-" * len(lines[-1]))

    _unified_rows = [("UNIFIED", "avg")]
    if not no_noMJE:
        _unified_rows.append(("noMJE", "avg_noMJE"))
    for label_str, getter in _unified_rows:
        row = f"{label_str:<7} {'':>5} {'':>7}"
        for tag in tags:
            row += f" | {'':>12} {results[tag][getter]:>9.4f}"
        if n >= 2:
            for tag in tags[1:]:
                d = results[tag][getter] - results[tags[0]][getter]
                row += f" | {'+' if d>=0 else ''}{d:>14.4f}"
        lines.append(row)

    return lines


def print_and_save_summary(out_dir, results, tags, task_name,
                           success_info=None, label="", no_noMJE=False):
    """Print and save summary for a specific comparison set."""
    os.makedirs(out_dir, exist_ok=True)
    lines = _summary_table(results, tags, success_info, no_noMJE=no_noMJE)

    header = f"  {label} COMPARISON SUMMARY" if label else "  COMPARISON SUMMARY"
    print("\n" + "=" * 80)
    print(header)
    print("=" * 80)
    for l in lines:
        print(f"  {l}")
    print("=" * 80)

    p = os.path.join(out_dir, "comparison_summary.txt")
    with open(p, "w") as f:
        f.write(f"# {label} Comparison Summary\n" if label else "# Comparison Summary\n")
        f.write(f"# Task: {task_name}\n")
        f.write(f"# Trajectories: {', '.join(tags)}\n\n")
        for l in lines:
            f.write(l + "\n")
    print(f"[OK] {p}")


# ═══════════════════════════════════════════════════════════════════
#  Build MuJoCo env
# ═══════════════════════════════════════════════════════════════════

def build_env(task_name, suite):
    B = get_benchmark(suite)()
    names = B.get_task_names()
    try:
        task_idx = names.index(task_name)
    except ValueError:
        task_idx = None
        for i, n in enumerate(names):
            if n.lower() == task_name.lower():
                task_idx = i; break
    if task_idx is None:
        raise ValueError(f"Task '{task_name}' not in suite '{suite}'")

    bddl_path = B.get_task_bddl_file_path(task_idx)
    print(f"[Info] bddl = {bddl_path}")

    env = ControlEnv(
        bddl_file_name=bddl_path, robots=["Panda"],
        controller="JOINT_POSITION", has_renderer=False,
        has_offscreen_renderer=False, use_camera_obs=False,
        horizon=1000, ignore_done=True, hard_reset=True,
    )
    model, data_sim = unwrap_mujoco(env.sim)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")

    qpos_adrs = []
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}")
        qpos_adrs.append(model.jnt_qposadr[jid])
    qpos_adrs = np.array(qpos_adrs, dtype=np.int32)

    return env, model, data_sim, shoulder_id, elbow_id, wrist_id, qpos_adrs


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate human-likeness metrics.\n"
                    "1-way: --rollout_npz only  →  eval_rollout/ (single trajectory)\n"
                    "2-way: --npz only  →  compare_human/ (demo vs human)\n"
                    "3-way: --npz + --sim_npz  →  compare_human/ + compare_sim/ + compare_all/"
    )
    ap.add_argument("--npz", default=None, help="Humanized .npz (joint_states_demo + joint_states_human)")
    ap.add_argument("--sim_npz", default=None, help="Optional humanized_sim.npz (joint_states_sim)")
    ap.add_argument("--rollout_npz", default=None,
                    help="Policy rollout .npz (joint_states_sim or joint_pos). "
                         "Single-trajectory mode: evaluates human-likeness without comparison.")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--out_dir", default="eval")
    ap.add_argument("--no_noMJE", action="store_true",
                    help="Suppress unified_noMJE plots and summary rows.")
    args = ap.parse_args()

    if args.npz is None and args.rollout_npz is None:
        ap.error("Must specify --npz or --rollout_npz (or both)")

    os.makedirs(args.out_dir, exist_ok=True)
    dt = 1.0 / args.control_freq

    # ── Single-trajectory mode (--rollout_npz only) ──
    if args.rollout_npz is not None and args.npz is None:
        rnpz = np.load(args.rollout_npz, allow_pickle=True)

        # Get joint states: accept both key names
        if "joint_states_sim" in rnpz:
            js_rollout = rnpz["joint_states_sim"].astype(np.float32)
        elif "joint_pos" in rnpz:
            js_rollout = rnpz["joint_pos"].astype(np.float32)
        else:
            raise KeyError(f"rollout_npz must have 'joint_states_sim' or 'joint_pos', got {list(rnpz.keys())}")

        # Get task name
        if "task_name" in rnpz:
            tn = rnpz["task_name"]
            task_name = tn.item() if hasattr(tn, "item") else str(tn)
        elif "task_description" in rnpz:
            td = rnpz["task_description"]
            task_name = (td.item() if hasattr(td, "item") else str(td)).replace(" ", "_")
        else:
            raise KeyError(f"rollout_npz must have 'task_name' or 'task_description'")

        # Success info
        success_info = None
        if "task_success" in rnpz:
            ts_val = rnpz["task_success"]
            task_success = bool(ts_val.item() if hasattr(ts_val, "item") else ts_val)
            tss = rnpz.get("task_success_step", None)
            step_val = int(tss.item()) if tss is not None and hasattr(tss, "item") else (int(tss) if tss is not None else None)
            if step_val == -1: step_val = None
            success_info = dict(task_success=task_success, task_success_step=step_val, total_steps=js_rollout.shape[0])
        elif "success" in rnpz:
            s_val = rnpz["success"]
            task_success = bool(s_val.item() if hasattr(s_val, "item") else s_val)
            success_info = dict(task_success=task_success, task_success_step=None, total_steps=js_rollout.shape[0])

        print(f"[Info] mode  = 1-way (single rollout)")
        print(f"[Info] task  = {task_name}")
        print(f"[Info] T_rollout={js_rollout.shape[0]}  dt={dt:.4f}s")
        if success_info:
            print(f"[Info] rollout: success={success_info.get('task_success','?')}  "
                  f"step={success_info.get('task_success_step','?')}/{success_info.get('total_steps','?')}")
        print()

        env, model, data_sim, sid, eid, wid, qadrs = build_env(task_name, args.suite)

        print(f"\n{'='*60}\n  Evaluating: Policy Rollout\n{'='*60}")
        raw, norm, uni, uni_nm, diag = evaluate_trajectory(
            js_rollout, model, data_sim, sid, eid, wid, qadrs, dt, label="rollout")
        T = js_rollout.shape[0]
        dir_out = os.path.join(args.out_dir, "eval_rollout")
        avg, avg_nm = save_results(dir_out, raw, norm, uni, uni_nm, diag, T,
                                    no_noMJE=args.no_noMJE)

        # Print summary
        print(f"\n{'='*60}")
        print(f"  ROLLOUT HUMAN-LIKENESS SUMMARY")
        print(f"{'='*60}")
        print(f"  Task:           {task_name}")
        if success_info:
            print(f"  Success:        {success_info.get('task_success','?')}")
        print(f"  Timesteps:      {T}")
        print(f"  Unified Score:  {avg:.4f}")
        if not args.no_noMJE:
            print(f"  Unified (no MJE): {avg_nm:.4f}")
        for key in METRIC_KEYS:
            print(f"  m_{key}:  {float(np.mean(norm[key])):.4f}  (raw_avg={float(np.mean(raw[key])):.6f})")
        print(f"{'='*60}")

        env.close()
        print(f"\n[Done] All outputs -> {args.out_dir}/eval_rollout/")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    dt = 1.0 / args.control_freq

    # ── Load humanized NPZ ──
    npz = np.load(args.npz, allow_pickle=True)
    tn = npz["task_name"]
    task_name = tn.item() if hasattr(tn, "item") else str(tn)

    js_demo  = npz["joint_states_demo"].astype(np.float32)
    js_human = npz["joint_states_human"].astype(np.float32)

    # ── Load sim NPZ (optional, or from --rollout_npz) ──
    js_sim = None; success_info = None
    sim_npz_path = args.sim_npz or args.rollout_npz  # --rollout_npz can also serve as --sim_npz
    if sim_npz_path is not None:
        sim_npz = np.load(sim_npz_path, allow_pickle=True)
        if "joint_states_sim" in sim_npz:
            js_sim = sim_npz["joint_states_sim"].astype(np.float32)
        elif "joint_pos" in sim_npz:
            js_sim = sim_npz["joint_pos"].astype(np.float32)
        else:
            raise KeyError(f"sim_npz must have 'joint_states_sim' or 'joint_pos', got {list(sim_npz.keys())}")
        # success info
        if "task_success" in sim_npz:
            ts_val = sim_npz["task_success"]
            task_success = bool(ts_val.item() if hasattr(ts_val, "item") else ts_val)
            tss = sim_npz.get("task_success_step", None)
            step_val = int(tss.item()) if tss is not None and hasattr(tss, "item") else (int(tss) if tss is not None else None)
            if step_val == -1: step_val = None
            success_info = dict(task_success=task_success, task_success_step=step_val, total_steps=js_sim.shape[0])
        else:
            success_info = load_success_info(sim_npz_path)
        if success_info is None:
            success_info = load_success_info(args.npz)

    has_sim = js_sim is not None
    mode = "3-way" if has_sim else "2-way"
    print(f"[Info] task  = {task_name}")
    print(f"[Info] mode  = {mode}")
    print(f"[Info] T_demo={js_demo.shape[0]}  T_human={js_human.shape[0]}"
          + (f"  T_sim={js_sim.shape[0]}" if has_sim else "") + f"  dt={dt:.4f}s")
    if success_info:
        print(f"[Info] sim: success={success_info.get('task_success','?')}  "
              f"step={success_info.get('task_success_step','?')}/{success_info.get('total_steps','?')}")
    print()

    # ── Build env ──
    env, model, data_sim, sid, eid, wid, qadrs = build_env(task_name, args.suite)

    # ── Evaluate all trajectories ──
    trajs = [("demo", js_demo, "Original Demo"), ("human", js_human, "Humanized")]
    if has_sim:
        trajs.append(("sim", js_sim, "Sim Replay"))

    results = {}
    for tag, js, desc in trajs:
        print(f"\n{'='*60}\n  Evaluating: {desc} (joint_states_{tag})\n{'='*60}")
        raw, norm, uni, uni_nm, diag = evaluate_trajectory(
            js, model, data_sim, sid, eid, wid, qadrs, dt, label=tag)
        T = js.shape[0]
        dir_out = os.path.join(args.out_dir, f"eval_{tag}")
        ref_kw = {}
        if tag != "demo" and "demo" in results:
            ref_kw = dict(ref_norm=results["demo"]["norm"],
                          ref_unified=results["demo"]["unified"],
                          ref_unified_noMJE=results["demo"]["unified_noMJE"],
                          ref_T=results["demo"]["T"], ref_label="Demo")
        avg, avg_nm = save_results(dir_out, raw, norm, uni, uni_nm, diag, T,
                                    no_noMJE=args.no_noMJE, **ref_kw)
        results[tag] = dict(raw=raw, norm=norm, unified=uni, unified_noMJE=uni_nm,
                            diag=diag, T=T, avg=avg, avg_noMJE=avg_nm)

    # ── Comparison sets ──
    print(f"\n{'='*60}\n  Generating comparison plots\n{'='*60}")

    # Always: compare_human  (demo vs human)
    cmp_human_dir = os.path.join(args.out_dir, "compare_human")
    save_comparison(cmp_human_dir, results, ["demo", "human"],
                    no_noMJE=args.no_noMJE)
    print_and_save_summary(cmp_human_dir, results, ["demo", "human"],
                           task_name, label="HUMAN vs DEMO",
                           no_noMJE=args.no_noMJE)

    if has_sim:
        # compare_sim  (demo vs sim)
        cmp_sim_dir = os.path.join(args.out_dir, "compare_sim")
        save_comparison(cmp_sim_dir, results, ["demo", "sim"], success_info,
                        no_noMJE=args.no_noMJE)
        print_and_save_summary(cmp_sim_dir, results, ["demo", "sim"],
                               task_name, success_info, label="SIM vs DEMO",
                               no_noMJE=args.no_noMJE)

        # compare_all  (demo vs human vs sim)
        cmp_all_dir = os.path.join(args.out_dir, "compare_all")
        save_comparison(cmp_all_dir, results, ["demo", "human", "sim"], success_info,
                        no_noMJE=args.no_noMJE)
        print_and_save_summary(cmp_all_dir, results, ["demo", "human", "sim"],
                               task_name, success_info, label="ALL 3-WAY",
                               no_noMJE=args.no_noMJE)

    # ── Per-joint diagnostics printout ──
    tags = list(results.keys())
    print(f"\n  SOAq PER-JOINT (avg squared error, rad^2):")
    for jn, key in [("J1","soaq_j1"),("J2","soaq_j2"),("J4","soaq_j4")]:
        vals = {tag: np.mean(results[tag]["diag"][key]) for tag in tags}
        parts = [f"{tag}={v:.4f} ({np.sqrt(v)*180/np.pi:.1f} deg)" for tag, v in vals.items()]
        best = min(vals, key=vals.get)
        print(f"    {jn}:  " + "  ".join(parts) + f"  <-- {best} best")

    print(f"\n  HJL PER-JOINT (avg violation):")
    for j in range(6):
        lo, hi = HUMAN_LIMITS_DEG[j]
        parts = []
        for tag in tags:
            col = results[tag]["diag"]["hjl_per"][:, j]
            parts.append(f"{tag}={np.mean(col):.4f}rad ({100*np.count_nonzero(col)/results[tag]['T']:.0f}%)")
        print(f"    J{j+1} [{lo:>4d},{hi:>4d} deg]:  " + "  ".join(parts))

    env.close()

    print(f"\n[Done] All outputs -> {args.out_dir}/")
    print(f"  +-- eval_demo/")
    print(f"  +-- eval_human/")
    if has_sim:
        print(f"  +-- eval_sim/")
    print(f"  +-- compare_human/    (demo vs human)")
    if has_sim:
        print(f"  +-- compare_sim/      (demo vs sim)")
        print(f"  +-- compare_all/      (demo vs human vs sim)")


if __name__ == "__main__":
    main()
