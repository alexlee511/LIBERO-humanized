#!/usr/bin/env python3
# A_rollout_human_likeness.py
"""
Standalone human-likeness evaluation pipeline for policy rollout .npz files.

Scans a folder of rollout .npz files (each containing joint_states_sim and
task_description), evaluates 5 human-likeness metrics (HJL, MJE, SOAq, SOAx,
EEA) per episode using FK-based Soechting analysis — no demo comparison needed.

Outputs per-episode CSVs, per-task aggregates, and suite-level summary plots.

Usage:
  python A_rollout_human_likeness.py \
    --rollout_dir /path/to/rollout_data/ \
    --suite libero_10 \
    --out_dir rollout_eval

  # Single file mode:
  python A_rollout_human_likeness.py \
    --rollout_npz /path/to/episode.npz \
    --suite libero_10 \
    --out_dir rollout_eval
"""

import argparse, os, sys, csv, glob, time
import numpy as np
import mujoco

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# ═══════════════════════════════════════════════════════════════════
#  Constants  (same as A_human_likeness_evaluate.py)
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

COLORS = {
    "HJL": "#4e79a7", "MJE": "#f28e2b", "SOAq": "#e15759",
    "SOAx": "#76b7b2", "EEA": "#59a14f", "UNIFIED": "#edc948",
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


def short_task_name(tn, maxlen=30):
    """Shorten task name for plot labels."""
    if len(tn) <= maxlen:
        return tn
    return tn[:maxlen - 3] + "..."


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
                        wrist_id, qpos_adrs, dt, label="", verbose=True):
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

        # Geometric angles from FK (for SOAq)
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

        # HJL
        hjl_total = 0.0
        for i in range(6):
            lo, hi = HUMAN_LIMITS_RAD[i]
            v = max(0.0, lo - q[i], q[i] - hi)
            hjl_per[t, i] = v; hjl_total += v
        raw["HJL"][t] = hjl_total

        # MJE
        if t >= 3:
            raw["MJE"][t] = compute_mje(joint_states[t-3:t+1], dt)

        # SOAq
        e1 = (geo_th1 - th1)**2; e2 = (geo_th2 - th2)**2; e4 = (geo_th4 - th4)**2
        soaq_j1[t], soaq_j2[t], soaq_j4[t] = e1, e2, e4
        raw["SOAq"][t] = (e1 + e2 + e4) / 3.0

        # SOAx, EEA
        raw["SOAx"][t] = compute_soax(P_elb_pred, P_elb_act)
        raw["EEA"][t]  = compute_eea(S, W, P_elb_act, P_elb_pred)
        elbow_z_act[t]  = P_elb_act[2]; elbow_z_pred[t] = P_elb_pred[2]

        if verbose and t % 100 == 0:
            print(f"  [{label}] t={t:04d}/{T}  "
                  f"HJL={raw['HJL'][t]:.4f}  MJE={raw['MJE'][t]:.6f}  "
                  f"SOAq={raw['SOAq'][t]:.4f}  SOAx={raw['SOAx'][t]:.4f}  "
                  f"EEA={raw['EEA'][t]:.4f}")

    norm = {k: logistic_normalize(raw[k], X0[k]) for k in METRIC_KEYS}
    unified = sum(WEIGHTS[k] * norm[k] for k in WEIGHTS)
    unified_noMJE = sum(WEIGHTS_NO_MJE[k] * norm[k] for k in WEIGHTS_NO_MJE)

    diag = dict(soaq_j1=soaq_j1, soaq_j2=soaq_j2, soaq_j4=soaq_j4,
                hjl_per=hjl_per, elbow_z_act=elbow_z_act, elbow_z_pred=elbow_z_pred)

    avg_u = float(np.mean(unified))
    avg_u_noMJE = float(np.mean(unified_noMJE))
    avg_norm = {k: float(np.mean(norm[k])) for k in METRIC_KEYS}

    return raw, norm, unified, unified_noMJE, diag, avg_u, avg_u_noMJE, avg_norm


# ═══════════════════════════════════════════════════════════════════
#  Save per-episode results
# ═══════════════════════════════════════════════════════════════════

def save_episode_results(out_dir, raw, norm, unified, unified_noMJE, T,
                         avg_u, avg_u_noMJE, avg_norm, success_info=None):
    os.makedirs(out_dir, exist_ok=True)

    # time_step_metrics.csv
    p = os.path.join(out_dir, "time_step_metrics.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"raw_{k}" for k in METRIC_KEYS]
                        + [f"m_{k}" for k in METRIC_KEYS] + ["unified"])
        for t in range(T):
            w.writerow([t] + [f"{raw[k][t]:.6f}" for k in METRIC_KEYS]
                            + [f"{norm[k][t]:.6f}" for k in METRIC_KEYS]
                            + [f"{unified[t]:.6f}"])

    # average_metrics.txt
    p = os.path.join(out_dir, "average_metrics.txt")
    with open(p, "w") as f:
        f.write("# Average normalised metric scores  (raw avg | x0 | norm avg)\n")
        for key in METRIC_KEYS:
            f.write(f"m_{key} = {avg_norm[key]:.6f}   "
                    f"(raw_avg={float(np.mean(raw[key])):.6f}  x0={X0[key]})\n")
        f.write(f"\nunified_score = {avg_u:.6f}\n")
        f.write(f"unified_noMJE = {avg_u_noMJE:.6f}\n")
        if success_info:
            f.write(f"\nsuccess = {success_info.get('task_success', '?')}\n")

    # average_unified.txt  (for compatibility with aggregate parsers)
    p = os.path.join(out_dir, "average_unified.txt")
    with open(p, "w") as f:
        f.write("# Average Unified Human-likeness Score\n")
        f.write(f"unified_score = {avg_u:.6f}\n")
        f.write(f"unified_noMJE = {avg_u_noMJE:.6f}\n")


# ═══════════════════════════════════════════════════════════════════
#  Build MuJoCo env for a task
# ═══════════════════════════════════════════════════════════════════

def match_task_to_benchmark(task_desc, benchmark):
    """Match a rollout task_description to benchmark task name.

    Rollout task_description: 'put both the alphabet soup and the tomato sauce in the basket'
    Benchmark name:           'LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket'
    """
    names = benchmark.get_task_names()
    desc_underscored = task_desc.replace(" ", "_")

    # 1. Exact match (unlikely but try)
    for i, n in enumerate(names):
        if n == desc_underscored:
            return i, n

    # 2. Benchmark name ends with the underscored description
    for i, n in enumerate(names):
        if n.endswith("_" + desc_underscored) or n.endswith(desc_underscored):
            return i, n

    # 3. Case-insensitive endswith
    desc_lower = desc_underscored.lower()
    for i, n in enumerate(names):
        if n.lower().endswith(desc_lower):
            return i, n

    # 4. Fallback: check if task_name (underscore version) is a substring
    for i, n in enumerate(names):
        if desc_lower in n.lower():
            return i, n

    raise ValueError(f"Cannot match task '{task_desc}' to any task in benchmark.\n"
                     f"  Available: {names}")


def build_env(task_name_full, bddl_path):
    """Build MuJoCo env for FK only (no renderer)."""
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
    model, data = unwrap_mujoco(env.sim)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")

    qpos_adrs = []
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}")
        qpos_adrs.append(model.jnt_qposadr[jid])
    qpos_adrs = np.array(qpos_adrs, dtype=np.int32)

    return env, model, data, shoulder_id, elbow_id, wrist_id, qpos_adrs


# ═══════════════════════════════════════════════════════════════════
#  Load one rollout NPZ
# ═══════════════════════════════════════════════════════════════════

def load_rollout_npz(path):
    """Load a rollout .npz and return (joint_states, task_desc, success_info)."""
    npz = np.load(path, allow_pickle=True)

    # Joint states
    if "joint_states_sim" in npz:
        js = npz["joint_states_sim"].astype(np.float32)
    elif "joint_pos" in npz:
        js = npz["joint_pos"].astype(np.float32)
    else:
        raise KeyError(f"No 'joint_states_sim' or 'joint_pos' in {path}")

    # Task description
    if "task_description" in npz:
        td = npz["task_description"]
        task_desc = td.item() if hasattr(td, "item") else str(td)
    elif "task_name" in npz:
        tn = npz["task_name"]
        task_desc = (tn.item() if hasattr(tn, "item") else str(tn)).replace("_", " ")
    else:
        raise KeyError(f"No 'task_description' or 'task_name' in {path}")

    # Success info
    success_info = {}
    for key_name, field in [("task_success", "task_success"),
                            ("success", "success")]:
        if key_name in npz:
            v = npz[key_name]
            success_info["task_success"] = bool(v.item() if hasattr(v, "item") else v)
            break

    if "task_success_step" in npz:
        v = npz["task_success_step"]
        step = int(v.item()) if hasattr(v, "item") else int(v)
        success_info["task_success_step"] = step if step != -1 else None

    success_info["total_steps"] = js.shape[0]

    return js, task_desc, success_info


# ═══════════════════════════════════════════════════════════════════
#  Aggregate plots
# ═══════════════════════════════════════════════════════════════════

def save_aggregate(agg_dir, all_rows, task_summaries, suite_name):
    """Generate suite-level aggregate outputs."""
    os.makedirs(agg_dir, exist_ok=True)

    N_tasks = len(task_summaries)
    N_total = len(all_rows)
    N_success = sum(1 for r in all_rows if r.get("success", 0) == 1)
    success_rate = (N_success / N_total * 100) if N_total else 0.0

    # ── 1. all_scores.csv ──
    csv_path = os.path.join(agg_dir, "all_scores.csv")
    fieldnames = (["task", "episode", "file"] + METRIC_KEYS +
                  ["UNIFIED", "noMJE", "success", "OVERALL", "T"])
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({
                k: (f"{row[k]:.6f}" if isinstance(row.get(k), float) and not np.isnan(row.get(k, float('nan')))
                    else str(row.get(k, "")))
                for k in fieldnames
            })
    print(f"[OK] {csv_path}")

    # ── 2. summary.txt ──
    summary_path = os.path.join(agg_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"# Rollout Human-Likeness Evaluation — {suite_name}\n")
        f.write(f"# Tasks: {N_tasks}, Total Episodes: {N_total}\n")
        f.write(f"# Success: {N_success}/{N_total} ({success_rate:.1f}%)\n\n")

        f.write(f"{'Metric':<10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}\n")
        f.write("-" * 52 + "\n")
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = np.array([r[key] for r in all_rows if not np.isnan(r.get(key, float('nan')))])
            if len(vals):
                f.write(f"{key:<10} {np.mean(vals):>10.4f} {np.std(vals):>10.4f} "
                        f"{np.min(vals):>10.4f} {np.max(vals):>10.4f}\n")
        f.write("-" * 52 + "\n")

        # Per-task breakdown
        f.write(f"\n{'='*60}\nPER-TASK BREAKDOWN\n{'='*60}\n\n")
        for ts in task_summaries:
            f.write(f"--- {ts['task']} ---\n")
            f.write(f"  Episodes: {ts['n_episodes']}, "
                    f"Success: {ts['n_success']}/{ts['n_episodes']} "
                    f"({ts['success_rate']:.1f}%)\n")
            for key in METRIC_KEYS + ["UNIFIED", "OVERALL"]:
                m = ts.get(f"mean_{key}", np.nan)
                s = ts.get(f"std_{key}", np.nan)
                if not np.isnan(m):
                    f.write(f"  {key:<10} {m:.4f} ± {s:.4f}\n")
            f.write("\n")
    print(f"[OK] {summary_path}")

    # ── 3. avg_score_bar.png ──
    bar_labels = METRIC_KEYS + ["UNIFIED", "noMJE"]
    means = [np.nanmean([r[k] for r in all_rows]) for k in bar_labels]
    stds = [np.nanstd([r[k] for r in all_rows]) for k in bar_labels]
    bar_colors = [COLORS.get(k, "#999999") for k in bar_labels]
    bar_colors[-1] = "#b07aa1"

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(bar_labels, means, yerr=stds, capsize=4,
                  color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, m, s in zip(bars, means, stds):
        y_top = bar.get_height() + s + 0.03
        ax.text(bar.get_x() + bar.get_width() / 2, y_top,
                f"{m:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Rollout Average Scores — {suite_name} "
                 f"({N_tasks} tasks, {N_total} episodes, SR={success_rate:.1f}%)", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "avg_score_bar.png"), dpi=150)
    plt.close(fig)
    print("[OK] avg_score_bar.png")

    # ── 4. score_distribution.png (box plot) ──
    fig, ax = plt.subplots(figsize=(12, 6))
    box_keys = METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]
    box_data = [[r[k] for r in all_rows if not np.isnan(r.get(k, float('nan')))] for k in box_keys]
    bp = ax.boxplot(box_data, tick_labels=box_keys, patch_artist=True, widths=0.5,
                    showmeans=False, showfliers=False)
    box_colors = [COLORS.get(k, "#999999") for k in box_keys]
    box_colors[-3] = "#edc948"
    box_colors[-2] = "#b07aa1"
    box_colors[-1] = "#ff9da7"
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    for i, vals in enumerate(box_data):
        if not vals:
            continue
        arr = np.array(vals)
        med = np.median(arr)
        ax.text(i + 1.28, med, f"med={med:.3f}", ha="left", va="center", fontsize=6.5)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Score Distribution — {suite_name} "
                 f"({N_total} episodes, SR={N_success}/{N_total}={success_rate:.1f}%)", fontsize=12)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "score_distribution.png"), dpi=150)
    plt.close(fig)
    print("[OK] score_distribution.png")

    # ── 5. per_task_unified.png ──
    task_names = [ts["task"] for ts in task_summaries]
    task_labels = [short_task_name(tn, 30) for tn in task_names]
    unified_means = [ts["mean_UNIFIED"] for ts in task_summaries]
    sr_vals = [ts["success_rate"] for ts in task_summaries]

    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    x = np.arange(N_tasks)
    bar_c = ["#59a14f" if sr >= 50 else "#edc948" if sr >= 20 else "#e15759" for sr in sr_vals]
    bars = ax.bar(x, unified_means, color=bar_c, edgecolor="black", linewidth=0.3, alpha=0.85)
    for bar, v, sr in zip(bars, unified_means, sr_vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}\n({sr:.0f}%)", ha="center", va="bottom", fontsize=7, fontweight="bold")
    mean_u = np.nanmean(unified_means)
    ax.axhline(mean_u, color="blue", linestyle="--", linewidth=1.2,
               label=f"mean unified={mean_u:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("UNIFIED Score", fontsize=11)
    ax.set_title(f"Per-Task UNIFIED Score — {suite_name} ({N_tasks} tasks)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_unified.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_unified.png")

    # ── 6. per_task_success.png ──
    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    sr_bars = [ts["success_rate"] for ts in task_summaries]
    bars = ax.bar(x, sr_bars, color="#4e79a7", edgecolor="black", linewidth=0.3, alpha=0.85)
    for bar, ts in zip(bars, task_summaries):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{ts['n_success']}/{ts['n_episodes']}", ha="center", va="bottom",
                fontsize=7, fontweight="bold")
    mean_sr = np.mean(sr_bars)
    ax.axhline(mean_sr, color="blue", linestyle="--", linewidth=1,
               label=f"mean SR={mean_sr:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"Task Success Rate — {suite_name} "
                 f"({N_success}/{N_total}={success_rate:.1f}%)", fontsize=13)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_success.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_success.png")

    # ── 7. per_task_overall.png ──
    overall_means = [ts["mean_OVERALL"] for ts in task_summaries]

    fig, ax = plt.subplots(figsize=(max(14, N_tasks * 1.4), 5))
    bars = ax.bar(x, overall_means, color="#4e79a7", edgecolor="black",
                  linewidth=0.3, alpha=0.85)
    for bar, v in zip(bars, overall_means):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    mean_ov = np.nanmean(overall_means)
    ax.axhline(mean_ov, color="blue", linestyle="--", linewidth=1.2,
               label=f"mean overall={mean_ov:.4f}")
    # Success-only unified mean
    succ_uni = [r["UNIFIED"] for r in all_rows if r.get("success", 0) == 1]
    if succ_uni:
        mean_su = np.mean(succ_uni)
        ax.axhline(mean_su, color="#edc948", linestyle="--", linewidth=1.2,
                   label=f"success unified mean={mean_su:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("Overall (Success × UNIFIED)", fontsize=11)
    ax.set_title(f"Per-Task Overall Score — {suite_name} "
                 f"(SR={success_rate:.1f}%)", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_overall.png"), dpi=150)
    plt.close(fig)
    print("[OK] per_task_overall.png")

    # ── 8. per_task_metric_scatter_panel.png ──
    scatter_keys = METRIC_KEYS + ["UNIFIED"]
    task_x = np.arange(N_tasks)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()
    for idx, key in enumerate(scatter_keys):
        ax = axes[idx]
        vals = [ts[f"mean_{key}"] for ts in task_summaries]
        ax.scatter(task_x, vals, s=30, alpha=0.7, color=COLORS.get(key, "#999"),
                   edgecolors="black", linewidths=0.3, zorder=3)
        mean_v = np.nanmean(vals)
        ax.axhline(mean_v, color="blue", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"mean={mean_v:.4f}")
        ax.set_xticks(task_x)
        ax.set_xticklabels(task_labels, rotation=45, fontsize=5, ha="right")
        ax.set_ylabel(key, fontsize=9)
        ax.set_title(f"{key}: μ={mean_v:.3f}±{np.nanstd(vals):.3f}", fontsize=10)
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=6, loc="lower right")
        ax.grid(True, alpha=0.3)
    if len(scatter_keys) < len(axes):
        axes[-1].axis("off")
    fig.suptitle(f"Per-Task Metric Scatter — {suite_name} ({N_tasks} tasks)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(agg_dir, "per_task_metric_scatter_panel.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[OK] per_task_metric_scatter_panel.png")

    # ── Print summary ──
    print(f"\n{'='*60}")
    print(f"  ROLLOUT EVALUATION AGGREGATE — {suite_name}")
    print(f"  Tasks: {N_tasks}, Episodes: {N_total}")
    print(f"  Success: {N_success}/{N_total} ({success_rate:.1f}%)")
    print(f"  Mean UNIFIED: {np.nanmean([r['UNIFIED'] for r in all_rows]):.4f}")
    print(f"  Mean OVERALL: {np.nanmean([r['OVERALL'] for r in all_rows]):.4f}")
    for key in METRIC_KEYS:
        print(f"  Mean m_{key}: {np.nanmean([r[key] for r in all_rows]):.4f}")
    print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Standalone human-likeness evaluation for policy rollout .npz files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--rollout_dir", type=str,
                     help="Directory containing rollout .npz files.")
    grp.add_argument("--rollout_npz", type=str,
                     help="Single rollout .npz file (single-episode mode).")

    ap.add_argument("--suite", type=str, default="libero_10",
                    help="LIBERO suite name (default: libero_10).")
    ap.add_argument("--control_freq", type=int, default=20,
                    help="Control frequency in Hz (default: 20).")
    ap.add_argument("--out_dir", type=str, default="rollout_eval",
                    help="Output directory (default: rollout_eval).")
    ap.add_argument("--save_episodes", action="store_true",
                    help="Save per-episode time-step CSVs (slower I/O).")
    ap.add_argument("--verbose", action="store_true",
                    help="Print per-timestep progress for each episode.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dt = 1.0 / args.control_freq

    # ── Collect NPZ files ──
    if args.rollout_npz:
        npz_files = [args.rollout_npz]
    else:
        npz_files = sorted(glob.glob(os.path.join(args.rollout_dir, "*.npz")))
    if not npz_files:
        print(f"[ERROR] No .npz files found in {args.rollout_dir or args.rollout_npz}")
        sys.exit(1)
    print(f"[Info] Found {len(npz_files)} .npz files")

    # ── Parse all files and group by task ──
    episodes_by_task = {}  # task_desc -> list of (npz_path, js, success_info)
    for path in npz_files:
        try:
            js, task_desc, success_info = load_rollout_npz(path)
        except (KeyError, Exception) as e:
            print(f"[WARN] Skipping {os.path.basename(path)}: {e}")
            continue
        if task_desc not in episodes_by_task:
            episodes_by_task[task_desc] = []
        episodes_by_task[task_desc].append((path, js, success_info))

    print(f"[Info] {len(episodes_by_task)} unique tasks, "
          f"{sum(len(v) for v in episodes_by_task.values())} total episodes")

    # ── Initialise benchmark ──
    B = get_benchmark(args.suite)()

    # ── Process each task ──
    all_rows = []
    task_summaries = []

    for task_idx_iter, (task_desc, episodes) in enumerate(sorted(episodes_by_task.items())):
        n_ep = len(episodes)
        print(f"\n{'='*70}")
        print(f"  Task {task_idx_iter+1}/{len(episodes_by_task)}: {task_desc} ({n_ep} episodes)")
        print(f"{'='*70}")

        # Match to benchmark
        try:
            bench_idx, bench_name = match_task_to_benchmark(task_desc, B)
        except ValueError as e:
            print(f"[ERROR] {e}")
            continue

        bddl_path = B.get_task_bddl_file_path(bench_idx)
        print(f"[Info] Matched: {bench_name} (idx={bench_idx})")

        # Build env once per task
        env, model, data, sid, eid, wid, qadrs = build_env(bench_name, bddl_path)

        task_rows = []
        t0 = time.time()

        for ep_i, (npz_path, js, success_info) in enumerate(episodes):
            fname = os.path.basename(npz_path)
            success = success_info.get("task_success", False)
            label = f"{task_desc[:20]}..ep{ep_i}"

            if not args.verbose:
                print(f"  [{ep_i+1}/{n_ep}] {fname}  (T={js.shape[0]}, "
                      f"success={success})", end="", flush=True)

            raw, norm, unified, unified_noMJE, diag, avg_u, avg_u_noMJE, avg_norm = \
                evaluate_trajectory(js, model, data, sid, eid, wid, qadrs, dt,
                                    label=label, verbose=args.verbose)

            T = js.shape[0]
            overall = (1.0 if success else 0.0) * avg_u

            # Build row
            row = {
                "task": task_desc,
                "episode": ep_i,
                "file": fname,
                "T": T,
                "success": 1 if success else 0,
                "UNIFIED": avg_u,
                "noMJE": avg_u_noMJE,
                "OVERALL": overall,
            }
            for key in METRIC_KEYS:
                row[key] = avg_norm[key]
            task_rows.append(row)
            all_rows.append(row)

            if not args.verbose:
                print(f"  → U={avg_u:.4f} O={overall:.4f}")

            # Save per-episode details
            if args.save_episodes:
                ep_dir = os.path.join(args.out_dir, "episodes",
                                      task_desc.replace(" ", "_")[:50],
                                      f"ep_{ep_i:03d}")
                save_episode_results(ep_dir, raw, norm, unified, unified_noMJE,
                                     T, avg_u, avg_u_noMJE, avg_norm, success_info)

        elapsed = time.time() - t0
        n_succ = sum(1 for r in task_rows if r["success"] == 1)

        # Task summary
        ts = {
            "task": task_desc,
            "bench_name": bench_name,
            "n_episodes": n_ep,
            "n_success": n_succ,
            "success_rate": (n_succ / n_ep * 100) if n_ep else 0.0,
        }
        for key in METRIC_KEYS + ["UNIFIED", "noMJE", "OVERALL"]:
            vals = [r[key] for r in task_rows if not np.isnan(r.get(key, float('nan')))]
            ts[f"mean_{key}"] = np.mean(vals) if vals else np.nan
            ts[f"std_{key}"] = np.std(vals) if vals else np.nan
        task_summaries.append(ts)

        print(f"\n  Task done in {elapsed:.1f}s — "
              f"SR={n_succ}/{n_ep} ({n_succ/n_ep*100:.1f}%), "
              f"mean UNIFIED={ts['mean_UNIFIED']:.4f}, "
              f"mean OVERALL={ts['mean_OVERALL']:.4f}")

        env.close()

    # ── Suite-level aggregate ──
    if len(task_summaries) == 0:
        print("[ERROR] No tasks evaluated successfully.")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  Generating aggregate outputs …")
    print(f"{'='*70}")
    agg_dir = os.path.join(args.out_dir, "aggregate")
    save_aggregate(agg_dir, all_rows, task_summaries, args.suite)

    print(f"\n[Done] All outputs → {args.out_dir}/")


if __name__ == "__main__":
    main()
