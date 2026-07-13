#!/usr/bin/env python3
"""
A_diagnose_soaq.py — Deep diagnostic for SOAq metric, especially J2 component.

Why does the demo get a high SOAq score even though the elbow hangs high?

This script dumps per-frame:
  - geo_th2 (actual polar angle of upper arm from +z)
  - soe_th2 (Soechting-predicted polar angle)
  - the squared error (geo_th2 - soe_th2)²
  - the Soechting inputs: r_cm, phi, chi
  - q_eu (predicted upper-arm elevation)
  - physical elbow z position vs shoulder z

Usage:
    python A_diagnose_soaq.py \
        --npz humanized_demo/KITCHEN_SCENE3_..._humanized.npz \
        --suite libero_10 \
        --out_dir diagnose_soaq_demo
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
#  Constants (same as evaluation script)
# ═══════════════════════════════════════════════════════════════

L_UPPER = 0.316
L_FORE  = 0.384
L_TOTAL = L_UPPER + L_FORE

def mujoco_to_medical(v):
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)

def medical_to_mujoco(v):
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Soechting prediction (returns more detail than eval script)
# ═══════════════════════════════════════════════════════════════

def soechting_detail(S, W):
    """Return full diagnostic info for one frame."""
    v_muj = W - S
    v_med = mujoco_to_medical(v_muj)

    r_actual = np.linalg.norm(v_med)
    if r_actual < 1e-8:
        return None

    r_cm = r_actual * (0.6 / L_TOTAL) * 100.0

    phi_deg = np.arctan2(v_med[1], -v_med[2]) * 180.0 / np.pi
    chi_deg = np.arcsin(np.clip(v_med[0] / r_actual, -1, 1)) * 180.0 / np.pi

    q_eu = -4.0 + 1.10 * r_cm + 0.90 * phi_deg
    q_yu = 13.2 + 0.86 * chi_deg + 0.11 * phi_deg

    q_eu_r = np.deg2rad(q_eu)
    q_yu_r = np.deg2rad(q_yu)

    lu_med = np.array([
        np.sin(q_eu_r) * np.sin(q_yu_r),
        np.sin(q_eu_r) * np.cos(q_yu_r),
        -np.cos(q_eu_r),
    ])
    lu_muj = medical_to_mujoco(lu_med)
    P_elbow_pred = S + L_UPPER * lu_muj

    # Predicted geometric angles (same computation as eval script)
    soe_th1 = np.arctan2(lu_muj[1], lu_muj[0])
    soe_th2 = np.arccos(np.clip(lu_muj[2], -1, 1))

    # Elbow flexion for predicted
    v1_pred = P_elbow_pred - S
    v2_pred = W - P_elbow_pred
    n1, n2 = np.linalg.norm(v1_pred), np.linalg.norm(v2_pred)
    if n1 > 1e-8 and n2 > 1e-8:
        soe_th4 = -np.arccos(np.clip(np.dot(v1_pred, v2_pred) / (n1 * n2), -1, 1))
    else:
        soe_th4 = 0.0

    return {
        "r_actual": r_actual,
        "r_cm": r_cm,
        "phi_deg": phi_deg,
        "chi_deg": chi_deg,
        "q_eu_deg": q_eu,
        "q_yu_deg": q_yu,
        "soe_th1": soe_th1,
        "soe_th2": soe_th2,
        "soe_th4": soe_th4,
        "P_elbow_pred": P_elbow_pred,
        "v_med": v_med,
    }


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--out_dir", default="diagnose_soaq")
    parser.add_argument("--key", default="joint_states_demo",
                        help="Which key to analyse (joint_states_demo or joint_states_human)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── load data ──
    npz = np.load(args.npz)
    joint_states = npz[args.key]
    T = joint_states.shape[0]
    print(f"Loaded {args.key}: {T} frames")

    # ── build env ──
    task_name = "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)
    print(f"[Info] bddl = {bddl_path}")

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
    model = sim.model
    data  = sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data

    ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]
    qpos_adrs = []
    dof_adrs  = []
    for jn in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qpos_adrs.append(model.jnt_qposadr[jid])
        dof_adrs.append(model.jnt_dofadr[jid])
    qpos_adrs = np.array(qpos_adrs)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")

    # ── per-frame analysis ──
    results = []

    for t in range(T):
        q = joint_states[t]
        data.qpos[qpos_adrs] = q
        mujoco.mj_forward(model, data)

        S = data.xpos[shoulder_id].copy()
        E_act = data.xpos[elbow_id].copy()
        W = data.xpos[wrist_id].copy()

        # Actual geometric angles
        ua = E_act - S
        ua_norm = np.linalg.norm(ua)
        if ua_norm > 1e-8:
            ua_dir = ua / ua_norm
            geo_th1 = np.arctan2(ua_dir[1], ua_dir[0])
            geo_th2 = np.arccos(np.clip(ua_dir[2], -1, 1))  # polar from +z
        else:
            geo_th1, geo_th2 = 0.0, 0.0

        fa = W - E_act
        fa_norm = np.linalg.norm(fa)
        if ua_norm > 1e-8 and fa_norm > 1e-8:
            geo_th4 = -np.arccos(np.clip(np.dot(ua, fa) / (ua_norm * fa_norm), -1, 1))
        else:
            geo_th4 = 0.0

        # Soechting prediction
        info = soechting_detail(S, W)
        if info is None:
            continue

        soe_th1 = info["soe_th1"]
        soe_th2 = info["soe_th2"]
        soe_th4 = info["soe_th4"]

        err_j1 = (geo_th1 - soe_th1) ** 2
        err_j2 = (geo_th2 - soe_th2) ** 2
        err_j4 = (geo_th4 - soe_th4) ** 2
        soaq_total = (err_j1 + err_j2 + err_j4) / 3.0

        results.append({
            "t": t,
            "q1_raw_deg": np.rad2deg(q[0]),
            "q2_raw_deg": np.rad2deg(q[1]),
            "q4_raw_deg": np.rad2deg(q[3]),
            "geo_th1_deg": np.rad2deg(geo_th1),
            "geo_th2_deg": np.rad2deg(geo_th2),
            "geo_th4_deg": np.rad2deg(geo_th4),
            "soe_th1_deg": np.rad2deg(soe_th1),
            "soe_th2_deg": np.rad2deg(soe_th2),
            "soe_th4_deg": np.rad2deg(soe_th4),
            "err_j1": err_j1,
            "err_j2": err_j2,
            "err_j4": err_j4,
            "soaq_total": soaq_total,
            "r_cm": info["r_cm"],
            "phi_deg": info["phi_deg"],
            "chi_deg": info["chi_deg"],
            "q_eu_deg": info["q_eu_deg"],
            "q_yu_deg": info["q_yu_deg"],
            "elbow_z_act": E_act[2],
            "elbow_z_pred": info["P_elbow_pred"][2],
            "shoulder_z": S[2],
            "elbow_above_shoulder": 1 if E_act[2] > S[2] else 0,
        })

    env.close()

    # ── write CSV ──
    csv_path = os.path.join(args.out_dir, "soaq_diagnostic.csv")
    fields = list(results[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    print(f"Saved {csv_path}")

    # ── summary statistics ──
    arr = {k: np.array([r[k] for r in results]) for k in fields}

    summary_path = os.path.join(args.out_dir, "soaq_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"# SOAq Diagnostic Summary for {args.key}\n")
        f.write(f"# Frames: {T}\n\n")

        f.write("## Average per-joint squared errors (raw SOAq components)\n")
        f.write(f"  err_j1 (yaw):          {np.mean(arr['err_j1']):.6f}  rad²\n")
        f.write(f"  err_j2 (polar/elev):   {np.mean(arr['err_j2']):.6f}  rad²\n")
        f.write(f"  err_j4 (elbow flex):   {np.mean(arr['err_j4']):.6f}  rad²\n")
        f.write(f"  SOAq total mean:       {np.mean(arr['soaq_total']):.6f}  rad²\n")
        f.write(f"  SOAq x0 = 0.34\n\n")

        f.write("## Angle comparison (degrees, time-averaged)\n")
        f.write(f"  geo_th2 mean: {np.mean(arr['geo_th2_deg']):.2f}°  "
                f"(actual polar from +z)\n")
        f.write(f"  soe_th2 mean: {np.mean(arr['soe_th2_deg']):.2f}°  "
                f"(Soechting predicted polar)\n")
        f.write(f"  |diff| mean: {np.mean(np.abs(arr['geo_th2_deg'] - arr['soe_th2_deg'])):.2f}°\n\n")

        f.write(f"  geo_th1 mean: {np.mean(arr['geo_th1_deg']):.2f}°  (actual yaw)\n")
        f.write(f"  soe_th1 mean: {np.mean(arr['soe_th1_deg']):.2f}°  (Soechting yaw)\n")
        f.write(f"  |diff| mean: {np.mean(np.abs(arr['geo_th1_deg'] - arr['soe_th1_deg'])):.2f}°\n\n")

        f.write(f"  geo_th4 mean: {np.mean(arr['geo_th4_deg']):.2f}°  (actual elbow flex)\n")
        f.write(f"  soe_th4 mean: {np.mean(arr['soe_th4_deg']):.2f}°  (Soechting elbow flex)\n")
        f.write(f"  |diff| mean: {np.mean(np.abs(arr['geo_th4_deg'] - arr['soe_th4_deg'])):.2f}°\n\n")

        f.write("## Soechting inputs (time-averaged)\n")
        f.write(f"  r_cm:    {np.mean(arr['r_cm']):.2f}\n")
        f.write(f"  phi:     {np.mean(arr['phi_deg']):.2f}°\n")
        f.write(f"  chi:     {np.mean(arr['chi_deg']):.2f}°\n")
        f.write(f"  q_eu:    {np.mean(arr['q_eu_deg']):.2f}°\n")
        f.write(f"  q_yu:    {np.mean(arr['q_yu_deg']):.2f}°\n\n")

        f.write("## Elbow height\n")
        f.write(f"  Shoulder z mean:     {np.mean(arr['shoulder_z']):.4f} m\n")
        f.write(f"  Elbow z act mean:    {np.mean(arr['elbow_z_act']):.4f} m\n")
        f.write(f"  Elbow z pred mean:   {np.mean(arr['elbow_z_pred']):.4f} m\n")
        f.write(f"  Frames elbow > shoulder: {np.sum(arr['elbow_above_shoulder'])}/{T}\n\n")

        # First half vs second half
        mid = T // 2
        f.write("## First half (t=0..{}) vs Second half (t={}..{}):\n".format(mid-1, mid, T-1))
        for label, sl in [("1st half", slice(0, mid)), ("2nd half", slice(mid, T))]:
            f.write(f"\n  --- {label} ---\n")
            f.write(f"  err_j1: {np.mean(arr['err_j1'][sl]):.6f}\n")
            f.write(f"  err_j2: {np.mean(arr['err_j2'][sl]):.6f}\n")
            f.write(f"  err_j4: {np.mean(arr['err_j4'][sl]):.6f}\n")
            f.write(f"  SOAq:   {np.mean(arr['soaq_total'][sl]):.6f}\n")
            f.write(f"  geo_th2: {np.mean(arr['geo_th2_deg'][sl]):.2f}°  "
                    f"soe_th2: {np.mean(arr['soe_th2_deg'][sl]):.2f}°  "
                    f"|diff|: {np.mean(np.abs(arr['geo_th2_deg'][sl] - arr['soe_th2_deg'][sl])):.2f}°\n")
            f.write(f"  elbow_z_act: {np.mean(arr['elbow_z_act'][sl]):.4f}  "
                    f"elbow_z_pred: {np.mean(arr['elbow_z_pred'][sl]):.4f}\n")
            f.write(f"  phi: {np.mean(arr['phi_deg'][sl]):.2f}°  "
                    f"q_eu: {np.mean(arr['q_eu_deg'][sl]):.2f}°\n")

    with open(summary_path) as f:
        print(f.read())

    # ── plots ──

    time = arr["t"]

    # Plot 1: geo_th2 vs soe_th2
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)

    ax = axes[0]
    ax.plot(time, arr["geo_th2_deg"], label="geo_th2 (actual)", linewidth=1.5)
    ax.plot(time, arr["soe_th2_deg"], label="soe_th2 (Soechting)", linewidth=1.5, linestyle="--")
    ax.set_ylabel("θ₂ (deg)")
    ax.set_title("J2: Polar angle from +z (upper-arm elevation)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(time, arr["geo_th1_deg"], label="geo_th1 (actual)", linewidth=1.5)
    ax.plot(time, arr["soe_th1_deg"], label="soe_th1 (Soechting)", linewidth=1.5, linestyle="--")
    ax.set_ylabel("θ₁ (deg)")
    ax.set_title("J1: Yaw angle")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(time, arr["geo_th4_deg"], label="geo_th4 (actual)", linewidth=1.5)
    ax.plot(time, arr["soe_th4_deg"], label="soe_th4 (Soechting)", linewidth=1.5, linestyle="--")
    ax.set_ylabel("θ₄ (deg)")
    ax.set_title("J4: Elbow flexion angle")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    ax.plot(time, arr["err_j1"], label="err_j1 (yaw)", linewidth=1)
    ax.plot(time, arr["err_j2"], label="err_j2 (polar)", linewidth=1.5, color="red")
    ax.plot(time, arr["err_j4"], label="err_j4 (elbow)", linewidth=1)
    ax.plot(time, arr["soaq_total"], label="SOAq (mean)", linewidth=2, color="black", linestyle="--")
    ax.set_ylabel("Squared error (rad²)")
    ax.set_xlabel("Frame")
    ax.set_title("Per-joint SOAq squared errors")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "soaq_angles_detail.png"), dpi=150)
    plt.close()
    print(f"Saved soaq_angles_detail.png")

    # Plot 2: Elbow z height
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax = axes[0]
    ax.plot(time, arr["elbow_z_act"], label="Actual elbow z", linewidth=1.5)
    ax.plot(time, arr["elbow_z_pred"], label="Soechting elbow z", linewidth=1.5, linestyle="--")
    ax.axhline(np.mean(arr["shoulder_z"]), color="gray", linestyle=":", label="Shoulder z")
    ax.set_ylabel("z (m)")
    ax.set_title("Elbow z-height: Actual vs Soechting prediction")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(time, arr["phi_deg"], label="φ (elevation from downward)", linewidth=1.5)
    ax.plot(time, arr["q_eu_deg"], label="q_eu (predicted UA elevation)", linewidth=1.5, linestyle="--")
    ax.set_ylabel("Degrees")
    ax.set_xlabel("Frame")
    ax.set_title("Soechting inputs / outputs: φ → q_eu")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "soaq_elbow_height.png"), dpi=150)
    plt.close()
    print(f"Saved soaq_elbow_height.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
