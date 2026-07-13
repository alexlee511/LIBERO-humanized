# A_preprocess_human_demo_base.py
# ──────────────────────────────────────────────────────────────
# Simplified humanization preprocessor (base)
#
# Stripped-down version of v14:
#   NO Phase 0  — No approach detection / critical phases
#   NO Phase 1a — No 3-tier deviation clamp
#   NO Phase 2  — No sequential delta capping
#
# Pipeline:
#   Phase 1 — Per-frame null-space projection (via projector)
#   Phase 3 — Jerk-minimizing Gaussian smoothing + TCP position IK
#
# Use with projectors: v20, v21, v22, v23, v26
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

JERK_SMOOTH_SIGMA  = 1.5
JERK_SMOOTH_PASSES = 2
JERK_DELTA_CAP_DEG = 7.0   # max delta/frame during smoothing re-cap


# ═══════════════════════════════════════════════════════════════
#  Projector import
# ═══════════════════════════════════════════════════════════════

PROJECTOR_MODULES = {
    20: "A_elbow_projector_20",
    21: "A_elbow_projector_21",
    22: "A_elbow_projector_22",
    23: "A_elbow_projector_23",
    26: "A_elbow_projector_26",
    25: "A_elbow_projector_25",
    27: "A_elbow_projector_27",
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
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Simplified humanization preprocessor (base)")

    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", default="humanized_demos")
    ap.add_argument("--out_name", default=None)
    ap.add_argument("--projector", type=int, default=21,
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

    # Jerk smoothing (Phase 3)
    ap.add_argument("--smooth_jerk", action="store_true", default=True)
    ap.add_argument("--no_smooth_jerk", dest="smooth_jerk",
                    action="store_false")
    ap.add_argument("--jerk_sigma", type=float, default=JERK_SMOOTH_SIGMA)
    ap.add_argument("--jerk_passes", type=int, default=JERK_SMOOTH_PASSES)
    ap.add_argument("--jerk_delta_cap_deg", type=float,
                    default=JERK_DELTA_CAP_DEG)

    args = ap.parse_args()

    # ─── Setup ───
    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Preprocessor BASE + Projector v{args.projector}")
    print(f"[Info] w_temporal={args.w_temporal}, w_posture={args.w_posture}")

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

    robot_lo = projector.robot_lo
    robot_hi = projector.robot_hi
    I3 = np.eye(3)
    I7 = np.eye(7)

    def _jac_pos(body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, projector.dof_adrs]

    # ─── Pre-compute TCP position targets ───
    tcp_targets = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        tcp_targets[t] = data.xpos[tcp_id].copy()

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
            return_debug=True, approach_blend=0.0,
        )
        q_human[t] = qpos_new[:7].astype(np.float32)
        _dt_frame = time.time() - _t_frame

        if t % 50 == 0 or t < 3:
            print(f"  t={t}/{T}  TCP_err={dbg['tcp_err']:.5f}  "
                  f"ori_err={dbg.get('ori_err_deg', 0.0):.2f}°"
                  f"  frame_time={_dt_frame*1000:.1f}ms",
                  flush=True)

    print(f"[Phase 1] Done ({time.time()-t0:.1f}s)")

    # ══════════════════════════════════════════════════════════
    #  Phase 3 — Jerk-minimizing Gaussian smoothing + TCP IK
    # ══════════════════════════════════════════════════════════
    if args.smooth_jerk:
        JERK_SIGMA  = args.jerk_sigma
        JERK_PASSES = args.jerk_passes
        JERK_DELTA_CAP = np.deg2rad(args.jerk_delta_cap_deg)
        print(f"[Phase 3] Jerk-minimizing smoothing "
              f"(sigma={JERK_SIGMA}, passes={JERK_PASSES}) ...")
        t0_jerk = time.time()

        d3_before = np.diff(q_human, n=3, axis=0)
        raw_jerk_before = np.mean(d3_before**2)

        q_smooth = q_human.copy()

        for pass_i in range(JERK_PASSES):
            # Step 1: Gaussian smooth each joint
            q_gauss = q_smooth.copy()
            for j in range(7):
                q_gauss[:, j] = _gaussian_smooth(q_smooth[:, j], JERK_SIGMA)
            q_gauss = np.clip(q_gauss, robot_lo, robot_hi)

            # Step 2: Sequential re-cap + box-constrained TCP position IK
            t0_ik = time.time()
            for t in range(1, T):
                delta = q_gauss[t] - q_smooth[t - 1]
                max_ratio = np.max(np.abs(delta) / JERK_DELTA_CAP)
                if max_ratio > 1.0:
                    delta = delta / max_ratio
                qa = np.clip(q_smooth[t - 1] + delta, robot_lo, robot_hi)

                box_lo_t = np.maximum(q_smooth[t - 1] - JERK_DELTA_CAP,
                                      robot_lo)
                box_hi_t = np.minimum(q_smooth[t - 1] + JERK_DELTA_CAP,
                                      robot_hi)
                q_target_t = qa.copy()

                # Position-only IK within box (30 iters per frame)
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

            d3_pass = np.diff(q_smooth, n=3, axis=0)
            jerk_pass = np.mean(d3_pass**2)
            dq_pass = np.abs(np.diff(q_smooth, axis=0))
            print(f"  [Phase 3] Pass {pass_i}: "
                  f"jerk {raw_jerk_before:.6f} → {jerk_pass:.6f} "
                  f"({100*(jerk_pass - raw_jerk_before)/max(raw_jerk_before, 1e-12):+.1f}%), "
                  f"max_delta={np.degrees(dq_pass.max()):.2f}°, "
                  f"IK={time.time()-t0_ik:.1f}s", flush=True)

        q_human = q_smooth

        # Final Phase 3 stats
        d3_after = np.diff(q_human, n=3, axis=0)
        raw_jerk_after = np.mean(d3_after**2)
        dq_final = np.abs(np.diff(q_human, axis=0))
        tcp_errs = []
        for t in range(1, T):
            data.qpos[:] = 0.0
            data.qpos[:7] = q_human[t]
            mujoco.mj_fwdPosition(model, data)
            tcp_errs.append(
                float(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id])))
        tcp_errs = np.array(tcp_errs)
        print(f"[Phase 3] Done ({time.time()-t0_jerk:.1f}s)")
        print(f"[Phase 3] Raw jerk: {raw_jerk_before:.6f} → "
              f"{raw_jerk_after:.6f} "
              f"({100*(raw_jerk_after - raw_jerk_before)/max(raw_jerk_before, 1e-12):+.1f}%)")
        print(f"[Phase 3] Max delta: {np.degrees(dq_final.max()):.2f}°")
        print(f"[Phase 3] TCP err: max={tcp_errs.max()*1000:.3f}mm "
              f"mean={tcp_errs.mean()*1000:.3f}mm")
    else:
        print("[Phase 3] SKIPPED (--no_smooth_jerk)")
        tcp_errs = np.zeros(T - 1)
        dq_final = np.abs(np.diff(q_human, axis=0))
        # Compute TCP errors for save
        for t in range(1, T):
            data.qpos[:] = 0.0
            data.qpos[:7] = q_human[t]
            mujoco.mj_fwdPosition(model, data)
            tcp_errs[t - 1] = float(
                np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id]))
        tcp_errs = np.array(tcp_errs)

    # ══════════════════════════════════════════════════════════
    #  Save
    # ══════════════════════════════════════════════════════════
    approach_blend = np.zeros(T, dtype=np.float32)  # no approach detection
    tcp_speed = np.zeros(T, dtype=np.float32)
    pause_blend = np.zeros(T, dtype=np.float32)

    np.savez(
        out_npz,
        task_name=task_name,
        demo_idx=args.demo_idx,
        joint_states_demo=q_demo,
        joint_states_human=q_human,
        gripper_commands_demo=gripper_cmds,
        gripper_commands_human=gripper_cmds.copy(),
        approach_blend=approach_blend,
        tcp_speed=tcp_speed,
        pause_blend=pause_blend,
    )

    # ─── Debug file ───
    with open(out_dbg, "w") as f:
        f.write(f"# Preprocessor BASE + Projector v{args.projector}\n")
        f.write(f"# w_temporal={args.w_temporal} w_posture={args.w_posture}\n")
        f.write(f"# T={T}\n")
        f.write(f"# TCP_err: max={tcp_errs.max()*1000:.3f}mm "
                f"mean={tcp_errs.mean()*1000:.3f}mm\n")
        f.write(f"# Max_delta_final: {np.degrees(dq_final.max()):.2f}°\n\n")
        for t in range(T):
            f.write(f"t={t:04d} "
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
