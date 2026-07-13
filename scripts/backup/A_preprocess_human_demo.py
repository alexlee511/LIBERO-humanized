# A_preprocess_human_demo.py
import argparse
import importlib
import os
import numpy as np
import h5py
import mujoco

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# -------------------------------------------------------
# Dynamic projector import
# -------------------------------------------------------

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
    """Dynamically import HumanElbowProjector from the chosen projector version."""
    if version not in PROJECTOR_MODULES:
        raise ValueError(f"Unknown projector version {version}. "
                         f"Available: {sorted(PROJECTOR_MODULES.keys())}")
    mod = importlib.import_module(PROJECTOR_MODULES[version])
    return mod.HumanElbowProjector


# -------------------------------------------------------
# Utilities
# -------------------------------------------------------

def infer_task_name_from_filename(hdf5_path: str):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        base = base[:-len("_demo.hdf5")]
    return base


def load_demo_joint_states(hdf5_path: str, demo_idx: int):
    with h5py.File(hdf5_path, "r") as f:
        demo = f["data"][f"demo_{demo_idx}"]
        q = np.array(demo["obs"]["joint_states"], dtype=np.float32)
    return q[:, :7]   # Panda arm only

def unwrap_mujoco(sim):
    model = sim.model
    data = sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data
    return model, data

def _rad2deg(rad: float) -> float:
    return float(rad) * 180.0 / np.pi
# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="humanized_demos")
    ap.add_argument("--projector", type=int, default=16,
                    choices=sorted(PROJECTOR_MODULES.keys()),
                    help="Projector version to use (default: 16)")
    ap.add_argument("--lam", type=float, default=5.0,
                    help="Min-jerk proximity weight (v11 only; higher → less smoothing)")
    ap.add_argument("--sg_window", type=int, default=11,
                    help="Savitzky-Golay window length, odd (v11 only)")
    ap.add_argument("--out_name", type=str, default=None,
                    help="Override output base name (e.g., 'humanized' → humanized.npz, "
                         "humanized_debug.txt, humanized_joint_angle.txt). "
                         "If None, uses '{task_name}_demo_{idx}_humanized'.")
    args = ap.parse_args()

    HumanElbowProjector = load_projector_class(args.projector)
    print(f"[Info] Using projector v{args.projector} ({PROJECTOR_MODULES[args.projector]})")
    HAS_SMOOTH = hasattr(HumanElbowProjector, 'smooth_trajectory')

    task_name = infer_task_name_from_filename(args.hdf5)

    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.out_name:
        out_base = args.out_name
    else:
        out_base = f"{task_name}_demo_{args.demo_idx}_humanized"
    out_path = os.path.join(args.out_dir, f"{out_base}.npz")
    debug_txt_path = os.path.join(args.out_dir, f"{out_base}_debug.txt")
    debug_f = open(debug_txt_path, "w")

    joint_txt_path = os.path.join(args.out_dir, f"{out_base}_joint_angle.txt")
    joint_f = open(joint_txt_path, "w")

    joint_f.write("# t  joint1  joint2  joint3  joint4  joint5  joint6  joint7\n")

    def fmt(v):
        return f"[{v[0]:+.5f} {v[1]:+.5f} {v[2]:+.5f}]"
    # ---------------------------------------------------
    # Build env
    # ---------------------------------------------------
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
    # model = sim.model
    # data = sim.data

    # ---------------------------------------------------
    # Human-like elbow projector (v4)
    # ---------------------------------------------------
    model, data = unwrap_mujoco(sim)
    projector = HumanElbowProjector(
        arm_joint_names=[
            "robot0_joint1","robot0_joint2","robot0_joint3",
            "robot0_joint4","robot0_joint5","robot0_joint6","robot0_joint7"
        ],
        shoulder_body="robot0_link2",
        elbow_body="robot0_link4",
        wrist_body="robot0_link6",
    )
    projector.bind(sim)

    # ---------------------------------------------------
    # Load demo
    # ---------------------------------------------------
    q_demo = load_demo_joint_states(args.hdf5, args.demo_idx)
    print("[Info] demo shape:", q_demo.shape)

    q_human = []
    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    # wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link7")
    wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")


    # ---------------------------------------------------
    # Process each timestep
    # ---------------------------------------------------
    for t, q in enumerate(q_demo):
        # Set demo posture
        data.qpos[:7] = q
        model, data = unwrap_mujoco(sim)
        mujoco.mj_forward(model, data)

        # --- Human-like projection (WORLD-based) ---
        qpos_new, dbg = projector.project(
            (model, data),
            qpos_in=q,                  # ← 只塞一次
            return_debug=True,
        )
        

        q_human.append(qpos_new[:7].astype(np.float32))
        
        # data.qpos[:] = 0.0
        # data.qpos[:7] = q
        # mujoco.mj_forward(model, data)

        demo_shoulder = data.xpos[shoulder_id].copy()
        demo_elbow    = data.xpos[elbow_id].copy()
        demo_wrist    = data.xpos[wrist_id].copy()
        demo_tcp      = data.xpos[tcp_id].copy()  # Panda TCP

        # ============================
        # HUMAN pose (WORLD positions)
        # ============================
        data.qpos[:] = 0.0
        data.qpos[:7] = qpos_new[:7]
        mujoco.mj_forward(model, data)

        human_shoulder = data.xpos[shoulder_id].copy()
        human_elbow    = data.xpos[elbow_id].copy()
        human_wrist    = data.xpos[wrist_id].copy()
        human_tcp      = data.xpos[tcp_id].copy()

        # ============================
        # Print comparison
        # ============================
        debug_f.write(f"\n[t={t:04d}]\n")
        # debug_f.write(f"demo_shoulder: {fmt(demo_shoulder)}\n")
        debug_f.write(f"human_shoulder:{fmt(human_shoulder)}\n")
        # debug_f.write(f"demo_elbow   : {fmt(demo_elbow)}\n")
        debug_f.write(f"human_elbow  : {fmt(human_elbow)}\n")
        debug_f.write(f"demo_wrist   : {fmt(demo_wrist)}\n")
        debug_f.write(f"human_wrist  : {fmt(human_wrist)}\n")
        debug_f.write(f"demo_tcp     : {fmt(demo_tcp)}\n")
        debug_f.write(f"human_tcp    : {fmt(human_tcp)}\n")

        # ---- record joint angles ----
        joint_angles = qpos_new[:7]
        joint_angles_deg = [_rad2deg(v) for v in joint_angles]
        joint_f.write(
            f"{t:04d} "
            + " ".join(f"{angle:+.6f}" for angle in joint_angles_deg)
            + "\n"
        )

        if t % 25 == 0:
            print(f"[Process] t={t}/{len(q_demo)}")
        
        print(f"Time step {t:03d}, TCP error: {dbg['tcp_err']:.4f}")
        # print(f"wrist(link6) err: {dbg['wrist_err']:.4f}")
        # if 'link7_err' in dbg:
        #     print(f"link7 err: {dbg['link7_err']:.4f}")
        # print(f"elbow(link4) err: {dbg['elbow_err']:.4f}")

    q_human_raw = np.stack(q_human, axis=0)

    # ---------------------------------------------------
    # Post-processing: smoothing + TCP re-correction
    # ---------------------------------------------------
    tcp_id_pp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")

    # Pre-compute demo TCP positions (ground truth targets)
    tcp_targets = np.zeros((len(q_demo), 3))
    for t in range(len(q_demo)):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_forward(model, data)
        tcp_targets[t] = data.xpos[tcp_id_pp].copy()

    robot_lo = projector.robot_lo
    robot_hi = projector.robot_hi
    SETTLE_FRAMES = 5

    if HAS_SMOOTH:
        # ── v11: global min-jerk QP smoothing ──
        print(f"[Smooth] Running smooth_trajectory (λ={args.lam}, SG window={args.sg_window}) ...")
        q_human = projector.smooth_trajectory(
            q_human_raw, q_demo, tcp_targets,
            sg_window=args.sg_window,
            lam=args.lam,
            settle_frames=SETTLE_FRAMES,
        )
        print("[Smooth] Done.")
    else:
        # ── v9/v10 fallback: bidirectional EMA + TCP IK fix ──
        DELTA_THRESH_DEG = 5.0
        SMOOTH_ALPHA = 0.3
        MAX_SMOOTH_PASSES = 10
        TCP_FIX_ITERS = 200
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
                e = tcp_target - data.xpos[tcp_id_pp]
                if np.linalg.norm(e) < TCP_FIX_TOL:
                    break
                J = _jac_pos_pp(tcp_id_pp)
                JJT = J @ J.T + damp * I3
                dq = J.T @ np.linalg.solve(JJT, e)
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
            print(f"[Smooth] Pass {pass_i}: max_delta={max_delta_deg:.2f}° → smoothing (alpha={SMOOTH_ALPHA})")

            q_fwd = q_human.copy()
            for t in range(SETTLE_FRAMES + 1, len(q_human)):
                q_fwd[t] = SMOOTH_ALPHA * q_human[t] + (1.0 - SMOOTH_ALPHA) * q_fwd[t - 1]

            q_bwd = q_fwd.copy()
            for t in range(len(q_human) - 2, SETTLE_FRAMES, -1):
                q_bwd[t] = SMOOTH_ALPHA * q_fwd[t] + (1.0 - SMOOTH_ALPHA) * q_bwd[t + 1]

            q_new = (q_fwd + q_bwd) / 2.0
            q_new[:SETTLE_FRAMES + 1] = q_human[:SETTLE_FRAMES + 1]

            for t in range(SETTLE_FRAMES + 1, len(q_human)):
                q_new[t] = fix_tcp(q_new[t], tcp_targets[t])

            q_human = q_new

    # ── Jerk-aware post-smoothing (non-smooth path only) ─
    # After EMA + TCP fix, detect joints with high jerk (e.g. J5
    # under v16 J5 preference) and apply targeted smoothing, then
    # re-fix TCP with the smoothed joints frozen.
    if not HAS_SMOOTH:
        JERK_THRESH = 0.01      # only smooth if mean jerk > this
        JERK_PASSES = 3         # max anti-jerk passes
        MA_WINDOW   = 5         # centered moving average half-width→ window=2*hw+1

        for jp in range(JERK_PASSES):
            dq3 = np.diff(q_human[SETTLE_FRAMES:], n=3, axis=0)
            jerk_per_joint = np.abs(dq3).mean(axis=0)
            mean_jerk = np.linalg.norm(dq3, axis=1).mean()

            if mean_jerk <= JERK_THRESH:
                print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f} ≤ {JERK_THRESH} → done")
                break

            # Identify joints with above-average jerk (1.5× threshold)
            avg_jj = jerk_per_joint.mean()
            high_jerk_joints = np.where(jerk_per_joint > avg_jj * 1.5)[0]

            if len(high_jerk_joints) == 0:
                print(f"[AntiJerk] Pass {jp}: no outlier joints → done")
                break

            print(f"[AntiJerk] Pass {jp}: mean_jerk={mean_jerk:.6f}, "
                  f"high-jerk joints={high_jerk_joints.tolist()} "
                  f"(per-joint: {jerk_per_joint.round(6)})")

            # Centered moving average on high-jerk joints only
            hw = MA_WINDOW
            q_smooth = q_human.copy()
            T = len(q_human)
            for j in high_jerk_joints:
                for t in range(SETTLE_FRAMES + 1, T):
                    lo = max(SETTLE_FRAMES, t - hw)
                    hi = min(T - 1, t + hw)
                    q_smooth[t, j] = q_human[lo:hi+1, j].mean()
            q_smooth = np.clip(q_smooth, robot_lo, robot_hi)

            # Re-fix TCP, FREEZING the smoothed joints to prevent
            # the IK solver from reintroducing oscillation
            freeze_mask = np.zeros(7, dtype=bool)
            freeze_mask[high_jerk_joints] = True

            def _jac_pos_partial(body_id):
                """Jacobian with frozen-joint columns zeroed out."""
                Jp = np.zeros((3, model.nv))
                Jr = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
                J = Jp[:, projector.dof_adrs]
                J[:, freeze_mask] = 0.0
                return J

            I3 = np.eye(3)
            damp = 1e-6
            for t in range(SETTLE_FRAMES + 1, T):
                qa = q_smooth[t].copy()
                for _ in range(TCP_FIX_ITERS):
                    data.qpos[:] = 0.0
                    data.qpos[:7] = qa
                    mujoco.mj_forward(model, data)
                    e = tcp_targets[t] - data.xpos[tcp_id_pp]
                    if np.linalg.norm(e) < TCP_FIX_TOL:
                        break
                    J = _jac_pos_partial(tcp_id_pp)
                    JJT = J @ J.T + damp * I3
                    dq = J.T @ np.linalg.solve(JJT, e)
                    dq = np.clip(dq, -0.005, 0.005)
                    qa += dq
                    qa = np.clip(qa, robot_lo, robot_hi)
                q_smooth[t] = qa

            q_human = q_smooth

    # Final stats
    dq_final = np.abs(np.diff(q_human[SETTLE_FRAMES:], axis=0))
    print(f"[Smooth] Final max_delta (after frame {SETTLE_FRAMES}): "
          f"{np.degrees(dq_final.max()):.2f}° "
          f"per-joint: {np.degrees(dq_final.max(axis=0)).round(2)}")

    # Verify TCP accuracy after smoothing
    tcp_errs = []
    for t in range(len(q_human)):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_human[t]
        mujoco.mj_forward(model, data)
        tcp_errs.append(np.linalg.norm(tcp_targets[t] - data.xpos[tcp_id_pp]))
    tcp_errs = np.array(tcp_errs)
    print(f"[Smooth] TCP err after smoothing: max={tcp_errs.max()*1000:.4f}mm mean={tcp_errs.mean()*1000:.4f}mm")

    # ---------------------------------------------------
    # Save
    # ---------------------------------------------------
    # Load gripper commands from the 'actions' dataset in the demo
    with h5py.File(args.hdf5, "r") as f:
        demo = f["data"][f"demo_{args.demo_idx}"]
        actions = np.array(demo["actions"], dtype=np.float32)
        gripper_commands_demo = actions[:, 6]  # Extract gripper commands

    gripper_commands_human = []

    # Inside the processing loop, append gripper commands for humanized data
    for t, q in enumerate(q_demo):
        # ...existing code...

        # Append the gripper command for the humanized data
        gripper_commands_human.append(gripper_commands_demo[t])

    # gripper_commands_human = np.array(gripper_commands_human, dtype=np.float32)

    # Save gripper commands along with joint states
    np.savez(
        out_path,
        task_name=task_name,
        demo_idx=args.demo_idx,
        joint_states_demo=q_demo,
        joint_states_human=q_human,
        gripper_commands_demo=gripper_commands_demo,
        gripper_commands_human=gripper_commands_human,
    )

    print(f"[OK] Saved to {out_path}")
    print(" demo shape :", q_demo.shape)
    print(" human shape:", q_human.shape)

    try:
        debug_f.close()
        print(f"[OK] Debug log saved to {debug_txt_path}")
        joint_f.close()
        print(f"[OK] Joint angle log saved to {joint_txt_path}")
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
