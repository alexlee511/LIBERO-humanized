#!/usr/bin/env python3
"""
A_run_kp_sweep_v2.py — Sweep outer Kp for 3 tasks in parallel,
analyze TCP pos/ori + smoothness (jerk / MJE-like metrics).

Tasks: KS4 demo_1, KS6 demo_3, LR1 demo_0
Kp values: 2.0, 2.5, 3.0, 4.0
"""
import subprocess, os, sys, time
import numpy as np

PYTHON = "/home/vsp1323/miniconda3/envs/lerobot/bin/python"
REPLAY = "/home/vsp1323/alex/LIBERO/scripts/A_libero_joint_replay.py"
DATA_DIR = "/home/vsp1323/alex/LIBERO/libero/datasets/libero_10"
OUT_ROOT = "/tmp/kp_sweep_v2"

TASKS = {
    "KS4": {
        "hdf5": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5",
        "demo_idx": 1,
    },
    "KS6": {
        "hdf5": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo.hdf5",
        "demo_idx": 3,
    },
    "LR1": {
        "hdf5": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo.hdf5",
        "demo_idx": 0,
    },
}

KP_VALUES = [2.0, 2.5, 3.0, 4.0]
MAX_ATTEMPTS = 3


def run_replay(task_key, kp_val, attempt=0):
    cfg = TASKS[task_key]
    hdf5_path = os.path.join(DATA_DIR, cfg["hdf5"])
    tag = f"kp{kp_val}"
    if attempt > 0:
        tag += f"_att{attempt}"
    out_dir = os.path.join(OUT_ROOT, f"{task_key}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        PYTHON, REPLAY,
        "--hdf5", hdf5_path,
        "--suite", "libero_10",
        "--demo_idx", str(cfg["demo_idx"]),
        "--kp_overshoot", str(kp_val),
        "--collect_obs",
        "--no_save_views",
        "--out_video", os.path.join(out_dir, "replay"),
        "--out_success_dir", out_dir,
    ]
    log_path = os.path.join(out_dir, "replay.log")
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    return proc, out_dir, log_path


def check_success(out_dir):
    for fname in os.listdir(out_dir):
        if fname.startswith("success") and fname.endswith(".txt"):
            with open(os.path.join(out_dir, fname)) as f:
                if "task_success=True" in f.read():
                    return True
    return False


def compute_jerk(positions, dt=0.05):
    """Compute jerk magnitude from position trajectory (T,3) or (T,7).
    Returns: mean_jerk, max_jerk, jerk_per_frame
    """
    if positions.ndim == 1:
        positions = positions[:, None]
    # 3rd derivative of position
    vel = np.diff(positions, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    jerk_mag = np.linalg.norm(jerk, axis=1) if jerk.ndim > 1 else np.abs(jerk)
    return jerk_mag.mean(), jerk_mag.max(), jerk_mag


def compute_smoothness_metrics(q_demo, q_sim, dt=0.05):
    """Compute smoothness comparison metrics between demo and sim joint trajectories."""
    results = {}
    
    # Joint-space jerk
    demo_jerk_mean, demo_jerk_max, _ = compute_jerk(q_demo, dt)
    sim_jerk_mean, sim_jerk_max, sim_jerk_frames = compute_jerk(q_sim, dt)
    results["demo_joint_jerk_mean"] = demo_jerk_mean
    results["demo_joint_jerk_max"] = demo_jerk_max
    results["sim_joint_jerk_mean"] = sim_jerk_mean
    results["sim_joint_jerk_max"] = sim_jerk_max
    results["jerk_ratio"] = sim_jerk_mean / max(demo_jerk_mean, 1e-10)
    
    # Joint velocity smoothness (variance of acceleration = proxy for MJE)
    vel_demo = np.diff(q_demo, axis=0) / dt
    vel_sim = np.diff(q_sim, axis=0) / dt
    acc_demo = np.diff(vel_demo, axis=0) / dt
    acc_sim = np.diff(vel_sim, axis=0) / dt
    
    # Acceleration variance (lower = smoother)
    results["demo_acc_var"] = np.var(acc_demo)
    results["sim_acc_var"] = np.var(acc_sim)
    results["acc_var_ratio"] = results["sim_acc_var"] / max(results["demo_acc_var"], 1e-10)
    
    # Action saturation: how often was the action clipped
    # (proxy: joint velocity exceeding demo velocity range)
    demo_vel_max = np.abs(vel_demo).max(axis=0)
    sim_vel_above = np.abs(vel_sim) > demo_vel_max[None, :] * 1.5
    results["vel_saturation_frac"] = sim_vel_above.mean()
    
    return results


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    
    n_jobs = len(TASKS) * len(KP_VALUES)
    print("=" * 70)
    print(f"Launching {n_jobs} replay jobs ({len(TASKS)} tasks × {len(KP_VALUES)} Kp values)")
    print(f"Kp values: {KP_VALUES}")
    print("=" * 70)
    
    # Launch all jobs
    jobs = {}
    for task_key in TASKS:
        for kp_val in KP_VALUES:
            proc, out_dir, log_path = run_replay(task_key, kp_val)
            jobs[(task_key, kp_val)] = (proc, out_dir, log_path)
            print(f"  Started {task_key} Kp={kp_val}")
    
    # Wait (poll every 5s, timeout 600s)
    print("\nWaiting for all jobs...")
    t0 = time.time()
    while True:
        if all(proc.poll() is not None for proc, _, _ in jobs.values()):
            break
        if time.time() - t0 > 600:
            print("TIMEOUT 600s")
            for proc, _, _ in jobs.values():
                if proc.poll() is None:
                    proc.kill()
            break
        time.sleep(5)
    print(f"All done in {time.time()-t0:.0f}s\n")
    
    # Check results
    results = {}
    for (tk, kp), (proc, out_dir, _) in jobs.items():
        success = check_success(out_dir)
        results[(tk, kp)] = {"success": success, "out_dir": out_dir, "rc": proc.returncode}
    
    # Retry failed
    retries_needed = [(tk, kp) for (tk, kp), info in results.items() if not info["success"]]
    for attempt in range(1, MAX_ATTEMPTS):
        if not retries_needed:
            break
        print(f"--- Retry attempt {attempt} for {len(retries_needed)} failed ---")
        retry_jobs = {}
        for tk, kp in retries_needed:
            proc, out_dir, log_path = run_replay(tk, kp, attempt)
            retry_jobs[(tk, kp)] = (proc, out_dir, log_path)
        while not all(p.poll() is not None for p, _, _ in retry_jobs.values()):
            time.sleep(5)
        still_fail = []
        for (tk, kp), (proc, out_dir, _) in retry_jobs.items():
            if check_success(out_dir):
                results[(tk, kp)] = {"success": True, "out_dir": out_dir, "rc": proc.returncode}
                print(f"  {tk} Kp={kp}: SUCCESS on retry {attempt}")
            else:
                results[(tk, kp)]["out_dir"] = out_dir
                still_fail.append((tk, kp))
                print(f"  {tk} Kp={kp}: still FAIL")
        retries_needed = still_fail
    
    # Print success summary
    print("\n" + "=" * 70)
    print("SUCCESS / FAIL SUMMARY")
    print("=" * 70)
    for (tk, kp), info in sorted(results.items()):
        print(f"  {tk} Kp={kp}: {'SUCCESS' if info['success'] else 'FAIL'}")
    
    # ═══════════════════════════════════════════════════════════
    # TCP pos/ori + smoothness analysis
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("DETAILED TCP + SMOOTHNESS ANALYSIS")
    print("=" * 70)
    
    import mujoco
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs.env_wrapper import ControlEnv
    
    analysis = {}  # (task, kp) -> dict of metrics
    
    # Build envs once per task for FK computation
    envs = {}
    for task_key, cfg in TASKS.items():
        task_name = cfg["hdf5"].replace("_demo.hdf5", "")
        B = get_benchmark("libero_10")()
        task_idx = B.get_task_names().index(task_name)
        bddl_path = B.get_task_bddl_file_path(task_idx)
        env = ControlEnv(
            bddl_file_name=bddl_path, robots=["Panda"], controller="JOINT_POSITION",
            has_renderer=False, use_camera_obs=False, horizon=1000, ignore_done=True, hard_reset=True,
        )
        sim = env.sim
        model = sim.model
        data_mj = sim.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data_mj, "_data"): data_mj = data_mj._data
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        envs[task_key] = (env, model, data_mj, tcp_id)
    
    for (task_key, kp_val), info in sorted(results.items()):
        env, model, data_mj, tcp_id = envs[task_key]
        
        # Find NPZ
        npz_path = None
        for fname in os.listdir(info["out_dir"]):
            if fname.endswith("_sim.npz"):
                npz_path = os.path.join(info["out_dir"], fname)
                break
        if npz_path is None:
            print(f"\n--- {task_key} Kp={kp_val}: NO NPZ ---")
            continue
        
        d = np.load(npz_path, allow_pickle=True)
        q_demo = d["joint_states_demo"]
        q_sim = d["joint_states_sim"]
        T = q_demo.shape[0]
        
        # FK for demo and sim
        demo_pos = np.zeros((T, 3))
        demo_rotmat = np.zeros((T, 3, 3))
        sim_pos = np.zeros((T, 3))
        sim_rotmat = np.zeros((T, 3, 3))
        
        for t in range(T):
            # Demo FK
            data_mj.qpos[:] = 0.0
            data_mj.qpos[:7] = q_demo[t]
            mujoco.mj_forward(model, data_mj)
            demo_pos[t] = data_mj.xpos[tcp_id].copy()
            demo_rotmat[t] = data_mj.xmat[tcp_id].reshape(3, 3).copy()
            # Sim FK
            data_mj.qpos[:] = 0.0
            data_mj.qpos[:7] = q_sim[t]
            mujoco.mj_forward(model, data_mj)
            sim_pos[t] = data_mj.xpos[tcp_id].copy()
            sim_rotmat[t] = data_mj.xmat[tcp_id].reshape(3, 3).copy()
        
        # Position error
        pos_err = np.linalg.norm(demo_pos - sim_pos, axis=1) * 1000  # mm
        
        # Orientation error
        ori_err = np.zeros(T)
        for t in range(T):
            R_err = demo_rotmat[t] @ sim_rotmat[t].T
            trace = np.clip(np.trace(R_err), -1.0, 3.0)
            angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
            ori_err[t] = np.degrees(angle)
        
        # Joint error
        joint_err_deg = np.degrees(np.abs(q_demo - q_sim))
        
        # Smoothness metrics
        smooth = compute_smoothness_metrics(q_demo, q_sim, dt=0.05)
        
        # TCP-space jerk
        demo_tcp_jerk_mean, demo_tcp_jerk_max, _ = compute_jerk(demo_pos, 0.05)
        sim_tcp_jerk_mean, sim_tcp_jerk_max, sim_tcp_jerk = compute_jerk(sim_pos, 0.05)
        tcp_jerk_ratio = sim_tcp_jerk_mean / max(demo_tcp_jerk_mean, 1e-10)
        
        # Action saturation proxy: how many frames had max joint velocity exceeded
        dq_sim = np.diff(q_sim, axis=0)
        dq_demo = np.diff(q_demo, axis=0)
        max_dq_demo = np.abs(dq_demo).max(axis=0)
        sat_frac = (np.abs(dq_sim) > max_dq_demo[None, :] * 1.2).mean()
        
        a = {
            "success": info["success"],
            "T": T,
            "pos_max": pos_err.max(),
            "pos_mean": pos_err.mean(),
            "ori_max": ori_err.max(),
            "ori_mean": ori_err.mean(),
            "joint_max": joint_err_deg.max(),
            "joint_mean": joint_err_deg.mean(),
            "sim_joint_jerk": smooth["sim_joint_jerk_mean"],
            "demo_joint_jerk": smooth["demo_joint_jerk_mean"],
            "jerk_ratio": smooth["jerk_ratio"],
            "tcp_jerk_sim": sim_tcp_jerk_mean,
            "tcp_jerk_demo": demo_tcp_jerk_mean,
            "tcp_jerk_ratio": tcp_jerk_ratio,
            "acc_var_ratio": smooth["acc_var_ratio"],
            "sat_frac": sat_frac,
        }
        analysis[(task_key, kp_val)] = a
        
        print(f"\n--- {task_key} Kp={kp_val} ({'OK' if info['success'] else 'FAIL'}) T={T} ---")
        print(f"  Pos err:   max={pos_err.max():.2f}mm  mean={pos_err.mean():.2f}mm")
        print(f"  Ori err:   max={ori_err.max():.2f}°   mean={ori_err.mean():.2f}°")
        print(f"  Joint err: max={joint_err_deg.max():.2f}°  mean={joint_err_deg.mean():.2f}°")
        print(f"  Joint jerk: demo={smooth['demo_joint_jerk_mean']:.2f} sim={smooth['sim_joint_jerk_mean']:.2f} ratio={smooth['jerk_ratio']:.3f}")
        print(f"  TCP jerk:   demo={demo_tcp_jerk_mean:.2f} sim={sim_tcp_jerk_mean:.2f} ratio={tcp_jerk_ratio:.3f}")
        print(f"  Acc var ratio: {smooth['acc_var_ratio']:.3f}  Vel saturation: {sat_frac*100:.1f}%")
    
    # Close envs
    for env, _, _, _ in envs.values():
        try: env.close()
        except: pass
    
    # ═══════════════════════════════════════════════════════════
    # Summary tables
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("SUMMARY TABLE: Position & Orientation Tracking")
    print("=" * 110)
    print(f"{'Task':<5} {'Kp':<5} {'OK?':<4} {'Pos max':>8} {'Pos mean':>9} {'Ori max':>8} {'Ori mean':>9} {'Jnt max':>8} {'Jnt mean':>9}")
    print("-" * 110)
    for (tk, kp), a in sorted(analysis.items()):
        ok = "Y" if a["success"] else "N"
        print(f"{tk:<5} {kp:<5} {ok:<4} {a['pos_max']:>7.2f}mm {a['pos_mean']:>8.2f}mm "
              f"{a['ori_max']:>7.2f}° {a['ori_mean']:>8.2f}° "
              f"{a['joint_max']:>7.2f}° {a['joint_mean']:>8.2f}°")
    
    print(f"\n{'='*110}")
    print("SUMMARY TABLE: Smoothness (Jerk & Saturation)")
    print(f"{'='*110}")
    print(f"{'Task':<5} {'Kp':<5} {'OK?':<4} {'JntJerk(sim)':>13} {'JntJerk(demo)':>14} {'Jrk ratio':>10} {'TCPJrk ratio':>13} {'AccVar ratio':>13} {'Sat%':>6}")
    print("-" * 110)
    for (tk, kp), a in sorted(analysis.items()):
        ok = "Y" if a["success"] else "N"
        print(f"{tk:<5} {kp:<5} {ok:<4} {a['sim_joint_jerk']:>13.2f} {a['demo_joint_jerk']:>14.2f} "
              f"{a['jerk_ratio']:>10.3f} {a['tcp_jerk_ratio']:>13.3f} "
              f"{a['acc_var_ratio']:>13.3f} {a['sat_frac']*100:>5.1f}%")
    
    # Per-task best Kp
    print(f"\n{'='*110}")
    print("PER-TASK BEST Kp (lowest pos_mean among successful runs)")
    print(f"{'='*110}")
    for tk in TASKS:
        candidates = [(kp, a) for (t, kp), a in analysis.items() if t == tk and a["success"]]
        if not candidates:
            print(f"  {tk}: No successful runs!")
            continue
        best_kp, best_a = min(candidates, key=lambda x: x[1]["pos_mean"])
        print(f"  {tk}: Best Kp={best_kp} — pos_mean={best_a['pos_mean']:.2f}mm, ori_mean={best_a['ori_mean']:.2f}°, jerk_ratio={best_a['jerk_ratio']:.3f}")
    
    print(f"\nAll output under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
