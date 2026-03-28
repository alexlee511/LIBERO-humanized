#!/usr/bin/env python3
"""
Run original-demo replay for 3 tasks × 2 Kp values in parallel,
then compare sim vs original FK for TCP position and orientation.
"""
import subprocess, os, sys, time, json
import numpy as np

PYTHON = "/home/vsp1323/miniconda3/envs/lerobot/bin/python"
REPLAY = "/home/vsp1323/alex/LIBERO/scripts/A_libero_joint_replay.py"
DATA_DIR = "/home/vsp1323/alex/LIBERO/libero/datasets/libero_10"
OUT_ROOT = "/tmp/kp_sweep"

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

KP_VALUES = [1.9, 2.0]

MAX_ATTEMPTS = 3  # retry if nondeterminism causes failure


def run_replay(task_key, kp_val, attempt=0):
    """Run a single replay, return (success, out_dir)."""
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
    """Check if replay succeeded by reading success file."""
    # Look for success_demo_*.txt or success.txt
    for fname in os.listdir(out_dir):
        if fname.startswith("success") and fname.endswith(".txt"):
            path = os.path.join(out_dir, fname)
            with open(path) as f:
                content = f.read()
            if "task_success=True" in content:
                return True
    return False


def find_sim_npz(out_dir):
    """Find the humanized_sim.npz in the output dir."""
    for fname in os.listdir(out_dir):
        if fname.endswith("_sim.npz") or fname == "humanized_sim.npz":
            return os.path.join(out_dir, fname)
    return None


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    
    # Launch all 6 jobs in parallel
    print("=" * 70)
    print("Launching 6 replay jobs (3 tasks × 2 Kp values)")
    print("=" * 70)
    
    jobs = {}  # (task, kp) -> (proc, out_dir, log_path)
    for task_key in TASKS:
        for kp_val in KP_VALUES:
            proc, out_dir, log_path = run_replay(task_key, kp_val)
            jobs[(task_key, kp_val)] = (proc, out_dir, log_path)
            print(f"  Started {task_key} Kp={kp_val} -> {out_dir}")
    
    # Wait for all to finish (poll every 5s)
    print("\nWaiting for all jobs to complete...")
    t0 = time.time()
    while True:
        all_done = True
        for key, (proc, _, _) in jobs.items():
            if proc.poll() is None:
                all_done = False
                break
        if all_done:
            break
        elapsed = time.time() - t0
        if elapsed > 600:
            print("TIMEOUT after 600s, killing remaining")
            for key, (proc, _, _) in jobs.items():
                if proc.poll() is None:
                    proc.kill()
            break
        time.sleep(5)
    
    elapsed = time.time() - t0
    print(f"\nAll jobs done in {elapsed:.0f}s")
    
    # Check results
    print("\n" + "=" * 70)
    print("RESULTS: Success / Fail")
    print("=" * 70)
    
    results = {}
    for (task_key, kp_val), (proc, out_dir, log_path) in jobs.items():
        success = check_success(out_dir)
        results[(task_key, kp_val)] = {
            "success": success,
            "out_dir": out_dir,
            "returncode": proc.returncode,
        }
        status = "SUCCESS" if success else "FAIL"
        print(f"  {task_key} Kp={kp_val}: {status}  (rc={proc.returncode})")
    
    # Retry failed jobs
    retries_needed = []
    for (task_key, kp_val), info in results.items():
        if not info["success"]:
            retries_needed.append((task_key, kp_val))
    
    for attempt in range(1, MAX_ATTEMPTS):
        if not retries_needed:
            break
        print(f"\n--- Retry attempt {attempt} for {len(retries_needed)} failed jobs ---")
        retry_jobs = {}
        for task_key, kp_val in retries_needed:
            proc, out_dir, log_path = run_replay(task_key, kp_val, attempt)
            retry_jobs[(task_key, kp_val)] = (proc, out_dir, log_path)
            print(f"  Retrying {task_key} Kp={kp_val} -> {out_dir}")
        
        # Wait
        while True:
            all_done = all(proc.poll() is not None for proc, _, _ in retry_jobs.values())
            if all_done:
                break
            time.sleep(5)
        
        # Check
        still_failing = []
        for (task_key, kp_val), (proc, out_dir, log_path) in retry_jobs.items():
            success = check_success(out_dir)
            if success:
                results[(task_key, kp_val)] = {
                    "success": True,
                    "out_dir": out_dir,
                    "returncode": proc.returncode,
                }
                print(f"  {task_key} Kp={kp_val}: SUCCESS on retry {attempt}")
            else:
                results[(task_key, kp_val)]["out_dir"] = out_dir  # use latest attempt
                still_failing.append((task_key, kp_val))
                print(f"  {task_key} Kp={kp_val}: still FAIL")
        retries_needed = still_failing
    
    # Now analyze TCP pos/ori for successful runs
    print("\n" + "=" * 70)
    print("TCP POSITION & ORIENTATION ANALYSIS (sim vs original FK)")
    print("=" * 70)
    
    for (task_key, kp_val), info in sorted(results.items()):
        print(f"\n--- {task_key} Kp={kp_val} (success={info['success']}) ---")
        npz_path = find_sim_npz(info["out_dir"])
        if npz_path is None:
            print("  No sim NPZ found, skipping analysis")
            continue
        
        d = np.load(npz_path, allow_pickle=True)
        keys = list(d.keys())
        
        # Get sim EE pos/quat
        if "ee_pos" not in d or "ee_quat" not in d:
            print(f"  NPZ keys: {keys} — missing ee_pos/ee_quat")
            continue
        
        ee_pos_sim = d["ee_pos"]     # (T, 3)
        ee_quat_sim = d["ee_quat"]   # (T, 4)
        q_demo = d["joint_states_demo"]  # (T, 7)
        q_sim = d["joint_states_sim"] if "joint_states_sim" in d else None
        T = q_demo.shape[0]
        
        # We need to compute original FK TCP pos/quat 
        # Load via mujoco
        import mujoco
        from libero.libero.benchmark import get_benchmark
        from libero.libero.envs.env_wrapper import ControlEnv
        
        task_cfg = TASKS[task_key]
        task_name = task_cfg["hdf5"].replace("_demo.hdf5", "")
        
        B = get_benchmark("libero_10")()
        task_idx = B.get_task_names().index(task_name)
        bddl_path = B.get_task_bddl_file_path(task_idx)
        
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
        model = sim.model
        data_mj = sim.data
        if hasattr(model, "_model"):
            model = model._model
        if hasattr(data_mj, "_data"):
            data_mj = data_mj._data
        
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        
        # Compute demo FK
        demo_pos = np.zeros((T, 3))
        demo_quat = np.zeros((T, 4))
        demo_rotmat = np.zeros((T, 3, 3))
        
        for t in range(T):
            data_mj.qpos[:] = 0.0
            data_mj.qpos[:7] = q_demo[t]
            mujoco.mj_forward(model, data_mj)
            demo_pos[t] = data_mj.xpos[tcp_id].copy()
            demo_rotmat[t] = data_mj.xmat[tcp_id].reshape(3, 3).copy()
        
        # Compute sim FK from q_sim if available
        if q_sim is not None:
            sim_pos_fk = np.zeros((T, 3))
            sim_rotmat = np.zeros((T, 3, 3))
            for t in range(T):
                data_mj.qpos[:] = 0.0
                data_mj.qpos[:7] = q_sim[t]
                mujoco.mj_forward(model, data_mj)
                sim_pos_fk[t] = data_mj.xpos[tcp_id].copy()
                sim_rotmat[t] = data_mj.xmat[tcp_id].reshape(3, 3).copy()
        else:
            sim_pos_fk = ee_pos_sim
            sim_rotmat = None
        
        # Position errors
        pos_err = np.linalg.norm(demo_pos - sim_pos_fk, axis=1) * 1000  # mm
        
        # Orientation errors (degrees)
        ori_err = np.zeros(T)
        if sim_rotmat is not None:
            for t in range(T):
                R_err = demo_rotmat[t] @ sim_rotmat[t].T
                trace = np.clip(np.trace(R_err), -1.0, 3.0)
                angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
                ori_err[t] = np.degrees(angle)
        
        # Joint errors
        if q_sim is not None:
            joint_err = np.abs(q_demo - q_sim)
            joint_err_deg = np.degrees(joint_err)
        
        # Phase analysis (quarters)
        quarters = [
            ("Q1 (0-25%)", 0, T // 4),
            ("Q2 (25-50%)", T // 4, T // 2),
            ("Q3 (50-75%)", T // 2, 3 * T // 4),
            ("Q4 (75-100%)", 3 * T // 4, T),
        ]
        
        print(f"  T={T} frames, demo_idx={task_cfg['demo_idx']}")
        print(f"  Position error (mm): max={pos_err.max():.2f}  mean={pos_err.mean():.2f}")
        print(f"  Orient. error (deg): max={ori_err.max():.2f}  mean={ori_err.mean():.2f}")
        if q_sim is not None:
            print(f"  Joint error (deg):   max={joint_err_deg.max():.2f}  mean={joint_err_deg.mean():.2f}")
        
        print(f"  Per-quarter breakdown:")
        for label, s, e in quarters:
            pe = pos_err[s:e]
            oe = ori_err[s:e]
            print(f"    {label}: pos max={pe.max():.2f} mean={pe.mean():.2f} mm | "
                  f"ori max={oe.max():.2f} mean={oe.mean():.2f}°")
        
        try:
            env.close()
        except:
            pass
    
    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Task':<6} {'Kp':<5} {'Success':<8} {'Pos max(mm)':<12} {'Pos mean(mm)':<13} {'Ori max(°)':<11} {'Ori mean(°)':<11}")
    print("-" * 70)
    
    # Recompute quick stats for table
    for (task_key, kp_val), info in sorted(results.items()):
        npz_path = find_sim_npz(info["out_dir"]) if info["success"] else find_sim_npz(info["out_dir"])
        if npz_path is None:
            print(f"{task_key:<6} {kp_val:<5} {'Y' if info['success'] else 'N':<8} {'N/A':<12} {'N/A':<13} {'N/A':<11} {'N/A':<11}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        if "joint_states_sim" in d and "joint_states_demo" in d:
            # Quick FK again would be expensive; use stored ee_pos approach
            # Actually we already printed all the details above
            pass
        status = "Y" if info["success"] else "N"
        print(f"{task_key:<6} {kp_val:<5} {status:<8} (see detailed output above)")
    
    print(f"\nAll output saved under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
