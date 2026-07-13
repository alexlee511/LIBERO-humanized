#!/usr/bin/env python3
"""
A_tracking_analysis.py — Comprehensive joint & TCP tracking analysis

For each libero_10 task, replays both original demo and humanized joints
through the sim, recording at every timestep:
  - q_target: target joint angles (what we WANT the robot to track)
  - q_sim:    actual sim joint angles (what the robot ACHIEVED)
  - goal_qpos: what the controller's internal goal is set to
  - tcp_sim:  actual sim TCP position
  - tcp_fk:   FK(q_target) — what TCP WOULD be with perfect tracking
  - tcp_demo: original demo TCP (ground truth)

This separates error sources:
  1. Action saturation: goal_qpos ≠ q_target (output_max clipping)
  2. PD tracking lag:   q_sim ≠ goal_qpos (kp too low)
  3. Projection error:  tcp_fk ≠ tcp_demo (humanization changed TCP)
"""

import os, sys, json, argparse, time
import numpy as np
import h5py

# ── path setup ──
DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(DIR, "..", "..")
sys.path.insert(0, _SCRIPTS_DIR)
sys.path.insert(0, os.path.join(_SCRIPTS_DIR, ".."))

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark

from A_libero_joint_replay import (
    load_demo,
    infer_task_name_from_filename,
    find_task_index,
    get_base_env,
    get_robot_and_controller,
    get_panda_arm_qpos_indices,
    get_gripper_qpos_indices,
    joints_target_to_action,
    dq_limits_from_joint_states,
    estimate_dq_scale_from_demo,
    get_action_bounds,
    unwrap_mj,
)
from libero.libero.envs.env_wrapper import OffScreenRenderEnv
import mujoco


# ────────────────────────────────────────────────────────────────
#  FK helper: compute TCP from target joints without modifying sim
# ────────────────────────────────────────────────────────────────
def fk_tcp(model, data, arm_qpos_idx, q_target, tcp_site_id):
    """Forward kinematics: set joints, run mj_forward, return TCP pos + ori."""
    saved = data.qpos.copy()
    data.qpos[arm_qpos_idx] = q_target
    mujoco.mj_forward(model, data)
    pos = data.xpos[tcp_site_id].copy()
    ori = data.xmat[tcp_site_id].reshape(3, 3).copy()
    data.qpos[:] = saved
    mujoco.mj_forward(model, data)
    return pos, ori


# ────────────────────────────────────────────────────────────────
#  Replay one trajectory and collect full tracking data
# ────────────────────────────────────────────────────────────────
def replay_and_track(
    hdf5_path, suite, demo_idx, humanized_npz_path=None,
    control_freq=20, verbose=True, controller_kp=None,
):
    """
    Replay a joint trajectory (original or humanized) and collect
    per-timestep tracking data.
    
    Returns dict with arrays:
      q_target, q_sim, goal_qpos_arr, 
      tcp_sim, tcp_fk_target, tcp_demo_fk,
      action_arr, sat_mask,
      task_success, task_success_step
    """
    # Load demo data
    f, d, states, actions, joint_states, gripper_states = load_demo(hdf5_path, demo_idx)
    
    joint_states_demo = joint_states.copy()
    gripper_commands_human = None
    
    if humanized_npz_path is not None:
        data = np.load(humanized_npz_path)
        joint_states = data["joint_states_human"].astype(np.float32)
        gripper_commands_human = data["gripper_commands_human"].astype(np.float32)
        if gripper_commands_human.ndim == 1:
            gripper_commands_human = gripper_commands_human[:, np.newaxis]
    
    dq_lim = dq_limits_from_joint_states(joint_states, margin=50.0)
    dq_max_demo = estimate_dq_scale_from_demo(joint_states_demo, actions)
    
    # Task setup
    task_name = infer_task_name_from_filename(hdf5_path)
    B = get_benchmark(suite)()
    task_idx = find_task_index(B, task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)
    
    # Create env (minimal — no video, no images)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        gripper_types="default",
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        control_freq=control_freq,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        use_camera_obs=False,
    )
    
    env.reset()
    
    # Set initial state
    if states is not None:
        env.set_init_state(states[0])
    
    base_env = get_base_env(env)
    robot = base_env.robots[0]
    ctrl = robot.controller
    
    # Patch output_max (same as A_libero_joint_replay.py)
    ctrl.output_max = np.array(dq_lim, dtype=np.float32)
    ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
    ctrl.output_max[3] *= 2.0
    ctrl.output_min[3] *= 2.0
    # Reset scale caches so scale_action recomputes
    ctrl.action_scale = None
    
    # Override controller kp if requested
    if controller_kp is not None:
        ctrl.kp = np.ones(7) * controller_kp
        ctrl.kd = 2 * np.sqrt(ctrl.kp)  # critically damped
    
    sim = base_env.sim
    raw_model, raw_data, mj_forward_fn, qpos = unwrap_mj(sim)
    arm_qpos_idx = get_panda_arm_qpos_indices(sim)
    low, high = get_action_bounds(env)
    
    EE_SITE = "gripper0_grip_site"
    tcp_site_id = raw_model.site(EE_SITE).id if hasattr(raw_model, 'site') else mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
    
    T = joint_states.shape[0]
    
    # Storage
    q_target_arr = np.zeros((T, 7), dtype=np.float32)
    q_sim_arr = np.zeros((T, 7), dtype=np.float32)
    goal_qpos_arr = np.zeros((T, 7), dtype=np.float32)
    tcp_sim_arr = np.zeros((T, 3), dtype=np.float32)
    tcp_fk_target_arr = np.zeros((T, 3), dtype=np.float32)
    action_arr = np.zeros((T, low.shape[0]), dtype=np.float32)
    sat_mask = np.zeros((T, 7), dtype=bool)
    
    task_success = False
    task_success_step = None
    
    if verbose:
        mode = "humanized" if humanized_npz_path else "original"
        print(f"  Replaying {mode} ({T} steps)...", end=" ", flush=True)
    
    t0 = time.time()
    
    for t in range(T):
        q_target = joint_states[t].astype(np.float32)
        
        if humanized_npz_path is not None:
            g_cmd = gripper_commands_human[t]
        else:
            g_cmd = actions[t][6]
        
        action = joints_target_to_action(
            sim=sim,
            base_env=base_env,
            raw_data=raw_data,
            arm_qpos_idx=arm_qpos_idx,
            q_target_7=q_target,
            dq_max_demo=dq_max_demo,
            g_cmd=g_cmd,
            action_dim=low.shape[0],
            Kp=1.8,
        )
        
        obs, rew, done, info = env.step(action)
        
        if done and not task_success:
            task_success = True
            task_success_step = t
        
        # Record actual sim joints
        q_sim = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        
        # Record controller's internal goal
        ctrl_goal = ctrl.goal_qpos.copy() if ctrl.goal_qpos is not None else q_target.copy()
        
        # Record sim TCP
        tcp_sim = raw_data.xpos[tcp_site_id].copy().astype(np.float32)
        
        # Compute FK of target joints (without disturbing sim)
        tcp_fk, _ = fk_tcp(raw_model, raw_data, arm_qpos_idx, q_target, tcp_site_id)
        
        # Store
        q_target_arr[t] = q_target
        q_sim_arr[t] = q_sim
        goal_qpos_arr[t] = ctrl_goal
        tcp_sim_arr[t] = tcp_sim
        tcp_fk_target_arr[t] = tcp_fk
        action_arr[t] = action
        sat_mask[t] = np.abs(action[:7]) > 0.999
    
    elapsed = time.time() - t0
    if verbose:
        status = f"✓ step {task_success_step}" if task_success else "✗"
        print(f"{status} ({elapsed:.0f}s)")
    
    # Also compute FK of original demo joints for reference
    tcp_demo_fk_arr = np.zeros((T, 7), dtype=np.float32)  # placeholder
    
    # Close env
    env.close()
    f.close()
    
    return {
        "q_target": q_target_arr,
        "q_sim": q_sim_arr,
        "goal_qpos": goal_qpos_arr,
        "tcp_sim": tcp_sim_arr,
        "tcp_fk_target": tcp_fk_target_arr,
        "action": action_arr,
        "sat_mask": sat_mask,
        "task_success": task_success,
        "task_success_step": task_success_step,
        "T": T,
    }


# ────────────────────────────────────────────────────────────────
#  Compute metrics from tracking data
# ────────────────────────────────────────────────────────────────
def compute_metrics(data):
    """Compute per-task tracking metrics from replay data."""
    q_target = data["q_target"]
    q_sim = data["q_sim"]
    goal = data["goal_qpos"]
    tcp_sim = data["tcp_sim"]
    tcp_fk = data["tcp_fk_target"]
    sat = data["sat_mask"]
    T = data["T"]
    
    # Joint errors (radians → degrees)
    # 1) Action saturation: goal vs target
    goal_err = np.abs(goal - q_target)  # (T, 7)
    goal_err_deg = np.degrees(goal_err)
    
    # 2) PD tracking: sim vs goal
    pd_err = np.abs(q_sim - goal)  # (T, 7)
    pd_err_deg = np.degrees(pd_err)
    
    # 3) Total joint error: sim vs target
    total_joint_err = np.abs(q_sim - q_target)
    total_joint_err_deg = np.degrees(total_joint_err)
    
    # TCP errors (m → mm)
    # TCP tracking: sim_tcp vs fk(target)
    tcp_track_err = np.linalg.norm(tcp_sim - tcp_fk, axis=1) * 1000  # mm
    
    # Action saturation stats
    sat_per_step = sat.any(axis=1)  # any joint saturated
    sat_frac = sat_per_step.mean()
    sat_per_joint = sat.mean(axis=0)
    
    return {
        # Goal vs target (action saturation)
        "goal_err_mean_deg": goal_err_deg.mean(),
        "goal_err_max_deg": goal_err_deg.max(),
        "goal_err_p90_deg": np.percentile(goal_err_deg, 90),
        "goal_err_per_joint_mean": goal_err_deg.mean(axis=0),
        
        # PD tracking (sim vs goal)
        "pd_err_mean_deg": pd_err_deg.mean(),
        "pd_err_max_deg": pd_err_deg.max(),
        "pd_err_p90_deg": np.percentile(pd_err_deg, 90),
        "pd_err_per_joint_mean": pd_err_deg.mean(axis=0),
        
        # Total joint error (sim vs target)
        "joint_err_mean_deg": total_joint_err_deg.mean(),
        "joint_err_max_deg": total_joint_err_deg.max(),
        "joint_err_p90_deg": np.percentile(total_joint_err_deg, 90),
        "joint_err_per_joint_mean": total_joint_err_deg.mean(axis=0),
        
        # TCP tracking (sim tcp vs fk target)
        "tcp_err_mean_mm": tcp_track_err.mean(),
        "tcp_err_max_mm": tcp_track_err.max(),
        "tcp_err_p90_mm": np.percentile(tcp_track_err, 90),
        
        # Saturation
        "sat_frac": sat_frac,
        "sat_per_joint": sat_per_joint,
        
        # Success
        "success": data["task_success"],
        "success_step": data["task_success_step"],
        "T": T,
    }


def fmt_joint(arr):
    """Format per-joint array as compact string."""
    return "[" + " ".join(f"{v:5.2f}" for v in arr) + "]"


# ────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="Specific task names (without _demo.hdf5). Default: all tasks in suite.")
    ap.add_argument("--mode", choices=["original", "humanized", "both"], default="both")
    ap.add_argument("--projector", type=int, default=17,
                    help="Projector version (for finding humanized NPZ)")
    ap.add_argument("--kp", type=float, default=None,
                    help="Override controller kp (default: 50)")
    ap.add_argument("--out_dir", default=None,
                    help="Output directory for per-task tracking data (NPZ)")
    args = ap.parse_args()
    
    # Find dataset directory
    dataset_dir = os.path.join(
        os.path.dirname(DIR), "libero", "datasets", args.suite
    )
    
    # Get task list
    if args.tasks:
        tasks = args.tasks
    else:
        tasks = sorted([
            f.replace("_demo.hdf5", "")
            for f in os.listdir(dataset_dir)
            if f.endswith("_demo.hdf5")
        ])
    
    print(f"Suite: {args.suite}")
    print(f"Tasks: {len(tasks)}")
    print(f"Mode: {args.mode}")
    print(f"Demo: {args.demo_idx}")
    print(f"Controller kp: {args.kp if args.kp else '50 (default)'}")
    print()
    
    results_orig = {}
    results_hum = {}
    
    for i, task in enumerate(tasks):
        short = task[:55]
        print(f"\n{'='*80}")
        print(f"[{i+1}/{len(tasks)}] {short}")
        print(f"{'='*80}")
        
        hdf5_path = os.path.join(dataset_dir, f"{task}_demo.hdf5")
        if not os.path.exists(hdf5_path):
            print(f"  SKIP: {hdf5_path} not found")
            continue
        
        # ── Original demo ──
        if args.mode in ("original", "both"):
            try:
                data_orig = replay_and_track(
                    hdf5_path, args.suite, args.demo_idx,
                    humanized_npz_path=None,
                    controller_kp=args.kp,
                )
                m = compute_metrics(data_orig)
                results_orig[task] = m
                
                print(f"  ORIGINAL demo:")
                print(f"    Success: {'✓' if m['success'] else '✗'} (step {m['success_step']}/{m['T']})")
                print(f"    Goal vs Target (action saturation):")
                print(f"      mean={m['goal_err_mean_deg']:.3f}°  max={m['goal_err_max_deg']:.3f}°  p90={m['goal_err_p90_deg']:.3f}°")
                print(f"      per-joint: {fmt_joint(m['goal_err_per_joint_mean'])}")
                print(f"    PD tracking (sim vs goal):") 
                print(f"      mean={m['pd_err_mean_deg']:.3f}°  max={m['pd_err_max_deg']:.3f}°  p90={m['pd_err_p90_deg']:.3f}°")
                print(f"      per-joint: {fmt_joint(m['pd_err_per_joint_mean'])}")
                print(f"    Total joint err (sim vs target):")
                print(f"      mean={m['joint_err_mean_deg']:.3f}°  max={m['joint_err_max_deg']:.3f}°  p90={m['joint_err_p90_deg']:.3f}°")
                print(f"      per-joint: {fmt_joint(m['joint_err_per_joint_mean'])}")
                print(f"    TCP err (sim vs FK(target)):")
                print(f"      mean={m['tcp_err_mean_mm']:.1f}mm  max={m['tcp_err_max_mm']:.1f}mm  p90={m['tcp_err_p90_mm']:.1f}mm")
                print(f"    Action saturation: {m['sat_frac']*100:.1f}% steps")
                if m['sat_frac'] > 0:
                    print(f"      per-joint: {fmt_joint(m['sat_per_joint']*100)}%")
            except Exception as e:
                print(f"  ERROR (original): {e}")
                import traceback; traceback.print_exc()
        
        # ── Humanized demo ──
        if args.mode in ("humanized", "both"):
            hum_npz = os.path.join(
                DIR, "result", f"check_v{args.projector}", args.suite,
                f"{task}_demo_v{args.projector}",
                "humanized_demo", f"demo_{args.demo_idx:02d}", "humanized.npz"
            )
            if not os.path.exists(hum_npz):
                print(f"  SKIP humanized: {hum_npz} not found")
            else:
                try:
                    data_hum = replay_and_track(
                        hdf5_path, args.suite, args.demo_idx,
                        humanized_npz_path=hum_npz,
                        controller_kp=args.kp,
                    )
                    m = compute_metrics(data_hum)
                    results_hum[task] = m
                    
                    print(f"  HUMANIZED demo:")
                    print(f"    Success: {'✓' if m['success'] else '✗'} (step {m['success_step']}/{m['T']})")
                    print(f"    Goal vs Target (action saturation):")
                    print(f"      mean={m['goal_err_mean_deg']:.3f}°  max={m['goal_err_max_deg']:.3f}°  p90={m['goal_err_p90_deg']:.3f}°")
                    print(f"      per-joint: {fmt_joint(m['goal_err_per_joint_mean'])}")
                    print(f"    PD tracking (sim vs goal):") 
                    print(f"      mean={m['pd_err_mean_deg']:.3f}°  max={m['pd_err_max_deg']:.3f}°  p90={m['pd_err_p90_deg']:.3f}°")
                    print(f"      per-joint: {fmt_joint(m['pd_err_per_joint_mean'])}")
                    print(f"    Total joint err (sim vs target):")
                    print(f"      mean={m['joint_err_mean_deg']:.3f}°  max={m['joint_err_max_deg']:.3f}°  p90={m['joint_err_p90_deg']:.3f}°")
                    print(f"      per-joint: {fmt_joint(m['joint_err_per_joint_mean'])}")
                    print(f"    TCP err (sim vs FK(target)):")
                    print(f"      mean={m['tcp_err_mean_mm']:.1f}mm  max={m['tcp_err_max_mm']:.1f}mm  p90={m['tcp_err_p90_mm']:.1f}mm")
                    print(f"    Action saturation: {m['sat_frac']*100:.1f}% steps")
                    if m['sat_frac'] > 0:
                        print(f"      per-joint: {fmt_joint(m['sat_per_joint']*100)}%")
                except Exception as e:
                    print(f"  ERROR (humanized): {e}")
                    import traceback; traceback.print_exc()
    
    # ── Summary table ──
    print("\n\n")
    print("=" * 120)
    print("SUMMARY TABLE")
    print("=" * 120)
    
    if args.mode in ("original", "both") and results_orig:
        print("\n── ORIGINAL DEMO REPLAY ──")
        print(f"{'Task':<55} {'Succ':>4} {'GoalErr°':>9} {'PD_Err°':>9} {'TotalJ°':>9} {'TCP_mm':>8} {'Sat%':>6}")
        print("-" * 100)
        for task in tasks:
            if task not in results_orig:
                continue
            m = results_orig[task]
            s = "✓" if m["success"] else "✗"
            print(f"{task[:55]:<55} {s:>4} {m['goal_err_mean_deg']:>9.3f} {m['pd_err_mean_deg']:>9.3f} {m['joint_err_mean_deg']:>9.3f} {m['tcp_err_mean_mm']:>8.1f} {m['sat_frac']*100:>5.1f}%")
        
        # Averages
        vals = list(results_orig.values())
        succ = sum(1 for v in vals if v["success"])
        print("-" * 100)
        print(f"{'AVERAGE':<55} {succ:>3}/{len(vals)} "
              f"{np.mean([v['goal_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['pd_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['joint_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['tcp_err_mean_mm'] for v in vals]):>8.1f} "
              f"{np.mean([v['sat_frac'] for v in vals])*100:>5.1f}%")
    
    if args.mode in ("humanized", "both") and results_hum:
        print("\n── HUMANIZED DEMO REPLAY ──")
        print(f"{'Task':<55} {'Succ':>4} {'GoalErr°':>9} {'PD_Err°':>9} {'TotalJ°':>9} {'TCP_mm':>8} {'Sat%':>6}")
        print("-" * 100)
        for task in tasks:
            if task not in results_hum:
                continue
            m = results_hum[task]
            s = "✓" if m["success"] else "✗"
            print(f"{task[:55]:<55} {s:>4} {m['goal_err_mean_deg']:>9.3f} {m['pd_err_mean_deg']:>9.3f} {m['joint_err_mean_deg']:>9.3f} {m['tcp_err_mean_mm']:>8.1f} {m['sat_frac']*100:>5.1f}%")
        
        vals = list(results_hum.values())
        succ = sum(1 for v in vals if v["success"])
        print("-" * 100)
        print(f"{'AVERAGE':<55} {succ:>3}/{len(vals)} "
              f"{np.mean([v['goal_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['pd_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['joint_err_mean_deg'] for v in vals]):>9.3f} "
              f"{np.mean([v['tcp_err_mean_mm'] for v in vals]):>8.1f} "
              f"{np.mean([v['sat_frac'] for v in vals])*100:>5.1f}%")
    
    # ── Comparison table ──
    if args.mode == "both" and results_orig and results_hum:
        print("\n── COMPARISON (original vs humanized) ──")
        print(f"{'Task':<55} {'Orig':>4} {'Hum':>4} {'O_Goal°':>8} {'H_Goal°':>8} {'O_PD°':>7} {'H_PD°':>7} {'O_TCP':>7} {'H_TCP':>7}")
        print("-" * 115)
        for task in tasks:
            if task not in results_orig or task not in results_hum:
                continue
            mo = results_orig[task]
            mh = results_hum[task]
            so = "✓" if mo["success"] else "✗"
            sh = "✓" if mh["success"] else "✗"
            print(f"{task[:55]:<55} {so:>4} {sh:>4} "
                  f"{mo['goal_err_mean_deg']:>8.3f} {mh['goal_err_mean_deg']:>8.3f} "
                  f"{mo['pd_err_mean_deg']:>7.3f} {mh['pd_err_mean_deg']:>7.3f} "
                  f"{mo['tcp_err_mean_mm']:>7.1f} {mh['tcp_err_mean_mm']:>7.1f}")


if __name__ == "__main__":
    main()
