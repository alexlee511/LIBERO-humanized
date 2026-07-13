#!/usr/bin/env python3
"""
A_tracking_detail.py — Per-timestep detailed TCP + joint tracking analysis

For the failing humanized tasks, records per-timestep:
  - q_target vs q_sim (per joint)
  - tcp_target vs tcp_sim (position)
  - approach_blend value
  - delta_q_target (how much target changed from previous step)
  - PD error (q_sim - goal_qpos)
  - TCP error in mm
  - Identifies spike frames where joint error > threshold

Outputs:
  1. Per-task CSV with all timestep data
  2. Spike analysis showing correlation with approach_blend transitions
  3. Summary comparison between original and humanized

This helps diagnose whether blend_deadzone causes abrupt transitions.
"""

import os, sys, argparse, time, csv
import numpy as np
import h5py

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


def fk_tcp(model, data, arm_qpos_idx, q_target, tcp_body_id):
    """FK: compute TCP pos from target joints."""
    saved = data.qpos.copy()
    data.qpos[arm_qpos_idx] = q_target
    mujoco.mj_forward(model, data)
    pos = data.xpos[tcp_body_id].copy()
    data.qpos[:] = saved
    mujoco.mj_forward(model, data)
    return pos


def replay_detailed(
    hdf5_path, suite, demo_idx, humanized_npz_path=None,
    controller_kp=120.0,
):
    """Replay and return per-timestep detailed tracking data."""
    f, d, states, actions, joint_states, gripper_states = load_demo(hdf5_path, demo_idx)
    
    joint_states_demo = joint_states.copy()
    gripper_commands_human = None
    approach_blend = None
    
    if humanized_npz_path is not None:
        npz = np.load(humanized_npz_path)
        joint_states = npz["joint_states_human"].astype(np.float32)
        gripper_commands_human = npz["gripper_commands_human"].astype(np.float32)
        if gripper_commands_human.ndim == 1:
            gripper_commands_human = gripper_commands_human[:, np.newaxis]
        if "approach_blend" in npz:
            approach_blend = npz["approach_blend"]
    
    dq_lim = dq_limits_from_joint_states(joint_states, margin=50.0)
    dq_max_demo = estimate_dq_scale_from_demo(joint_states_demo, actions)
    
    task_name = infer_task_name_from_filename(hdf5_path)
    B = get_benchmark(suite)()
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
        control_freq=20,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        use_camera_obs=False,
    )
    
    env.reset()
    if states is not None:
        env.set_init_state(states[0])
    
    base_env = get_base_env(env)
    robot = base_env.robots[0]
    ctrl = robot.controller
    
    ctrl.output_max = np.array(dq_lim, dtype=np.float32)
    ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
    ctrl.output_max[3] *= 2.0
    ctrl.output_min[3] *= 2.0
    ctrl.action_scale = None
    
    if controller_kp is not None:
        ctrl.kp = np.ones(7) * controller_kp
        ctrl.kd = 2 * np.sqrt(ctrl.kp)
    
    sim = base_env.sim
    raw_model, raw_data, mj_forward_fn, qpos = unwrap_mj(sim)
    arm_qpos_idx = get_panda_arm_qpos_indices(sim)
    low, high = get_action_bounds(env)
    
    tcp_body_id = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
    
    T = joint_states.shape[0]
    
    # Storage
    rows = []
    task_success = False
    task_success_step = None
    
    for t in range(T):
        q_target = joint_states[t].astype(np.float32)
        q_demo_t = joint_states_demo[t].astype(np.float32) if t < joint_states_demo.shape[0] else q_target
        
        if humanized_npz_path is not None:
            g_cmd = gripper_commands_human[t]
        else:
            g_cmd = actions[t][6]
        
        # Get q_sim BEFORE stepping (what the sim is AT right now)
        q_sim_before = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        tcp_sim_before = raw_data.xpos[tcp_body_id].copy()
        
        # Compute FK of target
        tcp_fk_target = fk_tcp(raw_model, raw_data, arm_qpos_idx, q_target, tcp_body_id)
        
        # Compute FK of demo target
        tcp_fk_demo = fk_tcp(raw_model, raw_data, arm_qpos_idx, q_demo_t, tcp_body_id)
        
        action = joints_target_to_action(
            sim=sim, base_env=base_env, raw_data=raw_data,
            arm_qpos_idx=arm_qpos_idx, q_target_7=q_target,
            dq_max_demo=dq_max_demo, g_cmd=g_cmd,
            action_dim=low.shape[0], Kp=1.8,
        )
        
        obs, rew, done, info = env.step(action)
        
        if done and not task_success:
            task_success = True
            task_success_step = t
        
        # Get q_sim AFTER stepping
        q_sim_after = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        tcp_sim_after = raw_data.xpos[tcp_body_id].copy()
        
        # Controller goal
        ctrl_goal = ctrl.goal_qpos.copy() if ctrl.goal_qpos is not None else q_target.copy()
        
        # Errors
        joint_err = q_sim_after - q_target  # signed
        joint_err_abs = np.abs(joint_err)
        joint_err_deg = np.degrees(joint_err_abs)
        
        pd_err = q_sim_after - ctrl_goal  # signed
        pd_err_deg = np.degrees(np.abs(pd_err))
        
        tcp_err_mm = np.linalg.norm(tcp_sim_after - tcp_fk_target) * 1000
        tcp_demo_err_mm = np.linalg.norm(tcp_sim_after - tcp_fk_demo) * 1000
        
        # Target delta (how much target changed from prev step)
        if t > 0:
            dq_target = joint_states[t] - joint_states[t-1]
            dq_target_deg = np.degrees(np.abs(dq_target))
        else:
            dq_target_deg = np.zeros(7)
        
        ab = approach_blend[t] if approach_blend is not None else 0.0
        
        row = {
            "t": t,
            "approach_blend": float(ab),
            "tcp_err_mm": float(tcp_err_mm),
            "tcp_demo_err_mm": float(tcp_demo_err_mm),
            "total_joint_err_deg": float(joint_err_deg.mean()),
            "max_joint_err_deg": float(joint_err_deg.max()),
            "pd_err_mean_deg": float(pd_err_deg.mean()),
            "dq_target_max_deg": float(dq_target_deg.max()),
        }
        for j in range(7):
            row[f"j{j+1}_target"] = float(np.degrees(q_target[j]))
            row[f"j{j+1}_sim"] = float(np.degrees(q_sim_after[j]))
            row[f"j{j+1}_err_deg"] = float(joint_err_deg[j])
            row[f"j{j+1}_pd_err_deg"] = float(pd_err_deg[j])
            row[f"j{j+1}_dq_target_deg"] = float(dq_target_deg[j])
        
        row["tcp_sim_x"] = float(tcp_sim_after[0])
        row["tcp_sim_y"] = float(tcp_sim_after[1])
        row["tcp_sim_z"] = float(tcp_sim_after[2])
        row["tcp_target_x"] = float(tcp_fk_target[0])
        row["tcp_target_y"] = float(tcp_fk_target[1])
        row["tcp_target_z"] = float(tcp_fk_target[2])
        
        rows.append(row)
    
    env.close()
    f.close()
    
    return {
        "rows": rows,
        "task_success": task_success,
        "task_success_step": task_success_step,
        "T": T,
        "approach_blend": approach_blend,
    }


def analyze_spikes(rows, approach_blend, threshold_deg=5.0):
    """Find spike frames and correlate with approach_blend transitions."""
    spikes = []
    for row in rows:
        if row["max_joint_err_deg"] > threshold_deg:
            spikes.append(row)
    
    # Find approach_blend transition frames (where blend crosses 0 boundary)
    blend_transitions = []
    if approach_blend is not None:
        for t in range(1, len(approach_blend)):
            prev = approach_blend[t-1]
            curr = approach_blend[t]
            # Rising edge: 0→>0
            if prev == 0.0 and curr > 0.0:
                blend_transitions.append((t, "rise", curr))
            # Falling edge: >0→0
            elif prev > 0.0 and curr == 0.0:
                blend_transitions.append((t, "fall", prev))
            # Large jump
            elif abs(curr - prev) > 0.2:
                blend_transitions.append((t, "jump", curr - prev))
    
    return spikes, blend_transitions


def print_spike_report(task_name, result, threshold_deg=5.0):
    """Print detailed spike analysis for one task."""
    rows = result["rows"]
    ab = result["approach_blend"]
    spikes, transitions = analyze_spikes(rows, ab, threshold_deg)
    
    print(f"\n{'='*100}")
    print(f"SPIKE ANALYSIS: {task_name}")
    print(f"Success: {'✓' if result['task_success'] else '✗'}  T={result['T']}")
    print(f"{'='*100}")
    
    # Overall stats
    mean_joint = np.mean([r["total_joint_err_deg"] for r in rows])
    max_joint = max(r["max_joint_err_deg"] for r in rows)
    mean_tcp = np.mean([r["tcp_err_mm"] for r in rows])
    max_tcp = max(r["tcp_err_mm"] for r in rows)
    
    print(f"Joint err: mean={mean_joint:.2f}° max={max_joint:.2f}°")
    print(f"TCP err:   mean={mean_tcp:.1f}mm max={max_tcp:.1f}mm")
    
    if ab is not None:
        n_approach = np.sum(ab > 0.0)
        print(f"Approach blend: {n_approach}/{len(ab)} frames > 0 ({100*n_approach/len(ab):.0f}%)")
    
    # Blend transitions
    if transitions:
        print(f"\nBlend transitions ({len(transitions)}):")
        for t, kind, val in transitions:
            print(f"  t={t:4d}: {kind} (val={val:+.3f})")
    
    # Spikes
    if spikes:
        print(f"\nSpike frames (>{threshold_deg}°): {len(spikes)}")
        print(f"{'t':>5} {'blend':>6} {'maxJ°':>7} {'meanJ°':>7} {'TCP_mm':>7} {'dq_max°':>7} | worst joints")
        print("-" * 80)
        for sp in spikes[:30]:  # limit output
            # Find worst joint
            worst_joints = []
            for j in range(7):
                if sp[f"j{j+1}_err_deg"] > threshold_deg * 0.5:
                    worst_joints.append(f"j{j+1}={sp[f'j{j+1}_err_deg']:.1f}°")
            print(f"{sp['t']:5d} {sp['approach_blend']:6.3f} {sp['max_joint_err_deg']:7.2f} "
                  f"{sp['total_joint_err_deg']:7.2f} {sp['tcp_err_mm']:7.1f} "
                  f"{sp['dq_target_max_deg']:7.2f} | {', '.join(worst_joints)}")
    else:
        print(f"\nNo spike frames above {threshold_deg}°")
    
    # Print key timestep windows around blend transitions
    if transitions and rows:
        print(f"\n--- Timestep detail around blend transitions ---")
        for t_trans, kind, val in transitions[:5]:
            window_start = max(0, t_trans - 3)
            window_end = min(len(rows), t_trans + 4)
            print(f"\n  Around t={t_trans} ({kind}, {val:+.3f}):")
            print(f"  {'t':>5} {'blend':>6} {'meanJ°':>7} {'maxJ°':>7} {'TCP':>6} {'dq_max°':>7} |  j1_e   j3_e   j5_e   j6_e   j7_e")
            for t in range(window_start, window_end):
                r = rows[t]
                marker = " <<<" if t == t_trans else ""
                print(f"  {r['t']:5d} {r['approach_blend']:6.3f} {r['total_joint_err_deg']:7.2f} "
                      f"{r['max_joint_err_deg']:7.2f} {r['tcp_err_mm']:6.1f} {r['dq_target_max_deg']:7.2f} | "
                      f"{r['j1_err_deg']:5.1f} {r['j3_err_deg']:5.1f} {r['j5_err_deg']:5.1f} "
                      f"{r['j6_err_deg']:5.1f} {r['j7_err_deg']:5.1f}{marker}")


def print_timestep_table(rows, start=0, end=None, every=1):
    """Print a compact timestep table."""
    if end is None:
        end = len(rows)
    
    print(f"{'t':>5} {'blend':>6} {'JErr°':>6} {'PD°':>5} {'TCP':>6} {'dq°':>5} | "
          f"{'j1e':>5} {'j2e':>5} {'j3e':>5} {'j4e':>5} {'j5e':>5} {'j6e':>5} {'j7e':>5}")
    print("-" * 105)
    for t in range(start, min(end, len(rows)), every):
        r = rows[t]
        print(f"{r['t']:5d} {r['approach_blend']:6.3f} {r['total_joint_err_deg']:6.2f} "
              f"{r['pd_err_mean_deg']:5.2f} {r['tcp_err_mm']:6.1f} {r['dq_target_max_deg']:5.2f} | "
              f"{r['j1_err_deg']:5.2f} {r['j2_err_deg']:5.2f} {r['j3_err_deg']:5.2f} "
              f"{r['j4_err_deg']:5.2f} {r['j5_err_deg']:5.2f} {r['j6_err_deg']:5.2f} {r['j7_err_deg']:5.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="Specific task shortnames (KS6, LR6, S1) or full names")
    ap.add_argument("--mode", choices=["original", "humanized", "both"], default="both")
    ap.add_argument("--projector", type=int, default=17)
    ap.add_argument("--kp", type=float, default=120.0)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--spike_threshold", type=float, default=5.0,
                    help="Joint error threshold (degrees) for spike detection")
    ap.add_argument("--print_every", type=int, default=5,
                    help="Print every N timesteps in detailed view")
    args = ap.parse_args()
    
    dataset_dir = os.path.join(
        os.path.dirname(DIR), "libero", "datasets", args.suite
    )
    
    # Task name shortcuts
    SHORTCUTS = {
        "KS3": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KS4": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "KS6": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
        "KS8": "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "LR1": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "LR2t": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LR2b": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "LR5": "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "LR6": "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "S1": "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
    }
    
    if args.tasks:
        tasks = []
        for t in args.tasks:
            if t in SHORTCUTS:
                tasks.append(SHORTCUTS[t])
            else:
                tasks.append(t)
    else:
        tasks = sorted([
            f.replace("_demo.hdf5", "")
            for f in os.listdir(dataset_dir)
            if f.endswith("_demo.hdf5")
        ])
    
    print(f"Suite: {args.suite}, kp={args.kp}, demo={args.demo_idx}")
    print(f"Tasks: {len(tasks)}")
    print(f"Mode: {args.mode}")
    print()
    
    out_dir = args.out_dir
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    
    all_results = {}
    
    for i, task in enumerate(tasks):
        short = task[:60]
        print(f"\n{'#'*100}")
        print(f"[{i+1}/{len(tasks)}] {short}")
        print(f"{'#'*100}")
        
        hdf5_path = os.path.join(dataset_dir, f"{task}_demo.hdf5")
        if not os.path.exists(hdf5_path):
            print(f"  SKIP: hdf5 not found")
            continue
        
        task_results = {}
        
        # Original
        if args.mode in ("original", "both"):
            print(f"\n  ── ORIGINAL ──")
            result_orig = replay_detailed(
                hdf5_path, args.suite, args.demo_idx,
                humanized_npz_path=None,
                controller_kp=args.kp,
            )
            task_results["original"] = result_orig
            
            print(f"  Success: {'✓' if result_orig['task_success'] else '✗'}")
            print(f"\n  Every {args.print_every} timesteps (original):")
            print_timestep_table(result_orig["rows"], every=args.print_every)
        
        # Humanized
        if args.mode in ("humanized", "both"):
            hum_npz = os.path.join(
                DIR, "result", f"check_v{args.projector}", args.suite,
                f"{task}_demo_v{args.projector}",
                "humanized_demo", f"demo_{args.demo_idx:02d}", "humanized.npz"
            )
            if not os.path.exists(hum_npz):
                print(f"\n  SKIP humanized: npz not found")
            else:
                print(f"\n  ── HUMANIZED ──")
                result_hum = replay_detailed(
                    hdf5_path, args.suite, args.demo_idx,
                    humanized_npz_path=hum_npz,
                    controller_kp=args.kp,
                )
                task_results["humanized"] = result_hum
                
                print(f"  Success: {'✓' if result_hum['task_success'] else '✗'}")
                print(f"\n  Every {args.print_every} timesteps (humanized):")
                print_timestep_table(result_hum["rows"], every=args.print_every)
                
                # Spike analysis
                print_spike_report(task, result_hum, threshold_deg=args.spike_threshold)
                
                # Compare original vs humanized at spike frames
                if "original" in task_results:
                    rows_o = task_results["original"]["rows"]
                    rows_h = result_hum["rows"]
                    T = min(len(rows_o), len(rows_h))
                    
                    print(f"\n  ── SIDE-BY-SIDE at worst humanized frames ──")
                    # Sort humanized frames by error
                    worst_frames = sorted(range(T), key=lambda t: rows_h[t]["max_joint_err_deg"], reverse=True)[:15]
                    print(f"  {'t':>5} {'blend':>6} | {'O_TCP':>6} {'H_TCP':>6} | {'O_maxJ':>6} {'H_maxJ':>6} | {'O_PD':>5} {'H_PD':>5} | H worst joints")
                    print("  " + "-" * 95)
                    for t in sorted(worst_frames):
                        ro = rows_o[t]
                        rh = rows_h[t]
                        worst_joints = []
                        for j in range(7):
                            je = rh[f"j{j+1}_err_deg"]
                            if je > args.spike_threshold * 0.5:
                                worst_joints.append(f"j{j+1}={je:.1f}°")
                        print(f"  {t:5d} {rh['approach_blend']:6.3f} | "
                              f"{ro['tcp_err_mm']:6.1f} {rh['tcp_err_mm']:6.1f} | "
                              f"{ro['max_joint_err_deg']:6.2f} {rh['max_joint_err_deg']:6.2f} | "
                              f"{ro['pd_err_mean_deg']:5.2f} {rh['pd_err_mean_deg']:5.2f} | "
                              f"{', '.join(worst_joints)}")
        
        all_results[task] = task_results
        
        # Save CSV if requested
        if out_dir:
            for mode_name, res in task_results.items():
                shortname = task[:50].replace(" ", "_")
                csv_path = os.path.join(out_dir, f"{shortname}_{mode_name}.csv")
                with open(csv_path, "w", newline="") as cf:
                    writer = csv.DictWriter(cf, fieldnames=res["rows"][0].keys())
                    writer.writeheader()
                    writer.writerows(res["rows"])
                print(f"  Saved: {csv_path}")
    
    # Final summary
    print(f"\n\n{'='*100}")
    print("FINAL SUMMARY")
    print(f"{'='*100}")
    for task in tasks:
        if task not in all_results:
            continue
        tr = all_results[task]
        short = task[:55]
        
        o_succ = "—"
        h_succ = "—"
        o_tcp = "—"
        h_tcp = "—"
        o_jerr = "—"
        h_jerr = "—"
        
        if "original" in tr:
            rows = tr["original"]["rows"]
            o_succ = "✓" if tr["original"]["task_success"] else "✗"
            o_tcp = f"{np.mean([r['tcp_err_mm'] for r in rows]):.1f}"
            o_jerr = f"{np.mean([r['total_joint_err_deg'] for r in rows]):.2f}"
        
        if "humanized" in tr:
            rows = tr["humanized"]["rows"]
            h_succ = "✓" if tr["humanized"]["task_success"] else "✗"
            h_tcp = f"{np.mean([r['tcp_err_mm'] for r in rows]):.1f}"
            h_jerr = f"{np.mean([r['total_joint_err_deg'] for r in rows]):.2f}"
        
        print(f"{short:<55}  Orig:{o_succ} tcp={o_tcp:>5}mm j={o_jerr:>5}°  |  Hum:{h_succ} tcp={h_tcp:>5}mm j={h_jerr:>5}°")


if __name__ == "__main__":
    main()
