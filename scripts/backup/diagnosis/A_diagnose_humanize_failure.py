#!/usr/bin/env python3
"""
A_diagnose_humanize_failure.py
──────────────────────────────────────────────────────────────
Deep phase-by-phase TCP/orientation analysis comparing:
  1. Original demo vs original sim replay  (precheck data)
  2. Humanized trajectory vs humanized sim replay
  3. Critical phase detection (pick, place, contact, tail)
  4. Root cause analysis for humanized replay failures

Reads NPZ artifacts from the previous pipeline run.
"""

import argparse, os, sys, glob
import numpy as np

# ── Try to use mujoco for FK ──
try:
    import mujoco
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False

# ═══════════════════════════════════════════════════════════════
#  FK utility
# ═══════════════════════════════════════════════════════════════

def get_fk_engine(hdf5_path, suite):
    """Create env and return (model, data, tcp_id, env)."""
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    base = os.path.basename(hdf5_path)
    task_name = base[:-len("_demo.hdf5")] if base.endswith("_demo.hdf5") else base[:-5]

    B = get_benchmark(suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl, robots=["Panda"],
        controller="JOINT_POSITION", has_renderer=False,
        use_camera_obs=False, horizon=1000, ignore_done=True, hard_reset=True)
    sim = env.sim
    model = sim.model._model if hasattr(sim.model, '_model') else sim.model
    data = sim.data._data if hasattr(sim.data, '_data') else sim.data
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
    return model, data, tcp_id, env


def fk_trajectory(q_traj, model, data, tcp_id):
    """Compute TCP pos (T,3) and ori (T,3,3) from joint trajectory."""
    T = q_traj.shape[0]
    pos = np.zeros((T, 3))
    ori = np.zeros((T, 3, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_traj[t]
        mujoco.mj_forward(model, data)
        pos[t] = data.xpos[tcp_id].copy()
        ori[t] = data.xmat[tcp_id].reshape(3, 3).copy()
    return pos, ori


def ori_error_deg(R1, R2):
    """Rotation error in degrees between two rotation matrices."""
    R_err = R1 @ R2.T
    trace = np.clip(R_err.trace(), -1.0, 3.0)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return np.degrees(angle)


def compute_errors(pos1, ori1, pos2, ori2):
    """Compute position (mm) and orientation (deg) errors."""
    T = min(len(pos1), len(pos2))
    pos_err = np.linalg.norm(pos1[:T] - pos2[:T], axis=1) * 1000
    ori_err = np.array([ori_error_deg(ori1[t], ori2[t]) for t in range(T)])
    return pos_err, ori_err


def compute_jerk_rms(q, dt=0.05):
    """RMS jerk of joint trajectory."""
    vel = np.diff(q, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return np.sqrt(np.mean(jerk**2))


# ═══════════════════════════════════════════════════════════════
#  Phase detection
# ═══════════════════════════════════════════════════════════════

def detect_phases(gripper_cmds, approach_blend, T):
    """Detect critical phases from gripper commands and approach_blend.
    
    Returns dict of phase_name -> (start, end) frame ranges.
    """
    phases = {}
    
    # Detect gripper transitions
    transitions = []
    for t in range(1, T):
        prev = np.sign(gripper_cmds[t-1])
        curr = np.sign(gripper_cmds[t])
        if prev != curr and prev != 0 and curr != 0:
            direction = "close" if curr > 0 else "open"
            transitions.append((t, direction))
    
    # Build phase windows around transitions
    LEAD = 15  # frames before transition
    LAG = 10   # frames after transition
    
    for i, (t_trans, direction) in enumerate(transitions):
        s = max(0, t_trans - LEAD)
        e = min(T, t_trans + LAG)
        label = f"{'pick' if direction == 'close' else 'place'}_{i}"
        phases[label] = (s, e, t_trans, direction)
    
    # Tail phase: last 10% of trajectory
    tail_start = int(T * 0.90)
    phases["tail"] = (tail_start, T, T, "tail")
    
    # Contact phases: where approach_blend > 0.5
    if approach_blend is not None:
        in_contact = approach_blend > 0.5
        contact_starts = []
        in_run = False
        run_start = 0
        for t in range(T):
            if in_contact[t] and not in_run:
                run_start = t
                in_run = True
            elif not in_contact[t] and in_run:
                contact_starts.append((run_start, t))
                in_run = False
        if in_run:
            contact_starts.append((run_start, T))
        for ci, (cs, ce) in enumerate(contact_starts):
            phases[f"contact_{ci}"] = (cs, ce, cs, "contact")
    
    # Free-motion phases: where approach_blend == 0
    if approach_blend is not None:
        free_runs = []
        in_free = False
        run_start = 0
        for t in range(T):
            if approach_blend[t] < 0.1 and not in_free:
                run_start = t
                in_free = True
            elif approach_blend[t] >= 0.1 and in_free:
                if t - run_start > 10:  # only significant free runs
                    free_runs.append((run_start, t))
                in_free = False
        if in_free and T - run_start > 10:
            free_runs.append((run_start, T))
        for fi, (fs, fe) in enumerate(free_runs):
            phases[f"free_{fi}"] = (fs, fe, fs, "free")
    
    return phases, transitions


def phase_stats(pos_err, ori_err, start, end):
    """Compute stats for a phase slice."""
    pe = pos_err[start:end]
    oe = ori_err[start:end]
    if len(pe) == 0:
        return {"pos_mean": 0, "pos_max": 0, "ori_mean": 0, "ori_max": 0, "n": 0}
    return {
        "pos_mean": pe.mean(),
        "pos_max": pe.max(),
        "ori_mean": oe.mean(),
        "ori_max": oe.max(),
        "n": len(pe),
    }


# ═══════════════════════════════════════════════════════════════
#  Joint-level analysis
# ═══════════════════════════════════════════════════════════════

def analyze_joint_divergence(q_target, q_actual, phases, joint_names=None):
    """Find which joints diverge most in each phase."""
    if joint_names is None:
        joint_names = [f"J{i+1}" for i in range(7)]
    
    T = min(len(q_target), len(q_actual))
    joint_err = np.abs(q_target[:T] - q_actual[:T])  # (T, 7) in radians
    joint_err_deg = np.degrees(joint_err)
    
    results = {}
    for pname, (s, e, *_) in phases.items():
        if s >= T or e > T:
            continue
        pe = joint_err_deg[s:e]
        if len(pe) == 0:
            continue
        mean_per_joint = pe.mean(axis=0)
        max_per_joint = pe.max(axis=0)
        worst_joint = np.argmax(mean_per_joint)
        results[pname] = {
            "mean_per_joint": mean_per_joint,
            "max_per_joint": max_per_joint,
            "worst_joint": joint_names[worst_joint],
            "worst_mean_deg": mean_per_joint[worst_joint],
            "worst_max_deg": max_per_joint[worst_joint],
        }
    return results


# ═══════════════════════════════════════════════════════════════
#  Main analysis
# ═══════════════════════════════════════════════════════════════

def analyze_task(task_key, precheck_npz, humanized_npz, humanized_sim_npz,
                 hdf5_path, suite, model, data, tcp_id):
    """Full analysis for one task."""
    print(f"\n{'='*80}")
    print(f"  TASK: {task_key}")
    print(f"{'='*80}")
    
    # Load data
    pre = np.load(precheck_npz, allow_pickle=True)
    hum = np.load(humanized_npz, allow_pickle=True)
    hsim = np.load(humanized_sim_npz, allow_pickle=True)
    
    q_demo = hum["joint_states_demo"]       # (T, 7) original demo joints
    q_human = hum["joint_states_human"]      # (T, 7) humanized joints (target)
    q_sim_orig = pre["joint_states_sim"]     # (T, 7) sim replay of original demo
    q_sim_hum = hsim["joint_states_sim"]     # (T, 7) sim replay of humanized
    approach_blend = hum["approach_blend"]
    gripper_cmds = hum["gripper_commands_demo"]
    
    task_success_orig = bool(pre["task_success"])
    task_success_hum = bool(hsim["task_success"])
    
    T = len(q_demo)
    T_sim_orig = len(q_sim_orig)
    T_sim_hum = len(q_sim_hum)
    
    print(f"\n  Trajectory lengths: demo={T}, sim_orig={T_sim_orig}, "
          f"human={len(q_human)}, sim_hum={T_sim_hum}")
    print(f"  Success: original={'✓' if task_success_orig else '✗'}  "
          f"humanized={'✓' if task_success_hum else '✗'}")
    
    # === FK for all trajectories ===
    print(f"\n  Computing FK for 4 trajectories ...")
    pos_demo, ori_demo = fk_trajectory(q_demo, model, data, tcp_id)
    pos_sim_orig, ori_sim_orig = fk_trajectory(q_sim_orig[:T], model, data, tcp_id)
    pos_human, ori_human = fk_trajectory(q_human, model, data, tcp_id)
    pos_sim_hum, ori_sim_hum = fk_trajectory(q_sim_hum[:T], model, data, tcp_id)
    
    # === Compute errors ===
    # 1. Demo vs Original Sim (baseline tracking)
    pe_orig, oe_orig = compute_errors(pos_demo, ori_demo, pos_sim_orig, ori_sim_orig)
    # 2. Humanized target vs Humanized Sim (humanized tracking)
    pe_hum_track, oe_hum_track = compute_errors(pos_human, ori_human, pos_sim_hum, ori_sim_hum)
    # 3. Demo vs Humanized target (humanization displacement)
    pe_hum_vs_demo, oe_hum_vs_demo = compute_errors(pos_demo, ori_demo, pos_human, ori_human)
    # 4. Demo vs Humanized Sim (total deviation from demo)
    pe_total, oe_total = compute_errors(pos_demo, ori_demo, pos_sim_hum, ori_sim_hum)
    
    # === Overall stats ===
    print(f"\n  {'─'*70}")
    print(f"  OVERALL TCP TRACKING (mm / °)")
    print(f"  {'─'*70}")
    print(f"  {'Comparison':<40} {'Pos mean':>9} {'Pos max':>9} {'Ori mean':>9} {'Ori max':>9}")
    for label, pe, oe in [
        ("Demo → Orig Sim (baseline)", pe_orig, oe_orig),
        ("HumanTarget → HumSim (tracking)", pe_hum_track, oe_hum_track),
        ("Demo → HumanTarget (displacement)", pe_hum_vs_demo, oe_hum_vs_demo),
        ("Demo → HumSim (total deviation)", pe_total, oe_total),
    ]:
        print(f"  {label:<40} {pe.mean():>9.2f} {pe.max():>9.2f} {oe.mean():>9.2f} {oe.max():>9.2f}")
    
    # === Jerk ratios ===
    dt = 0.05
    jerk_demo = compute_jerk_rms(q_demo, dt)
    jerk_sim_orig = compute_jerk_rms(q_sim_orig[:T], dt)
    jerk_human = compute_jerk_rms(q_human, dt)
    jerk_sim_hum = compute_jerk_rms(q_sim_hum[:T], dt)
    
    print(f"\n  Jerk RMS: demo={jerk_demo:.1f}  sim_orig={jerk_sim_orig:.1f} "
          f"(ratio={jerk_sim_orig/jerk_demo:.3f})  "
          f"human={jerk_human:.1f}  sim_hum={jerk_sim_hum:.1f} "
          f"(ratio={jerk_sim_hum/jerk_human:.3f})")
    
    # === Phase detection ===
    phases, transitions = detect_phases(gripper_cmds, approach_blend, T)
    
    print(f"\n  {'─'*70}")
    print(f"  PHASES DETECTED")
    print(f"  {'─'*70}")
    print(f"  Gripper transitions: {transitions}")
    for pname, (s, e, *rest) in sorted(phases.items()):
        ab_mean = approach_blend[s:e].mean() if s < T and e <= T else 0
        print(f"  {pname:<20} frames [{s:>4d}-{e:>4d}] ({e-s:>3d}fr)  "
              f"blend_mean={ab_mean:.2f}")
    
    # === Per-phase analysis ===
    print(f"\n  {'─'*70}")
    print(f"  PER-PHASE TCP ERRORS")
    print(f"  {'─'*70}")
    print(f"  {'Phase':<20} {'Type':<12} | {'Pos mean':>8} {'Pos max':>8} {'Ori mean':>8} {'Ori max':>8}")
    print(f"  {'─'*75}")
    
    for pname in sorted(phases.keys()):
        s, e = phases[pname][0], phases[pname][1]
        if s >= T or e > T:
            continue
        
        # Baseline: Demo vs Orig Sim
        st_orig = phase_stats(pe_orig, oe_orig, s, min(e, len(pe_orig)))
        # Humanized tracking: HumanTarget vs HumSim  
        st_hum = phase_stats(pe_hum_track, oe_hum_track, s, min(e, len(pe_hum_track)))
        # Displacement: Demo vs HumanTarget
        st_disp = phase_stats(pe_hum_vs_demo, oe_hum_vs_demo, s, min(e, len(pe_hum_vs_demo)))
        # Total: Demo vs HumSim
        st_total = phase_stats(pe_total, oe_total, s, min(e, len(pe_total)))
        
        print(f"  {pname:<20} {'orig_trk':<12} | {st_orig['pos_mean']:>8.2f} {st_orig['pos_max']:>8.2f} "
              f"{st_orig['ori_mean']:>8.2f} {st_orig['ori_max']:>8.2f}")
        print(f"  {'':<20} {'hum_trk':<12} | {st_hum['pos_mean']:>8.2f} {st_hum['pos_max']:>8.2f} "
              f"{st_hum['ori_mean']:>8.2f} {st_hum['ori_max']:>8.2f}")
        print(f"  {'':<20} {'hum_disp':<12} | {st_disp['pos_mean']:>8.2f} {st_disp['pos_max']:>8.2f} "
              f"{st_disp['ori_mean']:>8.2f} {st_disp['ori_max']:>8.2f}")
        print(f"  {'':<20} {'total_dev':<12} | {st_total['pos_mean']:>8.2f} {st_total['pos_max']:>8.2f} "
              f"{st_total['ori_mean']:>8.2f} {st_total['ori_max']:>8.2f}")
        print(f"  {'─'*75}")
    
    # === Joint divergence in critical phases ===
    joint_names = ["J1(base)", "J2(shld)", "J3(arm)", "J4(elbow)", "J5(wrist1)", "J6(wrist2)", "J7(flange)"]
    
    print(f"\n  {'─'*70}")
    print(f"  JOINT-LEVEL DIVERGENCE (humanized target vs humanized sim)")
    print(f"  {'─'*70}")
    
    jdiv = analyze_joint_divergence(q_human, q_sim_hum[:T], phases, joint_names)
    for pname in sorted(jdiv.keys()):
        jd = jdiv[pname]
        print(f"  {pname:<20} worst={jd['worst_joint']} "
              f"(mean={jd['worst_mean_deg']:.2f}° max={jd['worst_max_deg']:.2f}°)")
        # Show all joints if any have large error
        if jd['worst_max_deg'] > 3.0:
            for ji in range(7):
                marker = " <<<" if jd['mean_per_joint'][ji] > 1.0 else ""
                print(f"    {joint_names[ji]:<14} mean={jd['mean_per_joint'][ji]:.2f}° "
                      f"max={jd['max_per_joint'][ji]:.2f}°{marker}")
    
    # === Comparison: where humanization makes biggest difference ===
    print(f"\n  {'─'*70}")
    print(f"  HUMANIZATION DISPLACEMENT (demo→humanized) per joint mean(°)")
    print(f"  {'─'*70}")
    
    q_diff = np.degrees(np.abs(q_demo[:T] - q_human[:T]))
    print(f"  Overall: {' '.join(f'{joint_names[j][:4]}={q_diff[:,j].mean():.1f}°' for j in range(7))}")
    for pname in sorted(phases.keys()):
        s, e = phases[pname][0], phases[pname][1]
        if s >= T or e > T or e - s < 3:
            continue
        pd = q_diff[s:e]
        worst_j = np.argmax(pd.mean(axis=0))
        print(f"  {pname:<20} worst={joint_names[worst_j][:6]} "
              f"{' '.join(f'{pd[:,j].mean():.1f}' for j in range(7))}")
    
    # === Gripper state analysis ===
    print(f"\n  {'─'*70}")
    print(f"  GRIPPER ANALYSIS")
    print(f"  {'─'*70}")
    
    gripper_sim_hum = hsim.get("gripper_states_sim", None)
    gripper_sim_orig = pre.get("gripper_states_sim", None)
    
    if gripper_sim_hum is not None and gripper_sim_orig is not None:
        for t_trans, direction in transitions:
            window = 5
            s = max(0, t_trans - window)
            e = min(T, t_trans + window + 1)
            
            # Check gripper qpos around transition
            gsim_h_slice = gripper_sim_hum[s:e] if len(gripper_sim_hum) >= e else None
            gsim_o_slice = gripper_sim_orig[s:e] if len(gripper_sim_orig) >= e else None
            
            print(f"\n  Transition at t={t_trans} ({direction}):")
            if gsim_h_slice is not None and gsim_o_slice is not None:
                for ti, t_abs in enumerate(range(s, e)):
                    g_orig = gsim_o_slice[ti]
                    g_hum = gsim_h_slice[ti]
                    cmd = gripper_cmds[t_abs] if t_abs < T else 0
                    # TCP positions at this frame
                    p_orig = pos_sim_orig[t_abs] if t_abs < len(pos_sim_orig) else [0,0,0]
                    p_hum = pos_sim_hum[t_abs] if t_abs < len(pos_sim_hum) else [0,0,0]
                    p_dist = np.linalg.norm(np.array(p_orig) - np.array(p_hum)) * 1000
                    
                    marker = " <<<" if t_abs == t_trans else ""
                    print(f"    t={t_abs:4d} cmd={cmd:+.0f}  "
                          f"grip_orig=[{g_orig[0]:.4f},{g_orig[1]:.4f}]  "
                          f"grip_hum=[{g_hum[0]:.4f},{g_hum[1]:.4f}]  "
                          f"tcp_delta={p_dist:.1f}mm{marker}")
    
    # === Critical frame-by-frame comparison around transitions ===
    print(f"\n  {'─'*70}")
    print(f"  FRAME-BY-FRAME TCP AT TRANSITIONS")
    print(f"  {'─'*70}")
    
    for t_trans, direction in transitions:
        s = max(0, t_trans - 3)
        e = min(T, t_trans + 8)
        print(f"\n  [{direction.upper()}] at t={t_trans}:")
        print(f"  {'t':>5} | {'orig_sim_pos':>30} | {'hum_sim_pos':>30} | {'Δpos mm':>8} {'Δori °':>8}")
        for t in range(s, e):
            if t >= len(pos_sim_orig) or t >= len(pos_sim_hum):
                break
            po = pos_sim_orig[t]
            ph = pos_sim_hum[t]
            dp = np.linalg.norm(po - ph) * 1000
            do = ori_error_deg(ori_sim_orig[t], ori_sim_hum[t]) if t < len(ori_sim_orig) and t < len(ori_sim_hum) else 0
            marker = " <<<" if t == t_trans else ""
            print(f"  {t:>5} | [{po[0]:+.4f},{po[1]:+.4f},{po[2]:+.4f}] | "
                  f"[{ph[0]:+.4f},{ph[1]:+.4f},{ph[2]:+.4f}] | "
                  f"{dp:>8.2f} {do:>8.2f}{marker}")
    
    # === Diagnosis ===
    print(f"\n  {'='*70}")
    print(f"  DIAGNOSIS for {task_key}")
    print(f"  {'='*70}")
    
    # Find the phase with worst total deviation
    worst_phase = None
    worst_pos = 0
    for pname in phases:
        s, e = phases[pname][0], phases[pname][1]
        st = phase_stats(pe_total, oe_total, s, min(e, len(pe_total)))
        if st["pos_max"] > worst_pos:
            worst_pos = st["pos_max"]
            worst_phase = pname
    
    if worst_phase:
        s, e = phases[worst_phase][0], phases[worst_phase][1]
        st_total_w = phase_stats(pe_total, oe_total, s, min(e, len(pe_total)))
        st_disp_w = phase_stats(pe_hum_vs_demo, oe_hum_vs_demo, s, min(e, len(pe_hum_vs_demo)))
        st_track_w = phase_stats(pe_hum_track, oe_hum_track, s, min(e, len(pe_hum_track)))
        
        print(f"\n  Worst phase: {worst_phase} (frames {s}-{e})")
        print(f"    Total deviation:     pos_max={st_total_w['pos_max']:.1f}mm  ori_max={st_total_w['ori_max']:.1f}°")
        print(f"    Humanization disp:   pos_max={st_disp_w['pos_max']:.1f}mm  ori_max={st_disp_w['ori_max']:.1f}°")
        print(f"    Tracking error:      pos_max={st_track_w['pos_max']:.1f}mm  ori_max={st_track_w['ori_max']:.1f}°")
        
        if st_disp_w['pos_max'] > st_track_w['pos_max'] * 2:
            print(f"  → Displacement dominates: humanization moves TCP too far from demo")
        elif st_track_w['pos_max'] > st_disp_w['pos_max'] * 2:
            print(f"  → Tracking dominates: sim can't follow humanized target (maybe contact)")
        else:
            print(f"  → Both displacement and tracking contribute equally")
    
    # Check if original sim also failed
    if not task_success_orig:
        print(f"\n  ⚠ Original demo also failed in sim — this demo has inherent nondeterminism")
    
    if not task_success_hum and task_success_orig:
        print(f"\n  ⚠ Original passed but humanized failed — humanization causes the failure")
        # Find the frame range where humanized diverges significantly
        big_dev_frames = np.where(pe_total > 15)[0]  # > 15mm
        if len(big_dev_frames) > 0:
            first_big = big_dev_frames[0]
            # Check which phase this falls in
            for pname, (s, e, *_) in phases.items():
                if s <= first_big <= e:
                    print(f"    First large deviation at t={first_big} (in phase: {pname})")
                    break
    
    return {
        "task_key": task_key,
        "T": T,
        "success_orig": task_success_orig,
        "success_hum": task_success_hum,
        "pe_orig_mean": pe_orig.mean(),
        "pe_hum_track_mean": pe_hum_track.mean(),
        "pe_hum_disp_mean": pe_hum_vs_demo.mean(),
        "pe_total_mean": pe_total.mean(),
        "phases": phases,
        "transitions": transitions,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default="/tmp/kp25_precheck_humanize")
    ap.add_argument("--suite", default="libero_10")
    args = ap.parse_args()
    
    DATASETS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "libero", "datasets")
    
    # Task definitions
    tasks = {
        "KS4": {
            "demo_idx": 0,
            "hdf5": os.path.join(DATASETS, args.suite,
                "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5"),
            "precheck_npz": os.path.join(args.base_dir, "precheck/KS4/precheck_demo_0.npz"),
            "humanized_npz": os.path.join(args.base_dir,
                "humanize/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo_v17/humanized_demo/demo_00/humanized.npz"),
            "humanized_sim_npz": os.path.join(args.base_dir,
                "humanize/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo_v17/humanized_demo/demo_00/humanized_sim.npz"),
        },
        "KS6": {
            "demo_idx": 2,
            "hdf5": os.path.join(DATASETS, args.suite,
                "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo.hdf5"),
            "precheck_npz": os.path.join(args.base_dir, "precheck/KS6/precheck_demo_2.npz"),
            "humanized_npz": os.path.join(args.base_dir,
                "humanize/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo_v17/humanized_demo/demo_02/humanized.npz"),
            "humanized_sim_npz": os.path.join(args.base_dir,
                "humanize/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo_v17/humanized_demo/demo_02/humanized_sim.npz"),
        },
        "LR1": {
            "demo_idx": 0,
            "hdf5": os.path.join(DATASETS, args.suite,
                "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo.hdf5"),
            "precheck_npz": os.path.join(args.base_dir, "precheck/LR1/precheck_demo_0.npz"),
            "humanized_npz": os.path.join(args.base_dir,
                "humanize/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo_v17/humanized_demo/demo_00/humanized.npz"),
            "humanized_sim_npz": os.path.join(args.base_dir,
                "humanize/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo_v17/humanized_demo/demo_00/humanized_sim.npz"),
        },
    }
    
    # Verify all files exist
    print("Checking data files ...")
    all_ok = True
    for tk, info in tasks.items():
        for key in ["precheck_npz", "humanized_npz", "humanized_sim_npz", "hdf5"]:
            if not os.path.isfile(info[key]):
                print(f"  MISSING: {tk}.{key} = {info[key]}")
                all_ok = False
    if not all_ok:
        print("Some files missing. Run A_run_precheck_humanize.py first.")
        sys.exit(1)
    print("All files OK.\n")
    
    # We need FK engines — create one per task (they use different BDDL)
    results = []
    for tk in ["KS4", "KS6", "LR1"]:
        info = tasks[tk]
        model, data, tcp_id, env = get_fk_engine(info["hdf5"], args.suite)
        try:
            res = analyze_task(
                tk,
                info["precheck_npz"],
                info["humanized_npz"],
                info["humanized_sim_npz"],
                info["hdf5"],
                args.suite,
                model, data, tcp_id)
            results.append(res)
        finally:
            try:
                env.close()
            except:
                pass
    
    # ── Final summary ──
    print(f"\n\n{'='*80}")
    print(f"  COMPARATIVE SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Task':<6} {'T':>4} {'Orig':>5} {'Hum':>5} | "
          f"{'Orig trk':>9} {'Hum trk':>8} {'Hum disp':>9} {'Total dev':>10}")
    print(f"  {'':6} {'':>4} {'':>5} {'':>5} | "
          f"{'pos mm':>9} {'pos mm':>8} {'pos mm':>9} {'pos mm':>10}")
    print(f"  {'─'*70}")
    for r in results:
        o = "✓" if r["success_orig"] else "✗"
        h = "✓" if r["success_hum"] else "✗"
        print(f"  {r['task_key']:<6} {r['T']:>4} {o:>5} {h:>5} | "
              f"{r['pe_orig_mean']:>9.2f} {r['pe_hum_track_mean']:>8.2f} "
              f"{r['pe_hum_disp_mean']:>9.2f} {r['pe_total_mean']:>10.2f}")


if __name__ == "__main__":
    main()
