#!/usr/bin/env python3
"""
A_cross_task_failure_analysis.py
════════════════════════════════════════════════════════════════
Deep-dive failure analysis across all completed libero_10 tasks.

For every demo in each task:
  1. Load original demo (HDF5) → ee_pos, ee_ori (axis-angle), joint_states, gripper
  2. Load humanized replay (humanized_sim.npz) → ee_pos, ee_quat, joint_states_sim,
     joint_states_demo (desired), gripper_commands, task_success
  3. Identify critical phases: GRASP (gripper closes), RELEASE (gripper opens)
  4. Compute TCP position error, orientation error, per-joint humanization error
  5. Compare PASS vs FAIL distributions at each critical phase
  6. Generate per-task and cross-task analysis

Data layout:
  - Original Demo: HDF5  → obs/ee_pos(T,3), obs/ee_ori(T,3 axis-angle), obs/joint_states(T,7), obs/gripper_states(T,2)
  - Humanized Replay:  humanized_sim.npz → ee_pos(T,3), ee_quat(T,4), joint_states_sim(T,7), joint_states_demo(T,7),
                        joint_states_human(T,7), gripper_commands_human(T,), gripper_commands(T,), task_success
"""

import os
import sys
import glob
import argparse
import numpy as np
import h5py
import csv

# ══════════════════════════════════════════════════════════════
#  Math helpers
# ══════════════════════════════════════════════════════════════

def axisangle_to_quat(aa):
    """Convert axis-angle (3,) to quaternion (4,) [w,x,y,z]."""
    angle = np.linalg.norm(aa)
    if angle < 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = aa / angle
    half = angle / 2.0
    w = np.cos(half)
    xyz = axis * np.sin(half)
    return np.array([w, xyz[0], xyz[1], xyz[2]])


def quat_angle(q1, q2):
    """Angle in degrees between two quaternions [w,x,y,z]."""
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    q2 = q2 / (np.linalg.norm(q2) + 1e-12)
    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def identify_critical_phases(gripper_cmds, window=5):
    """
    Identify GRASP and RELEASE events from gripper commands.
    GRASP: gripper command transitions from open (>=0) to closed (<0) → "close"
    RELEASE: gripper command transitions from closed (<0) to open (>=0)
    
    Returns list of dicts: {'type': 'grasp'/'release', 'step': int, 'window': (start, end)}
    """
    events = []
    if len(gripper_cmds) < 2:
        return events
    
    # Binarize: 1 = open, 0 = closed
    binary = (gripper_cmds >= 0).astype(int)
    
    for t in range(1, len(binary)):
        if binary[t-1] == 1 and binary[t] == 0:
            # Grasp event
            start = max(0, t - window)
            end = min(len(gripper_cmds) - 1, t + window)
            events.append({'type': 'grasp', 'step': t, 'window': (start, end)})
        elif binary[t-1] == 0 and binary[t] == 1:
            # Release event
            start = max(0, t - window)
            end = min(len(gripper_cmds) - 1, t + window)
            events.append({'type': 'release', 'step': t, 'window': (start, end)})
    
    return events


def xyzw_to_wxyz(q):
    """Convert quaternion from [x,y,z,w] → [w,x,y,z] format."""
    return np.array([q[3], q[0], q[1], q[2]])


def compute_tcp_errors_at_events(orig_pos, orig_ori_aa, replay_pos, replay_quat_xyzw, events, T_orig, T_replay):
    """
    Compute TCP position and orientation errors at each event.
    
    orig_pos: (T_orig, 3), orig_ori_aa: (T_orig, 3) axis-angle
    replay_pos: (T_replay, 3), replay_quat_xyzw: (T_replay, 4) [x,y,z,w] (MuJoCo convention)
    events: list of dicts with 'step' and 'window'
    
    Returns list of dicts with pos_error_mm, ori_error_deg, pos_xyz_error_mm, etc.
    """
    results = []
    T_min = min(T_orig, T_replay)
    
    for evt in events:
        t = evt['step']
        ws, we = evt['window']
        
        # Clamp to valid range
        t_c = min(t, T_min - 1)
        ws_c = min(ws, T_min - 1)
        we_c = min(we, T_min - 1)
        
        # Position error at event step
        pos_err = (replay_pos[t_c] - orig_pos[t_c]) * 1000  # mm
        pos_dist = np.linalg.norm(pos_err)
        
        # Orientation error at event step (convert xyzw → wxyz for comparison)
        orig_q = axisangle_to_quat(orig_ori_aa[t_c])  # returns [w,x,y,z]
        replay_q = xyzw_to_wxyz(replay_quat_xyzw[t_c])
        ori_err = quat_angle(orig_q, replay_q)
        
        # Window average errors
        pos_errs_window = []
        ori_errs_window = []
        for ti in range(ws_c, we_c + 1):
            pe = np.linalg.norm((replay_pos[ti] - orig_pos[ti]) * 1000)
            oq = axisangle_to_quat(orig_ori_aa[ti])
            rq = xyzw_to_wxyz(replay_quat_xyzw[ti])
            oe = quat_angle(oq, rq)
            pos_errs_window.append(pe)
            ori_errs_window.append(oe)
        
        results.append({
            'type': evt['type'],
            'step': t,
            'pos_error_mm': pos_dist,
            'pos_xyz_mm': pos_err,  # (dx, dy, dz) in mm
            'ori_error_deg': ori_err,
            'window_pos_mean_mm': np.mean(pos_errs_window),
            'window_ori_mean_deg': np.mean(ori_errs_window),
        })
    
    return results


def compute_joint_humanization(orig_joints, desired_joints, events, T):
    """Compute per-joint humanization magnitude at events."""
    results = []
    joint_names = ['J1(shoulder_pan)', 'J2(shoulder_lift)', 'J3(upperarm_roll)',
                   'J4(elbow_flex)', 'J5(forearm_roll)', 'J6(wrist_flex)', 'J7(wrist_roll)']
    
    for evt in events:
        t = min(evt['step'], T - 1)
        ws, we = evt['window']
        ws = min(ws, T - 1)
        we = min(we, T - 1)
        
        # Per-joint humanization at event step
        joint_diff = np.abs(np.degrees(desired_joints[t] - orig_joints[t]))
        
        # Window average
        joint_diffs_window = []
        for ti in range(ws, we + 1):
            jd = np.abs(np.degrees(desired_joints[ti] - orig_joints[ti]))
            joint_diffs_window.append(jd)
        joint_window_mean = np.mean(joint_diffs_window, axis=0) if joint_diffs_window else joint_diff
        
        # Which joint contributes the most?
        max_joint_idx = np.argmax(joint_diff)
        
        results.append({
            'type': evt['type'],
            'step': t,
            'per_joint_deg': joint_diff,  # (7,)
            'per_joint_window_mean_deg': joint_window_mean,  # (7,)
            'max_joint_idx': max_joint_idx,
            'max_joint_name': joint_names[max_joint_idx],
            'max_joint_deg': joint_diff[max_joint_idx],
            'total_humanization_deg': np.sum(joint_diff),
        })
    
    return results


def compute_tracking_error(desired_joints, actual_joints, events, T):
    """Compute joint tracking error (desired vs actual) at events."""
    results = []
    for evt in events:
        t = min(evt['step'], T - 1)
        tracking_err = np.abs(np.degrees(actual_joints[t] - desired_joints[t]))
        results.append({
            'type': evt['type'],
            'step': t,
            'per_joint_tracking_deg': tracking_err,
            'max_tracking_deg': np.max(tracking_err),
            'mean_tracking_deg': np.mean(tracking_err),
        })
    return results


# ══════════════════════════════════════════════════════════════
#  Per-task analysis
# ══════════════════════════════════════════════════════════════

def analyze_task(task_name, task_dir, hdf5_path, num_demos=50):
    """Analyze all demos for a single task. Returns per-demo records."""
    records = []
    demo_suffix = os.path.basename(task_dir)  # e.g. KITCHEN_SCENE3_..._demo
    
    with h5py.File(hdf5_path, 'r') as hdf5:
        for demo_idx in range(num_demos):
            tag = f"demo_{demo_idx:02d}"
            hdf5_demo_key = f"demo_{demo_idx}"  # HDF5 uses no zero-padding
            hdf5_key = f"data/{hdf5_demo_key}"
            
            # Check data exists
            sim_path = os.path.join(task_dir, "humanized_demo", tag, "humanized_sim.npz")
            success_path = os.path.join(task_dir, "humanized_demo", tag, f"success_demo_{demo_idx}.txt")
            
            if not os.path.exists(sim_path):
                continue
            if hdf5_demo_key not in hdf5['data']:
                continue
            
            # Parse success
            hum_success = None
            demo_success = None
            if os.path.exists(success_path):
                with open(success_path) as sf:
                    for line in sf:
                        line = line.strip()
                        if line.startswith("task_success="):
                            hum_success = line.split("=", 1)[1] == "True"
                        elif line.startswith("demo_replay_success="):
                            demo_success = line.split("=", 1)[1] == "True"
            
            if hum_success is None:
                continue
            
            # Load original demo from HDF5
            orig_pos = np.array(hdf5[f'{hdf5_key}/obs/ee_pos'])        # (T, 3)
            orig_ori = np.array(hdf5[f'{hdf5_key}/obs/ee_ori'])        # (T, 3) axis-angle
            orig_joints = np.array(hdf5[f'{hdf5_key}/obs/joint_states'])  # (T, 7)
            orig_gripper = np.array(hdf5[f'{hdf5_key}/obs/gripper_states'])  # (T, 2)
            T_orig = len(orig_pos)
            
            # Load humanized replay from sim npz
            sim_data = np.load(sim_path, allow_pickle=True)
            replay_pos = sim_data['ee_pos']          # (T, 3)
            replay_quat = sim_data['ee_quat']        # (T, 4)
            desired_joints = sim_data['joint_states_demo']  # (T, 7) humanized desired
            actual_joints = sim_data['joint_states_sim']    # (T, 7) replayed actual
            orig_joints_npz = sim_data['joint_states_human']  # (T, 7) original human
            gripper_cmds = sim_data['gripper_commands_human']  # (T,) original gripper
            task_success = bool(sim_data['task_success'])
            T_replay = len(replay_pos)
            T_min = min(T_orig, T_replay)
            
            # Identify critical phases from original gripper commands
            events = identify_critical_phases(gripper_cmds, window=5)
            
            if not events:
                # Fallback: try using the gripper_commands (humanized)
                gripper_cmds_hum = sim_data['gripper_commands']
                events = identify_critical_phases(gripper_cmds_hum, window=5)
            
            # Compute TCP errors at events
            tcp_errs = compute_tcp_errors_at_events(
                orig_pos, orig_ori, replay_pos, replay_quat, events, T_orig, T_replay
            )
            
            # Compute joint humanization at events
            joint_hum = compute_joint_humanization(
                orig_joints_npz[:T_min], desired_joints[:T_min], events, T_min
            )
            
            # Compute tracking error at events
            tracking = compute_tracking_error(
                desired_joints[:T_min], actual_joints[:T_min], events, T_min
            )
            
            # Overall trajectory errors
            T_cmp = T_min
            overall_pos_err = np.linalg.norm((replay_pos[:T_cmp] - orig_pos[:T_cmp]) * 1000, axis=1)  # mm
            overall_ori_err = np.array([
                quat_angle(axisangle_to_quat(orig_ori[t]), xyzw_to_wxyz(replay_quat[t]))
                for t in range(T_cmp)
            ])
            overall_joint_hum = np.abs(np.degrees(desired_joints[:T_cmp] - orig_joints_npz[:T_cmp]))
            overall_tracking = np.abs(np.degrees(actual_joints[:T_cmp] - desired_joints[:T_cmp]))
            
            # Tail phase (last 15% of trajectory)
            tail_start = int(T_cmp * 0.85)
            tail_pos_err = overall_pos_err[tail_start:]
            tail_ori_err = overall_ori_err[tail_start:]
            
            # Classify status
            if hum_success and (demo_success is None or demo_success):
                status = "BOTH_PASS"
            elif hum_success and demo_success == False:
                status = "HUM_ONLY_PASS"
            elif not hum_success and (demo_success is None or demo_success):
                status = "HUM_FAIL"
            else:
                status = "BOTH_FAIL"
            
            record = {
                'task': task_name,
                'demo_idx': demo_idx,
                'hum_success': hum_success,
                'demo_success': demo_success,
                'status': status,
                'T_orig': T_orig,
                'T_replay': T_replay,
                'n_events': len(events),
                'events': events,
                'tcp_errors': tcp_errs,
                'joint_humanization': joint_hum,
                'tracking_errors': tracking,
                # Summary stats
                'overall_pos_mean_mm': np.mean(overall_pos_err),
                'overall_pos_max_mm': np.max(overall_pos_err),
                'overall_ori_mean_deg': np.mean(overall_ori_err),
                'overall_ori_max_deg': np.max(overall_ori_err),
                'tail_pos_mean_mm': np.mean(tail_pos_err) if len(tail_pos_err) else 0,
                'tail_ori_mean_deg': np.mean(tail_ori_err) if len(tail_ori_err) else 0,
                'mean_tracking_deg': np.mean(overall_tracking),
                'max_tracking_deg': np.max(overall_tracking),
                'mean_humanization_deg': np.mean(overall_joint_hum),
                'max_humanization_deg': np.max(overall_joint_hum),
            }
            
            # Extract per-event-type aggregates
            for evt_type in ['grasp', 'release']:
                type_tcp = [e for e in tcp_errs if e['type'] == evt_type]
                type_jnt = [e for e in joint_hum if e['type'] == evt_type]
                type_trk = [e for e in tracking if e['type'] == evt_type]
                
                if type_tcp:
                    record[f'{evt_type}_pos_mean_mm'] = np.mean([e['pos_error_mm'] for e in type_tcp])
                    record[f'{evt_type}_pos_max_mm'] = np.max([e['pos_error_mm'] for e in type_tcp])
                    record[f'{evt_type}_ori_mean_deg'] = np.mean([e['ori_error_deg'] for e in type_tcp])
                    record[f'{evt_type}_pos_xyz_mm'] = np.mean([e['pos_xyz_mm'] for e in type_tcp], axis=0)
                else:
                    record[f'{evt_type}_pos_mean_mm'] = np.nan
                    record[f'{evt_type}_pos_max_mm'] = np.nan
                    record[f'{evt_type}_ori_mean_deg'] = np.nan
                    record[f'{evt_type}_pos_xyz_mm'] = np.array([np.nan, np.nan, np.nan])
                
                if type_jnt:
                    record[f'{evt_type}_hum_per_joint'] = np.mean([e['per_joint_deg'] for e in type_jnt], axis=0)
                    record[f'{evt_type}_hum_max_joint'] = np.max([e['max_joint_deg'] for e in type_jnt])
                    # Most common max joint
                    max_joints = [e['max_joint_idx'] for e in type_jnt]
                    record[f'{evt_type}_dominant_joint'] = max(set(max_joints), key=max_joints.count)
                else:
                    record[f'{evt_type}_hum_per_joint'] = np.full(7, np.nan)
                    record[f'{evt_type}_hum_max_joint'] = np.nan
                    record[f'{evt_type}_dominant_joint'] = -1
                
                if type_trk:
                    record[f'{evt_type}_tracking_mean_deg'] = np.mean([e['mean_tracking_deg'] for e in type_trk])
                else:
                    record[f'{evt_type}_tracking_mean_deg'] = np.nan
            
            records.append(record)
    
    return records


# ══════════════════════════════════════════════════════════════
#  Reporting
# ══════════════════════════════════════════════════════════════

def print_task_report(task_name, records, out_file=None):
    """Print detailed per-task failure analysis."""
    lines = []
    def p(s=""):
        lines.append(s)
    
    short = task_name[:60]
    n = len(records)
    n_pass = sum(1 for r in records if r['hum_success'])
    n_fail = n - n_pass
    n_demo_pass = sum(1 for r in records if r.get('demo_success', True))
    n_demo_fail = n - n_demo_pass
    
    p(f"\n{'='*80}")
    p(f"  TASK: {short}")
    p(f"  Demos: {n}  |  H_SR: {n_pass}/{n} ({100*n_pass/n:.1f}%)  |  D_SR: {n_demo_pass}/{n} ({100*n_demo_pass/n:.1f}%)")
    p(f"{'='*80}")
    
    pass_recs = [r for r in records if r['hum_success']]
    fail_recs = [r for r in records if not r['hum_success']]
    
    joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']
    
    # ── Overall trajectory errors ──
    p(f"\n  ┌─────────────────────────────────────────────────────────────┐")
    p(f"  │  OVERALL TRAJECTORY ERRORS (Replay vs Original Demo)       │")
    p(f"  ├───────────────────┬────────────────────┬────────────────────┤")
    p(f"  │                   │    PASS (n={len(pass_recs):3d})     │    FAIL (n={len(fail_recs):3d})     │")
    p(f"  ├───────────────────┼────────────────────┼────────────────────┤")
    
    for label, key in [
        ("TCP pos mean(mm)", "overall_pos_mean_mm"),
        ("TCP pos max(mm) ", "overall_pos_max_mm"),
        ("TCP ori mean(°) ", "overall_ori_mean_deg"),
        ("TCP ori max(°)  ", "overall_ori_max_deg"),
        ("Tail pos mean(mm)", "tail_pos_mean_mm"),
        ("Tail ori mean(°)", "tail_ori_mean_deg"),
        ("Track mean(°)   ", "mean_tracking_deg"),
        ("Track max(°)    ", "max_tracking_deg"),
        ("Hum mean(°)     ", "mean_humanization_deg"),
    ]:
        p_val = np.mean([r[key] for r in pass_recs]) if pass_recs else np.nan
        f_val = np.mean([r[key] for r in fail_recs]) if fail_recs else np.nan
        marker = " ◄◄" if not np.isnan(f_val) and not np.isnan(p_val) and f_val > p_val * 1.3 else ""
        p(f"  │ {label} │ {p_val:>16.2f}   │ {f_val:>16.2f}{marker:3s}│")
    
    p(f"  └───────────────────┴────────────────────┴────────────────────┘")
    
    # ── Critical phase errors: GRASP ──
    for phase in ['grasp', 'release']:
        p(f"\n  ── {phase.upper()} PHASE ──")
        p(f"  {'Metric':<25} {'PASS':>12} {'FAIL':>12} {'Δ':>10}")
        p(f"  {'-'*62}")
        
        for label, key in [
            ("TCP pos (mm)", f"{phase}_pos_mean_mm"),
            ("TCP ori (°)", f"{phase}_ori_mean_deg"),
            ("Tracking (°)", f"{phase}_tracking_mean_deg"),
            ("Humanization max(°)", f"{phase}_hum_max_joint"),
        ]:
            p_vals = [r[key] for r in pass_recs if not np.isnan(r.get(key, np.nan))]
            f_vals = [r[key] for r in fail_recs if not np.isnan(r.get(key, np.nan))]
            p_mean = np.mean(p_vals) if p_vals else np.nan
            f_mean = np.mean(f_vals) if f_vals else np.nan
            delta = f_mean - p_mean if not np.isnan(p_mean) and not np.isnan(f_mean) else np.nan
            d_str = f"{delta:+.2f}" if not np.isnan(delta) else "N/A"
            marker = " ◄" if not np.isnan(delta) and delta > 0 else ""
            p(f"  {label:<25} {p_mean:>12.2f} {f_mean:>12.2f} {d_str:>10}{marker}")
        
        # Per-joint humanization at this phase
        p(f"\n  Per-joint humanization at {phase} (°):")
        p_joints = [r[f'{phase}_hum_per_joint'] for r in pass_recs 
                     if not np.any(np.isnan(r.get(f'{phase}_hum_per_joint', np.full(7, np.nan))))]
        f_joints = [r[f'{phase}_hum_per_joint'] for r in fail_recs 
                     if not np.any(np.isnan(r.get(f'{phase}_hum_per_joint', np.full(7, np.nan))))]
        
        if p_joints or f_joints:
            p(f"  {'Joint':<8} {'PASS':>10} {'FAIL':>10} {'Δ':>10}")
            p(f"  {'-'*42}")
            p_mean_j = np.mean(p_joints, axis=0) if p_joints else np.full(7, np.nan)
            f_mean_j = np.mean(f_joints, axis=0) if f_joints else np.full(7, np.nan)
            for ji, jn in enumerate(joint_names):
                delta = f_mean_j[ji] - p_mean_j[ji]
                marker = " ◄" if not np.isnan(delta) and delta > 1.0 else ""
                p(f"  {jn:<8} {p_mean_j[ji]:>10.2f} {f_mean_j[ji]:>10.2f} {delta:>+10.2f}{marker}")
        
        # Position error components (dx, dy, dz)
        p(f"\n  TCP position error components at {phase} (mm):")
        p_xyz = [r[f'{phase}_pos_xyz_mm'] for r in pass_recs 
                  if not np.any(np.isnan(r.get(f'{phase}_pos_xyz_mm', np.full(3, np.nan))))]
        f_xyz = [r[f'{phase}_pos_xyz_mm'] for r in fail_recs 
                  if not np.any(np.isnan(r.get(f'{phase}_pos_xyz_mm', np.full(3, np.nan))))]
        
        if p_xyz or f_xyz:
            p(f"  {'Axis':<8} {'PASS mean':>10} {'PASS abs':>10} {'FAIL mean':>10} {'FAIL abs':>10}")
            p(f"  {'-'*52}")
            p_mean_xyz = np.mean(p_xyz, axis=0) if p_xyz else np.full(3, np.nan)
            f_mean_xyz = np.mean(f_xyz, axis=0) if f_xyz else np.full(3, np.nan)
            p_abs_xyz = np.mean(np.abs(p_xyz), axis=0) if p_xyz else np.full(3, np.nan)
            f_abs_xyz = np.mean(np.abs(f_xyz), axis=0) if f_xyz else np.full(3, np.nan)
            for ai, an in enumerate(['X', 'Y', 'Z']):
                marker = " ◄" if not np.isnan(f_abs_xyz[ai]) and f_abs_xyz[ai] > p_abs_xyz[ai] * 1.3 else ""
                p(f"  {an:<8} {p_mean_xyz[ai]:>+10.2f} {p_abs_xyz[ai]:>10.2f} {f_mean_xyz[ai]:>+10.2f} {f_abs_xyz[ai]:>10.2f}{marker}")
    
    # ── Dominant failure joint at release ──
    fail_release_joints = [r['release_dominant_joint'] for r in fail_recs 
                           if r.get('release_dominant_joint', -1) >= 0]
    if fail_release_joints:
        p(f"\n  ── DOMINANT JOINT AT FAILED RELEASES ──")
        from collections import Counter
        counts = Counter(fail_release_joints)
        total = len(fail_release_joints)
        for ji in sorted(counts.keys()):
            pct = 100 * counts[ji] / total
            p(f"  {joint_names[ji]}: {counts[ji]}/{total} ({pct:.0f}%)")
    
    # ── Is it position or orientation? ──
    p(f"\n  ── DISCRIMINATOR ANALYSIS: Position vs Orientation ──")
    if pass_recs and fail_recs:
        # At release
        p_release_pos = [r['release_pos_mean_mm'] for r in pass_recs if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        f_release_pos = [r['release_pos_mean_mm'] for r in fail_recs if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        p_release_ori = [r['release_ori_mean_deg'] for r in pass_recs if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        f_release_ori = [r['release_ori_mean_deg'] for r in fail_recs if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        
        if p_release_pos and f_release_pos:
            pos_ratio = np.mean(f_release_pos) / max(np.mean(p_release_pos), 0.01)
        else:
            pos_ratio = 1.0
        if p_release_ori and f_release_ori:
            ori_ratio = np.mean(f_release_ori) / max(np.mean(p_release_ori), 0.01)
        else:
            ori_ratio = 1.0
        
        p(f"  Release TCP pos:  FAIL/PASS ratio = {pos_ratio:.2f}x")
        p(f"  Release TCP ori:  FAIL/PASS ratio = {ori_ratio:.2f}x")
        
        if pos_ratio > ori_ratio * 1.2:
            p(f"  → TCP POSITION is the primary discriminator for this task")
            record_conclusion = "POSITION"
        elif ori_ratio > pos_ratio * 1.2:
            p(f"  → TCP ORIENTATION is the primary discriminator for this task")
            record_conclusion = "ORIENTATION"
        else:
            p(f"  → Both position AND orientation contribute similarly")
            record_conclusion = "BOTH"
        
        # At grasp
        p_grasp_pos = [r['grasp_pos_mean_mm'] for r in pass_recs if not np.isnan(r.get('grasp_pos_mean_mm', np.nan))]
        f_grasp_pos = [r['grasp_pos_mean_mm'] for r in fail_recs if not np.isnan(r.get('grasp_pos_mean_mm', np.nan))]
        
        if p_grasp_pos and f_grasp_pos:
            grasp_ratio = np.mean(f_grasp_pos) / max(np.mean(p_grasp_pos), 0.01)
            p(f"  Grasp TCP pos:   FAIL/PASS ratio = {grasp_ratio:.2f}x")
        
        # Tail
        p_tail = [r['tail_pos_mean_mm'] for r in pass_recs]
        f_tail = [r['tail_pos_mean_mm'] for r in fail_recs]
        if p_tail and f_tail:
            tail_ratio = np.mean(f_tail) / max(np.mean(p_tail), 0.01)
            p(f"  Tail TCP pos:    FAIL/PASS ratio = {tail_ratio:.2f}x")
    else:
        record_conclusion = "N/A"
    
    report = "\n".join(lines)
    if out_file:
        with open(out_file, 'w') as f:
            f.write(report)
    print(report)
    
    return record_conclusion


# ══════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════

def plot_task_analysis(task_name, records, out_dir):
    """Generate per-task analysis plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    os.makedirs(out_dir, exist_ok=True)
    
    pass_recs = [r for r in records if r['hum_success']]
    fail_recs = [r for r in records if not r['hum_success']]
    
    short = task_name.replace("_", " ")[:50]
    
    # ── Plot 1: PASS vs FAIL scatter at release ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Release position error
    ax = axes[0]
    for recs, color, label in [(pass_recs, '#59a14f', 'PASS'), (fail_recs, '#e15759', 'FAIL')]:
        vals = [r['release_pos_mean_mm'] for r in recs if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        if vals:
            ax.hist(vals, bins=20, alpha=0.6, color=color, label=f'{label} (n={len(vals)}, μ={np.mean(vals):.1f})')
    ax.set_xlabel('TCP Position Error at Release (mm)')
    ax.set_ylabel('Count')
    ax.set_title('Release: Position Error')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    
    # Release orientation error
    ax = axes[1]
    for recs, color, label in [(pass_recs, '#59a14f', 'PASS'), (fail_recs, '#e15759', 'FAIL')]:
        vals = [r['release_ori_mean_deg'] for r in recs if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        if vals:
            ax.hist(vals, bins=20, alpha=0.6, color=color, label=f'{label} (n={len(vals)}, μ={np.mean(vals):.1f})')
    ax.set_xlabel('TCP Orientation Error at Release (°)')
    ax.set_ylabel('Count')
    ax.set_title('Release: Orientation Error')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    
    # Grasp position error
    ax = axes[2]
    for recs, color, label in [(pass_recs, '#59a14f', 'PASS'), (fail_recs, '#e15759', 'FAIL')]:
        vals = [r['grasp_pos_mean_mm'] for r in recs if not np.isnan(r.get('grasp_pos_mean_mm', np.nan))]
        if vals:
            ax.hist(vals, bins=20, alpha=0.6, color=color, label=f'{label} (n={len(vals)}, μ={np.mean(vals):.1f})')
    ax.set_xlabel('TCP Position Error at Grasp (mm)')
    ax.set_ylabel('Count')
    ax.set_title('Grasp: Position Error')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    
    fig.suptitle(f'{short}', fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'phase_error_histograms.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # ── Plot 2: Per-joint humanization at release (PASS vs FAIL) ──
    joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(7)
    width = 0.35
    
    p_joints = [r['release_hum_per_joint'] for r in pass_recs 
                if not np.any(np.isnan(r.get('release_hum_per_joint', np.full(7, np.nan))))]
    f_joints = [r['release_hum_per_joint'] for r in fail_recs 
                if not np.any(np.isnan(r.get('release_hum_per_joint', np.full(7, np.nan))))]
    
    if p_joints:
        p_mean = np.mean(p_joints, axis=0)
        p_std = np.std(p_joints, axis=0)
        ax.bar(x - width/2, p_mean, width, yerr=p_std, capsize=3, 
               color='#59a14f', alpha=0.8, label=f'PASS (n={len(p_joints)})')
    if f_joints:
        f_mean = np.mean(f_joints, axis=0)
        f_std = np.std(f_joints, axis=0)
        ax.bar(x + width/2, f_mean, width, yerr=f_std, capsize=3, 
               color='#e15759', alpha=0.8, label=f'FAIL (n={len(f_joints)})')
    
    ax.set_xticks(x)
    ax.set_xticklabels(joint_names)
    ax.set_ylabel('Humanization (°)')
    ax.set_title(f'Per-Joint Humanization at Release — {short}')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'joint_humanization_at_release.png'), dpi=150)
    plt.close(fig)
    
    # ── Plot 3: Per-demo scatter: release pos err vs release ori err ──
    fig, ax = plt.subplots(figsize=(8, 6))
    for recs, color, marker, label in [
        (pass_recs, '#59a14f', 'o', 'PASS'),
        (fail_recs, '#e15759', 'x', 'FAIL'),
    ]:
        pos_vals = [r['release_pos_mean_mm'] for r in recs 
                    if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        ori_vals = [r['release_ori_mean_deg'] for r in recs 
                    if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        if pos_vals and ori_vals:
            n = min(len(pos_vals), len(ori_vals))
            ax.scatter(pos_vals[:n], ori_vals[:n], c=color, marker=marker, 
                      alpha=0.6, s=40, label=f'{label} (n={n})')
    ax.set_xlabel('TCP Position Error at Release (mm)')
    ax.set_ylabel('TCP Orientation Error at Release (°)')
    ax.set_title(f'Release: Position vs Orientation Error — {short}')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'release_pos_vs_ori_scatter.png'), dpi=150)
    plt.close(fig)
    
    # ── Plot 4: XYZ position error at release ──
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ai, (an, ax) in enumerate(zip(['X', 'Y', 'Z'], axes)):
        for recs, color, label in [(pass_recs, '#59a14f', 'PASS'), (fail_recs, '#e15759', 'FAIL')]:
            vals = [r['release_pos_xyz_mm'][ai] for r in recs 
                    if not np.any(np.isnan(r.get('release_pos_xyz_mm', np.full(3, np.nan))))]
            if vals:
                ax.hist(vals, bins=20, alpha=0.6, color=color, 
                       label=f'{label} (μ={np.mean(vals):+.1f})')
        ax.set_xlabel(f'Δ{an} (mm)')
        ax.set_title(f'{an}-axis error at release')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle(f'Release XYZ Components — {short}', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'release_xyz_components.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  [OK] Plots saved to {out_dir}")


# ══════════════════════════════════════════════════════════════
#  Cross-task aggregate
# ══════════════════════════════════════════════════════════════

def cross_task_summary(all_records, task_conclusions, out_dir):
    """Generate cross-task aggregate analysis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    os.makedirs(out_dir, exist_ok=True)
    
    lines = []
    def p(s=""):
        lines.append(s)
    
    p(f"\n{'#'*80}")
    p(f"#  CROSS-TASK FAILURE ANALYSIS SUMMARY")
    p(f"#  Total demos: {len(all_records)}")
    p(f"{'#'*80}")
    
    # Group by task
    tasks = {}
    for r in all_records:
        tasks.setdefault(r['task'], []).append(r)
    
    # ── Success rate table ──
    p(f"\n{'='*90}")
    p(f"  SUCCESS RATES")
    p(f"{'='*90}")
    p(f"  {'Task':<55} {'H_SR':>10} {'D_SR':>10} {'H_Pass':>8} {'D_Pass':>8}")
    p(f"  {'-'*95}")
    
    total_h_pass = 0
    total_d_pass = 0
    total_n = 0
    
    for tn in sorted(tasks.keys()):
        recs = tasks[tn]
        n = len(recs)
        h_pass = sum(1 for r in recs if r['hum_success'])
        d_pass = sum(1 for r in recs if r.get('demo_success', True))
        total_h_pass += h_pass
        total_d_pass += d_pass
        total_n += n
        short = tn[:53]
        p(f"  {short:<55} {h_pass}/{n:>2}={100*h_pass/n:>5.1f}% {d_pass}/{n:>2}={100*d_pass/n:>5.1f}% {h_pass:>6}/{n} {d_pass:>6}/{n}")
    
    p(f"  {'-'*95}")
    p(f"  {'TOTAL':<55} {total_h_pass}/{total_n}={100*total_h_pass/total_n:.1f}% {total_d_pass}/{total_n}={100*total_d_pass/total_n:.1f}%")
    
    # ── Per-task discriminator ──
    p(f"\n{'='*90}")
    p(f"  PRIMARY FAILURE DISCRIMINATOR PER TASK")
    p(f"{'='*90}")
    p(f"  {'Task':<55} {'Discriminator':>15} {'Pos F/P':>10} {'Ori F/P':>10}")
    p(f"  {'-'*95}")
    
    for tn in sorted(tasks.keys()):
        recs = tasks[tn]
        pass_recs = [r for r in recs if r['hum_success']]
        fail_recs = [r for r in recs if not r['hum_success']]
        
        short = tn[:53]
        conclusion = task_conclusions.get(tn, "N/A")
        
        p_pos = [r['release_pos_mean_mm'] for r in pass_recs if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        f_pos = [r['release_pos_mean_mm'] for r in fail_recs if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        p_ori = [r['release_ori_mean_deg'] for r in pass_recs if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        f_ori = [r['release_ori_mean_deg'] for r in fail_recs if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        
        pos_ratio = (np.mean(f_pos) / max(np.mean(p_pos), 0.01)) if (p_pos and f_pos) else 1.0
        ori_ratio = (np.mean(f_ori) / max(np.mean(p_ori), 0.01)) if (p_ori and f_ori) else 1.0
        
        p(f"  {short:<55} {conclusion:>15} {pos_ratio:>9.2f}x {ori_ratio:>9.2f}x")
    
    # ── Cross-task aggregate: PASS vs FAIL ──
    all_pass = [r for r in all_records if r['hum_success']]
    all_fail = [r for r in all_records if not r['hum_success']]
    
    p(f"\n{'='*90}")
    p(f"  AGGREGATE PASS vs FAIL — ALL TASKS COMBINED")
    p(f"  PASS: {len(all_pass)} demos,  FAIL: {len(all_fail)} demos")
    p(f"{'='*90}")
    
    metrics = [
        ("Overall TCP pos mean (mm)", "overall_pos_mean_mm"),
        ("Overall TCP pos max (mm)", "overall_pos_max_mm"),
        ("Overall TCP ori mean (°)", "overall_ori_mean_deg"),
        ("Overall TCP ori max (°)", "overall_ori_max_deg"),
        ("Tail TCP pos mean (mm)", "tail_pos_mean_mm"),
        ("Tail TCP ori mean (°)", "tail_ori_mean_deg"),
        ("Grasp TCP pos (mm)", "grasp_pos_mean_mm"),
        ("Grasp TCP ori (°)", "grasp_ori_mean_deg"),
        ("Release TCP pos (mm)", "release_pos_mean_mm"),
        ("Release TCP ori (°)", "release_ori_mean_deg"),
        ("Release tracking (°)", "release_tracking_mean_deg"),
        ("Release hum max joint (°)", "release_hum_max_joint"),
    ]
    
    p(f"  {'Metric':<35} {'PASS':>12} {'FAIL':>12} {'FAIL/PASS':>12}")
    p(f"  {'-'*75}")
    for label, key in metrics:
        p_vals = [r[key] for r in all_pass if not np.isnan(r.get(key, np.nan))]
        f_vals = [r[key] for r in all_fail if not np.isnan(r.get(key, np.nan))]
        p_mean = np.mean(p_vals) if p_vals else np.nan
        f_mean = np.mean(f_vals) if f_vals else np.nan
        ratio = f_mean / max(p_mean, 0.01) if not np.isnan(p_mean) and not np.isnan(f_mean) else np.nan
        ratio_s = f"{ratio:.2f}x" if not np.isnan(ratio) else "N/A"
        marker = " ◄◄" if not np.isnan(ratio) and ratio > 1.5 else " ◄" if not np.isnan(ratio) and ratio > 1.2 else ""
        p(f"  {label:<35} {p_mean:>12.2f} {f_mean:>12.2f} {ratio_s:>12}{marker}")
    
    # ── Dominant joint analysis (all tasks combined) ──
    p(f"\n{'='*90}")
    p(f"  DOMINANT FAILURE JOINT AT RELEASE (all tasks)")
    p(f"{'='*90}")
    
    joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']
    fail_dom_joints = [r['release_dominant_joint'] for r in all_fail 
                       if r.get('release_dominant_joint', -1) >= 0]
    if fail_dom_joints:
        from collections import Counter
        counts = Counter(fail_dom_joints)
        total = len(fail_dom_joints)
        for ji in range(7):
            cnt = counts.get(ji, 0)
            bar = "█" * int(cnt / total * 40)
            p(f"  {joint_names[ji]}: {cnt:>4}/{total} ({100*cnt/total:>5.1f}%) {bar}")
    
    # Per-joint humanization comparison
    p(f"\n  Per-joint humanization at release (°, all tasks):")
    p(f"  {'Joint':<8} {'PASS':>10} {'FAIL':>10} {'Δ':>10}")
    p(f"  {'-'*42}")
    
    p_joints = [r['release_hum_per_joint'] for r in all_pass 
                if not np.any(np.isnan(r.get('release_hum_per_joint', np.full(7, np.nan))))]
    f_joints = [r['release_hum_per_joint'] for r in all_fail 
                if not np.any(np.isnan(r.get('release_hum_per_joint', np.full(7, np.nan))))]
    
    if p_joints and f_joints:
        p_mean_j = np.mean(p_joints, axis=0)
        f_mean_j = np.mean(f_joints, axis=0)
        for ji, jn in enumerate(joint_names):
            delta = f_mean_j[ji] - p_mean_j[ji]
            marker = " ◄◄" if delta > 2.0 else " ◄" if delta > 1.0 else ""
            p(f"  {jn:<8} {p_mean_j[ji]:>10.2f} {f_mean_j[ji]:>10.2f} {delta:>+10.2f}{marker}")
    
    # ── SOLUTION RECOMMENDATIONS ──
    p(f"\n{'='*90}")
    p(f"  SOLUTION RECOMMENDATIONS")
    p(f"{'='*90}")
    
    # Determine the primary issue
    release_pos_ratio = 1.0
    release_ori_ratio = 1.0
    if all_pass and all_fail:
        p_rp = [r['release_pos_mean_mm'] for r in all_pass if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        f_rp = [r['release_pos_mean_mm'] for r in all_fail if not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        p_ro = [r['release_ori_mean_deg'] for r in all_pass if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        f_ro = [r['release_ori_mean_deg'] for r in all_fail if not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        if p_rp and f_rp:
            release_pos_ratio = np.mean(f_rp) / max(np.mean(p_rp), 0.01)
        if p_ro and f_ro:
            release_ori_ratio = np.mean(f_ro) / max(np.mean(p_ro), 0.01)
    
    p(f"\n  1. PRIMARY ISSUE: {'TCP Position' if release_pos_ratio > release_ori_ratio else 'TCP Orientation'} "
      f"at RELEASE phase (FAIL/PASS = {max(release_pos_ratio, release_ori_ratio):.2f}x)")
    
    if release_pos_ratio > 1.3:
        p(f"\n  2. POSITION FIX: Reduce humanization strength near release events.")
        p(f"     - In preprocessor v3, add 'release_guard_window' (e.g., ±8 steps around gripper open)")
        p(f"     - Within this window, blend humanized joints back toward original: α→0")
        p(f"     - Focus on joints J1, J5, J6 which contribute most to release errors")
    
    if release_ori_ratio > 1.3:
        p(f"\n  3. ORIENTATION FIX: Tighter orientation constraints near release.")
        p(f"     - Increase approach_ori_boost near release events")
        p(f"     - Add specific release_ori_weight parameter")
    
    # Per-task specific recommendations
    p(f"\n  4. PER-TASK SPECIFIC FIXES:")
    for tn in sorted(tasks.keys()):
        recs = tasks[tn]
        fail_recs_t = [r for r in recs if not r['hum_success']]
        pass_recs_t = [r for r in recs if r['hum_success']]
        
        if not fail_recs_t:
            continue
        
        short = tn[:55]
        h_sr = sum(1 for r in recs if r['hum_success']) / len(recs) * 100
        conclusion = task_conclusions.get(tn, "N/A")
        
        # Mean position/ori error for FAIL
        f_pos = np.mean([r['release_pos_mean_mm'] for r in fail_recs_t 
                         if not np.isnan(r.get('release_pos_mean_mm', np.nan))] or [0])
        f_ori = np.mean([r['release_ori_mean_deg'] for r in fail_recs_t 
                         if not np.isnan(r.get('release_ori_mean_deg', np.nan))] or [0])
        # Dominant Z shift
        f_z = np.mean([r['release_pos_xyz_mm'][2] for r in fail_recs_t 
                       if not np.any(np.isnan(r.get('release_pos_xyz_mm', np.full(3, np.nan))))] or [0])
        
        p(f"\n     {short} (H_SR={h_sr:.0f}%, discriminator={conclusion})")
        p(f"       FAIL release: pos={f_pos:.1f}mm, ori={f_ori:.1f}°, ΔZ={f_z:+.1f}mm")
        
        if abs(f_z) > 5:
            p(f"       → Significant Z-axis shift at release ({f_z:+.1f}mm)")
            p(f"         Fix: Constrain Z-axis deviation to <5mm near release")
        if f_pos > 15:
            p(f"       → Large position error ({f_pos:.1f}mm)")
            p(f"         Fix: Reduce humanization blend to <0.3 near release events")
    
    report = "\n".join(lines)
    report_path = os.path.join(out_dir, "cross_task_analysis.txt")
    with open(report_path, 'w') as f:
        f.write(report)
    print(report)
    print(f"\n[OK] Report saved to {report_path}")
    
    # ── Cross-task bar chart ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    task_short_names = []
    task_h_srs = []
    task_d_srs = []
    task_release_pos = []
    task_release_ori = []
    
    for tn in sorted(tasks.keys()):
        recs = tasks[tn]
        short = tn.split("_")[0] + "_" + tn.split("_")[1]
        task_short_names.append(short)
        task_h_srs.append(100 * sum(1 for r in recs if r['hum_success']) / len(recs))
        task_d_srs.append(100 * sum(1 for r in recs if r.get('demo_success', True)) / len(recs))
        
        pass_r = [r['release_pos_mean_mm'] for r in recs if r['hum_success'] and not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        fail_r = [r['release_pos_mean_mm'] for r in recs if not r['hum_success'] and not np.isnan(r.get('release_pos_mean_mm', np.nan))]
        task_release_pos.append((np.mean(pass_r) if pass_r else 0, np.mean(fail_r) if fail_r else 0))
        
        pass_o = [r['release_ori_mean_deg'] for r in recs if r['hum_success'] and not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        fail_o = [r['release_ori_mean_deg'] for r in recs if not r['hum_success'] and not np.isnan(r.get('release_ori_mean_deg', np.nan))]
        task_release_ori.append((np.mean(pass_o) if pass_o else 0, np.mean(fail_o) if fail_o else 0))
    
    x = np.arange(len(task_short_names))
    width = 0.35
    
    # Success rates
    ax = axes[0, 0]
    ax.bar(x - width/2, task_d_srs, width, color='#aec7e8', label='Demo Replay')
    ax.bar(x + width/2, task_h_srs, width, color='#4e79a7', label='Humanized')
    ax.set_xticks(x)
    ax.set_xticklabels(task_short_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Success Rate (%)')
    ax.set_title('Success Rates')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 110)
    
    # Release position error
    ax = axes[0, 1]
    pass_pos = [p[0] for p in task_release_pos]
    fail_pos = [p[1] for p in task_release_pos]
    ax.bar(x - width/2, pass_pos, width, color='#59a14f', label='PASS')
    ax.bar(x + width/2, fail_pos, width, color='#e15759', label='FAIL')
    ax.set_xticks(x)
    ax.set_xticklabels(task_short_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('TCP Position Error (mm)')
    ax.set_title('Release: Position Error (PASS vs FAIL)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Release orientation error
    ax = axes[1, 0]
    pass_ori = [p[0] for p in task_release_ori]
    fail_ori = [p[1] for p in task_release_ori]
    ax.bar(x - width/2, pass_ori, width, color='#59a14f', label='PASS')
    ax.bar(x + width/2, fail_ori, width, color='#e15759', label='FAIL')
    ax.set_xticks(x)
    ax.set_xticklabels(task_short_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('TCP Orientation Error (°)')
    ax.set_title('Release: Orientation Error (PASS vs FAIL)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Overall pos error vs success rate scatter
    ax = axes[1, 1]
    ax.scatter(task_h_srs, [np.mean([r['overall_pos_mean_mm'] for r in tasks[tn]]) 
                            for tn in sorted(tasks.keys())],
               s=80, c='#4e79a7', edgecolors='black', linewidths=0.5)
    for i, tn in enumerate(sorted(tasks.keys())):
        short = tn.split("_")[0] + "_" + tn.split("_")[1]
        ax.annotate(short, (task_h_srs[i], np.mean([r['overall_pos_mean_mm'] for r in tasks[tn]])),
                   fontsize=6, ha='center', va='bottom')
    ax.set_xlabel('Humanized Success Rate (%)')
    ax.set_ylabel('Mean Overall TCP Pos Error (mm)')
    ax.set_title('Success Rate vs Overall Position Error')
    ax.grid(alpha=0.3)
    
    fig.suptitle('Cross-Task Failure Analysis', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'cross_task_summary.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] cross_task_summary.png")
    
    # ── CSV export ──
    csv_path = os.path.join(out_dir, "all_demo_phase_errors.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'task', 'demo_idx', 'hum_success', 'demo_success', 'status',
            'overall_pos_mean_mm', 'overall_ori_mean_deg',
            'grasp_pos_mm', 'grasp_ori_deg',
            'release_pos_mm', 'release_ori_deg',
            'release_dx_mm', 'release_dy_mm', 'release_dz_mm',
            'tail_pos_mm', 'tail_ori_deg',
            'release_tracking_deg', 'release_hum_max_joint_deg',
            'release_dominant_joint',
        ])
        joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']
        for r in all_records:
            xyz = r.get('release_pos_xyz_mm', np.full(3, np.nan))
            dom_j = r.get('release_dominant_joint', -1)
            writer.writerow([
                r['task'], r['demo_idx'], r['hum_success'], r.get('demo_success', ''),
                r['status'],
                f"{r['overall_pos_mean_mm']:.2f}", f"{r['overall_ori_mean_deg']:.2f}",
                f"{r.get('grasp_pos_mean_mm', np.nan):.2f}", f"{r.get('grasp_ori_mean_deg', np.nan):.2f}",
                f"{r.get('release_pos_mean_mm', np.nan):.2f}", f"{r.get('release_ori_mean_deg', np.nan):.2f}",
                f"{xyz[0]:.2f}" if not np.isnan(xyz[0]) else "",
                f"{xyz[1]:.2f}" if not np.isnan(xyz[1]) else "",
                f"{xyz[2]:.2f}" if not np.isnan(xyz[2]) else "",
                f"{r['tail_pos_mean_mm']:.2f}", f"{r['tail_ori_mean_deg']:.2f}",
                f"{r.get('release_tracking_mean_deg', np.nan):.2f}",
                f"{r.get('release_hum_max_joint', np.nan):.2f}",
                joint_names[dom_j] if dom_j >= 0 else "",
            ])
    print(f"[OK] {csv_path}")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Cross-task failure analysis for libero_10 humanized demos")
    ap.add_argument("--suite_root", type=str, 
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_10_humanized"),
                    help="Suite root directory")
    ap.add_argument("--datasets_dir", type=str, 
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero", "datasets", "libero_10"),
                    help="LIBERO datasets directory")
    ap.add_argument("--num_demos", type=int, default=50)
    ap.add_argument("--min_completed", type=int, default=45,
                    help="Only analyze tasks with at least this many completed demos")
    args = ap.parse_args()
    
    # Discover completed tasks
    task_dirs = sorted(glob.glob(os.path.join(args.suite_root, "*_demo")))
    
    tasks_to_analyze = []
    for td in task_dirs:
        task_folder = os.path.basename(td)
        task_name = task_folder  # e.g. KITCHEN_SCENE3_..._demo
        
        # Count completed demos
        n_completed = 0
        for di in range(args.num_demos):
            sf = os.path.join(td, "humanized_demo", f"demo_{di:02d}", f"success_demo_{di}.txt")
            if os.path.exists(sf):
                n_completed += 1
        
        # Find corresponding HDF5
        # task_folder is like "KITCHEN_SCENE3_..._demo"
        hdf5_name = task_folder + ".hdf5"
        hdf5_path = os.path.join(args.datasets_dir, hdf5_name)
        
        if n_completed >= args.min_completed and os.path.exists(hdf5_path):
            tasks_to_analyze.append((task_name, td, hdf5_path, n_completed))
            print(f"[OK] {task_name}: {n_completed} demos")
        else:
            if n_completed < args.min_completed:
                print(f"[SKIP] {task_name}: only {n_completed}/{args.min_completed} completed")
            elif not os.path.exists(hdf5_path):
                print(f"[SKIP] {task_name}: HDF5 not found at {hdf5_path}")
    
    if not tasks_to_analyze:
        print("[ERROR] No tasks with enough completed demos found.")
        sys.exit(1)
    
    print(f"\nAnalyzing {len(tasks_to_analyze)} tasks...")
    
    # Analyze each task
    all_records = []
    task_conclusions = {}
    
    for task_name, task_dir, hdf5_path, n_completed in tasks_to_analyze:
        print(f"\n{'═'*60}")
        print(f"  Analyzing: {task_name}")
        print(f"{'═'*60}")
        
        records = analyze_task(task_name, task_dir, hdf5_path, args.num_demos)
        
        if not records:
            print(f"  [WARN] No valid records for {task_name}")
            continue
        
        # Per-task report
        report_dir = os.path.join(args.suite_root, "failure_analysis", task_name)
        os.makedirs(report_dir, exist_ok=True)
        conclusion = print_task_report(task_name, records, 
                                        os.path.join(report_dir, "analysis_report.txt"))
        task_conclusions[task_name] = conclusion
        
        # Per-task plots
        plot_task_analysis(task_name, records, report_dir)
        
        all_records.extend(records)
    
    # Cross-task summary
    if all_records:
        agg_dir = os.path.join(args.suite_root, "failure_analysis", "cross_task")
        cross_task_summary(all_records, task_conclusions, agg_dir)
    
    print(f"\n{'═'*60}")
    print(f"  ANALYSIS COMPLETE")
    print(f"  Results: {args.suite_root}/failure_analysis/")
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()
