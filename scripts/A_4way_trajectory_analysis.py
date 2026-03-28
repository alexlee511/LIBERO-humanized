#!/usr/bin/env python3
"""
4-Way Trajectory Analysis for LIBERO Humanization Failure Diagnosis
====================================================================

Compares 4 trajectory sources per demo:
  1. Original Demo    (HDF5 obs)
  2. Original Replay  (replay original joints through controller)
  3. Humanized Desired (preprocessor output: humanized.npz)
  4. Humanized Replay  (replay humanized joints through controller)

Produces per-timestep plots & summary for:
  - TCP position (x, y, z) and position error (Euclidean)
  - TCP orientation (quaternion / axis-angle) and orientation error
  - Joint angles (7 joints) and joint error
  - Gripper state
  - Critical phase annotations (pick, place, contact from gripper transitions)

Usage:
  python A_4way_trajectory_analysis.py \
    --hdf5 <path_to_task.hdf5> \
    --demo_idx 6 \
    --humanized_npz <path_to_humanized.npz> \
    --humanized_sim_npz <path_to_humanized_sim.npz> \
    --orig_replay_npz <path_to_original_replay_sim.npz> \
    --out_dir <output_directory>
"""

import argparse
import os
import sys
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

# ─── FK approximation via robosuite ────────────────────────────
def quat_to_axisangle(q):
    """Convert quaternion [w, x, y, z] or [x, y, z, w] to axis-angle."""
    # robosuite uses [x, y, z, w]
    if len(q.shape) == 1:
        q = q[np.newaxis]
    batch = True if q.shape[0] > 1 else False
    
    results = []
    for qi in q:
        # Assume [x, y, z, w] format
        x, y, z, w = qi
        angle = 2.0 * np.arccos(np.clip(w, -1, 1))
        s = np.sqrt(max(1 - w*w, 0))
        if s < 1e-8:
            axis = np.array([0, 0, 1])
        else:
            axis = np.array([x, y, z]) / s
        results.append(axis * angle)
    
    results = np.array(results)
    if not batch:
        return results[0]
    return results


def quat_multiply(q1, q2):
    """Multiply two quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


def quat_conjugate(q):
    """Conjugate of quaternion [x, y, z, w]."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_angle(q1, q2):
    """Compute angle between two quaternions [x, y, z, w] in radians."""
    q_diff = quat_multiply(quat_conjugate(q1), q2)
    # angle = 2 * arccos(|w|)
    return 2.0 * np.arccos(np.clip(abs(q_diff[3]), 0, 1))


def axisangle_to_quat(aa):
    """Convert axis-angle to quaternion [x, y, z, w]."""
    angle = np.linalg.norm(aa)
    if angle < 1e-8:
        return np.array([0, 0, 0, 1.0])
    axis = aa / angle
    half = angle / 2
    return np.array([
        axis[0] * np.sin(half),
        axis[1] * np.sin(half),
        axis[2] * np.sin(half),
        np.cos(half),
    ])


def identify_phases(gripper_cmds, approach_blend=None):
    """Identify manipulation phases from gripper commands.
    
    Returns list of dicts: {name, start, end, color}
    Phases:
      - 'approach': gripper open, moving toward object
      - 'grasp':    gripper closing transition
      - 'transport': gripper closed, moving
      - 'release':  gripper opening transition
      - 'retreat':  gripper open after release
    """
    phases = []
    T = len(gripper_cmds)
    
    # Detect gripper transitions
    # gripper_cmd: -1 = open, +1 = close (or 0/1 depending on convention)
    # Find median to determine threshold
    med = np.median(gripper_cmds)
    threshold = med
    
    is_closed = gripper_cmds > threshold
    
    # Find transitions
    transitions = []
    for t in range(1, T):
        if not is_closed[t-1] and is_closed[t]:
            transitions.append(('close', t))
        elif is_closed[t-1] and not is_closed[t]:
            transitions.append(('open', t))
    
    if len(transitions) == 0:
        phases.append({'name': 'full_traj', 'start': 0, 'end': T-1, 'color': 'lightgray'})
        return phases
    
    # Build phases
    prev_end = 0
    for i, (typ, t) in enumerate(transitions):
        if typ == 'close':
            # Approach phase before grasp
            if t > prev_end:
                phases.append({'name': f'approach_{i}', 'start': prev_end, 'end': t-1, 'color': '#cce5ff'})
            # Grasp phase
            grasp_end = min(t + 10, T-1)  # ~10 steps for grasp
            phases.append({'name': f'grasp_{i}', 'start': max(t-5, 0), 'end': grasp_end, 'color': '#ffcccc'})
            prev_end = grasp_end + 1
        elif typ == 'open':
            # Transport phase
            if t > prev_end:
                phases.append({'name': f'transport_{i}', 'start': prev_end, 'end': t-1, 'color': '#ffffcc'})
            # Release phase
            release_end = min(t + 10, T-1)
            phases.append({'name': f'release_{i}', 'start': max(t-5, 0), 'end': release_end, 'color': '#ccffcc'})
            prev_end = release_end + 1
    
    # Tail phase
    if prev_end < T:
        phases.append({'name': 'tail', 'start': prev_end, 'end': T-1, 'color': '#e0e0e0'})
    
    return phases


def load_all_sources(hdf5_path, demo_idx, humanized_npz_path, humanized_sim_npz_path, 
                     orig_replay_npz_path):
    """Load all 4 trajectory sources."""
    data = {}
    
    # Source 1: Original Demo from HDF5
    f = h5py.File(hdf5_path, 'r')
    d = f[f'data/demo_{demo_idx}']
    data['orig_demo'] = {
        'joint_states': d['obs/joint_states'][:],
        'ee_pos': d['obs/ee_pos'][:],
        'ee_ori': d['obs/ee_ori'][:],  # axis-angle (3,)
        'ee_states': d['obs/ee_states'][:],
        'gripper_states': d['obs/gripper_states'][:],
    }
    # Convert axis-angle to quaternion for consistent comparison
    T1 = len(data['orig_demo']['ee_ori'])
    data['orig_demo']['ee_quat'] = np.array([
        axisangle_to_quat(data['orig_demo']['ee_ori'][t]) for t in range(T1)
    ])
    f.close()
    
    # Source 2: Original Replay
    if orig_replay_npz_path and os.path.exists(orig_replay_npz_path):
        npz = np.load(orig_replay_npz_path, allow_pickle=True)
        data['orig_replay'] = {
            'joint_states': npz['joint_states_sim'],
            'ee_pos': npz['ee_pos'],
            'ee_quat': npz['ee_quat'],
            'ee_states': npz['ee_states'],
            'task_success': bool(npz['task_success']),
        }
        if 'gripper_commands' in npz:
            data['orig_replay']['gripper_cmds'] = npz['gripper_commands']
    else:
        data['orig_replay'] = None
    
    # Source 3: Humanized Desired
    npz = np.load(humanized_npz_path, allow_pickle=True)
    data['hum_desired'] = {
        'joint_states': npz['joint_states_human'],
        'joint_states_demo': npz['joint_states_demo'],
        'gripper_cmds': npz['gripper_commands_human'],
    }
    if 'approach_blend' in npz:
        data['hum_desired']['approach_blend'] = npz['approach_blend']
    if 'tcp_speed' in npz:
        data['hum_desired']['tcp_speed'] = npz['tcp_speed']
    if 'transition_weight' in npz:
        data['hum_desired']['transition_weight'] = npz['transition_weight']
    
    # Source 4: Humanized Replay
    npz = np.load(humanized_sim_npz_path, allow_pickle=True)
    data['hum_replay'] = {
        'joint_states': npz['joint_states_sim'],
        'ee_pos': npz['ee_pos'],
        'ee_quat': npz['ee_quat'],
        'ee_states': npz['ee_states'],
        'task_success': bool(npz['task_success']),
        'joint_states_human': npz['joint_states_human'],
    }
    if 'gripper_commands' in npz:
        data['hum_replay']['gripper_cmds'] = npz['gripper_commands']
    if 'task_success_step' in npz:
        data['hum_replay']['task_success_step'] = int(npz['task_success_step'])
    
    return data


def compute_errors(data):
    """Compute per-timestep errors between all source pairs."""
    T = len(data['orig_demo']['joint_states'])
    errors = {}
    
    sources_with_ee = []
    for name in ['orig_demo', 'orig_replay', 'hum_replay']:
        if data[name] is not None and 'ee_pos' in data[name]:
            sources_with_ee.append(name)
    
    sources_with_joints = []
    for name in ['orig_demo', 'orig_replay', 'hum_desired', 'hum_replay']:
        if data[name] is not None and 'joint_states' in data[name]:
            sources_with_joints.append(name)
    
    # TCP Position errors (Euclidean distance)
    for i, s1 in enumerate(sources_with_ee):
        for s2 in sources_with_ee[i+1:]:
            key = f'tcp_pos_{s1}_vs_{s2}'
            p1 = data[s1]['ee_pos'][:T]
            p2 = data[s2]['ee_pos'][:T]
            minT = min(len(p1), len(p2))
            errors[key] = np.linalg.norm(p1[:minT] - p2[:minT], axis=1)
    
    # TCP Orientation errors (angle between quaternions)
    for i, s1 in enumerate(sources_with_ee):
        for s2 in sources_with_ee[i+1:]:
            key = f'tcp_ori_{s1}_vs_{s2}'
            q1 = data[s1]['ee_quat'][:T]
            q2 = data[s2]['ee_quat'][:T]
            minT = min(len(q1), len(q2))
            errors[key] = np.array([quat_angle(q1[t], q2[t]) for t in range(minT)])
    
    # Joint angle errors (per joint and total)
    for i, s1 in enumerate(sources_with_joints):
        for s2 in sources_with_joints[i+1:]:
            key = f'joint_{s1}_vs_{s2}'
            j1 = data[s1]['joint_states'][:T]
            j2 = data[s2]['joint_states'][:T]
            minT = min(len(j1), len(j2))
            errors[key] = np.abs(j1[:minT] - j2[:minT])  # (T, 7)
            errors[f'{key}_rms'] = np.sqrt(np.mean((j1[:minT] - j2[:minT])**2, axis=1))  # (T,)
    
    return errors


def plot_tcp_comparison(data, errors, phases, out_dir, demo_label):
    """Plot TCP position and orientation across all sources."""
    fig, axes = plt.subplots(5, 1, figsize=(18, 20), sharex=True)
    fig.suptitle(f"TCP Position & Orientation – {demo_label}", fontsize=14, fontweight='bold')
    
    colors = {
        'orig_demo': '#1f77b4',      # blue
        'orig_replay': '#ff7f0e',    # orange
        'hum_desired': '#2ca02c',    # green (N/A for TCP)
        'hum_replay': '#d62728',     # red
    }
    labels = {
        'orig_demo': 'Original Demo',
        'orig_replay': 'Original Replay',
        'hum_desired': 'Humanized Desired',
        'hum_replay': 'Humanized Replay',
    }
    
    T = len(data['orig_demo']['ee_pos'])
    t_axis = np.arange(T)
    
    # Add phase shading to all axes
    for ax in axes:
        for ph in phases:
            ax.axvspan(ph['start'], ph['end'], alpha=0.2, color=ph['color'], zorder=0)
    
    # Plot X, Y, Z positions
    for dim, dim_label in enumerate(['X', 'Y', 'Z']):
        ax = axes[dim]
        for src in ['orig_demo', 'orig_replay', 'hum_replay']:
            if data[src] is not None and 'ee_pos' in data[src]:
                pos = data[src]['ee_pos']
                ax.plot(np.arange(len(pos)), pos[:, dim], 
                        color=colors[src], label=labels[src], alpha=0.8, linewidth=1.5)
        ax.set_ylabel(f'TCP {dim_label} (m)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # TCP position error
    ax = axes[3]
    for key, errs in errors.items():
        if key.startswith('tcp_pos_'):
            pair = key.replace('tcp_pos_', '')
            ax.plot(np.arange(len(errs)), errs * 1000, label=pair, alpha=0.8, linewidth=1.5)
    ax.set_ylabel('TCP Pos Error (mm)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # TCP orientation error
    ax = axes[4]
    for key, errs in errors.items():
        if key.startswith('tcp_ori_'):
            pair = key.replace('tcp_ori_', '')
            ax.plot(np.arange(len(errs)), np.degrees(errs), label=pair, alpha=0.8, linewidth=1.5)
    ax.set_ylabel('TCP Ori Error (deg)')
    ax.set_xlabel('Timestep')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"tcp_comparison_{demo_label}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved tcp_comparison_{demo_label}.png")


def plot_joint_comparison(data, errors, phases, out_dir, demo_label):
    """Plot joint angles across all 4 sources for each of 7 joints."""
    fig, axes = plt.subplots(8, 1, figsize=(18, 28), sharex=True)
    fig.suptitle(f"Joint Angles – {demo_label}", fontsize=14, fontweight='bold')
    
    colors = {
        'orig_demo': '#1f77b4',
        'orig_replay': '#ff7f0e',
        'hum_desired': '#2ca02c',
        'hum_replay': '#d62728',
    }
    labels = {
        'orig_demo': 'Original Demo',
        'orig_replay': 'Original Replay',
        'hum_desired': 'Humanized Desired',
        'hum_replay': 'Humanized Replay',
    }
    
    T = len(data['orig_demo']['joint_states'])
    
    # Add phase shading
    for ax in axes:
        for ph in phases:
            ax.axvspan(ph['start'], ph['end'], alpha=0.15, color=ph['color'], zorder=0)
    
    # Plot 7 joints
    for j in range(7):
        ax = axes[j]
        for src in ['orig_demo', 'orig_replay', 'hum_desired', 'hum_replay']:
            if data[src] is not None and 'joint_states' in data[src]:
                js = data[src]['joint_states']
                ax.plot(np.arange(len(js)), np.degrees(js[:, j]),
                        color=colors[src], label=labels[src] if j == 0 else None,
                        alpha=0.8, linewidth=1.2)
        ax.set_ylabel(f'J{j+1} (deg)')
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc='upper right', fontsize=8)
    
    # Joint RMS error
    ax = axes[7]
    key_pairs = [
        ('joint_orig_demo_vs_hum_desired_rms', 'Demo→HumDesired'),
        ('joint_orig_demo_vs_hum_replay_rms', 'Demo→HumReplay'),
        ('joint_hum_desired_vs_hum_replay_rms', 'HumDesired→HumReplay'),
    ]
    if data['orig_replay'] is not None:
        key_pairs.insert(1, ('joint_orig_demo_vs_orig_replay_rms', 'Demo→OrigReplay'))
        key_pairs.append(('joint_orig_replay_vs_hum_replay_rms', 'OrigReplay→HumReplay'))
    
    for key, label in key_pairs:
        if key in errors:
            ax.plot(np.arange(len(errors[key])), np.degrees(errors[key]),
                    label=label, alpha=0.8, linewidth=1.2)
    ax.set_ylabel('Joint RMS Error (deg)')
    ax.set_xlabel('Timestep')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"joint_comparison_{demo_label}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved joint_comparison_{demo_label}.png")


def plot_gripper_and_phases(data, phases, out_dir, demo_label):
    """Plot gripper commands and phase annotations."""
    fig, axes = plt.subplots(4, 1, figsize=(18, 12), sharex=True)
    fig.suptitle(f"Gripper & Phase Info – {demo_label}", fontsize=14, fontweight='bold')
    
    T = len(data['orig_demo']['joint_states'])
    
    # Gripper states
    ax = axes[0]
    if data['orig_demo'] is not None and 'gripper_states' in data['orig_demo']:
        gs = data['orig_demo']['gripper_states']
        ax.plot(np.arange(len(gs)), gs[:, 0], label='Orig Demo grip[0]', color='#1f77b4')
    if data['hum_desired'] is not None and 'gripper_cmds' in data['hum_desired']:
        gc = data['hum_desired']['gripper_cmds']
        ax.plot(np.arange(len(gc)), gc, label='Hum Desired grip cmd', color='#2ca02c', linestyle='--')
    if data['hum_replay'] is not None and 'gripper_cmds' in data['hum_replay']:
        gc = data['hum_replay']['gripper_cmds']
        ax.plot(np.arange(len(gc)), gc, label='Hum Replay grip cmd', color='#d62728', alpha=0.7)
    ax.set_ylabel('Gripper')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    for ph in phases:
        ax.axvspan(ph['start'], ph['end'], alpha=0.15, color=ph['color'], zorder=0)
    
    # Approach blend
    ax = axes[1]
    if data['hum_desired'] is not None and 'approach_blend' in data['hum_desired']:
        ab = data['hum_desired']['approach_blend']
        ax.plot(np.arange(len(ab)), ab, color='purple', label='approach_blend')
        ax.set_ylabel('Approach Blend')
        ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    for ph in phases:
        ax.axvspan(ph['start'], ph['end'], alpha=0.15, color=ph['color'], zorder=0)
    
    # TCP speed
    ax = axes[2]
    if data['hum_desired'] is not None and 'tcp_speed' in data['hum_desired']:
        spd = data['hum_desired']['tcp_speed']
        ax.plot(np.arange(len(spd)), spd, color='teal', label='tcp_speed')
        ax.set_ylabel('TCP Speed')
        ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    for ph in phases:
        ax.axvspan(ph['start'], ph['end'], alpha=0.15, color=ph['color'], zorder=0)
    
    # Transition weight
    ax = axes[3]
    if data['hum_desired'] is not None and 'transition_weight' in data['hum_desired']:
        tw = data['hum_desired']['transition_weight']
        ax.plot(np.arange(len(tw)), tw, color='brown', label='transition_weight')
        ax.set_ylabel('Transition Weight')
        ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('Timestep')
    ax.grid(True, alpha=0.3)
    for ph in phases:
        ax.axvspan(ph['start'], ph['end'], alpha=0.15, color=ph['color'], zorder=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"gripper_phases_{demo_label}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved gripper_phases_{demo_label}.png")


def plot_error_heatmap(data, errors, phases, out_dir, demo_label):
    """Create a heatmap showing per-joint errors at each timestep."""
    fig, axes = plt.subplots(3, 1, figsize=(18, 14), sharex=True)
    fig.suptitle(f"Joint Error Heatmap – {demo_label}", fontsize=14, fontweight='bold')
    
    joint_labels = [f'J{i+1}' for i in range(7)]
    
    pairs = [
        ('joint_orig_demo_vs_hum_desired', 'Demo → Hum Desired'),
        ('joint_hum_desired_vs_hum_replay', 'Hum Desired → Hum Replay (controller error)'),
        ('joint_orig_demo_vs_hum_replay', 'Demo → Hum Replay (total error)'),
    ]
    
    for idx, (key, title) in enumerate(pairs):
        ax = axes[idx]
        if key in errors:
            err = np.degrees(errors[key]).T  # (7, T)
            im = ax.imshow(err, aspect='auto', cmap='hot', interpolation='nearest',
                          origin='lower', vmin=0, vmax=np.percentile(err, 99))
            ax.set_ylabel('Joint')
            ax.set_yticks(range(7))
            ax.set_yticklabels(joint_labels)
            ax.set_title(title)
            plt.colorbar(im, ax=ax, label='Error (deg)')
            
            # Phase markers on top
            for ph in phases:
                ax.axvline(ph['start'], color='cyan', alpha=0.5, linewidth=0.5)
    
    axes[-1].set_xlabel('Timestep')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"error_heatmap_{demo_label}.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved error_heatmap_{demo_label}.png")


def print_phase_summary(data, errors, phases, demo_label):
    """Print per-phase error summary."""
    print(f"\n{'='*80}")
    print(f"  Phase-by-Phase Error Summary: {demo_label}")
    print(f"{'='*80}")
    
    hum_success = data['hum_replay']['task_success'] if data['hum_replay'] else None
    orig_success = data['orig_replay']['task_success'] if data['orig_replay'] else None
    print(f"  Humanized replay success: {hum_success}")
    print(f"  Original replay success:  {orig_success}")
    if data['hum_replay'] and 'task_success_step' in data['hum_replay']:
        print(f"  Hum success step:         {data['hum_replay']['task_success_step']}")
    
    T = len(data['orig_demo']['joint_states'])
    
    # Key error pairs
    error_keys = {
        'TCP Pos (mm) Demo→HumReplay': ('tcp_pos_orig_demo_vs_hum_replay', 1000),
        'TCP Ori (deg) Demo→HumReplay': ('tcp_ori_orig_demo_vs_hum_replay', np.degrees(1)),
        'Joint RMS (deg) Demo→HumDesired': ('joint_orig_demo_vs_hum_desired_rms', np.degrees(1)),
        'Joint RMS (deg) HumDesired→HumReplay': ('joint_hum_desired_vs_hum_replay_rms', np.degrees(1)),
        'Joint RMS (deg) Demo→HumReplay': ('joint_orig_demo_vs_hum_replay_rms', np.degrees(1)),
    }
    if data['orig_replay'] is not None:
        error_keys['TCP Pos (mm) Demo→OrigReplay'] = ('tcp_pos_orig_demo_vs_orig_replay', 1000)
        error_keys['TCP Ori (deg) Demo→OrigReplay'] = ('tcp_ori_orig_demo_vs_orig_replay', np.degrees(1))
        error_keys['Joint RMS (deg) Demo→OrigReplay'] = ('joint_orig_demo_vs_orig_replay_rms', np.degrees(1))
    
    # Phase summary
    header = f"{'Phase':<20} {'Start':>5} {'End':>5}"
    for label in error_keys:
        header += f"  {label[:35]:>35}"
    print(f"\n{header}")
    print("-" * len(header))
    
    for ph in phases:
        s, e = ph['start'], min(ph['end'], T-1)
        row = f"{ph['name']:<20} {s:>5} {e:>5}"
        for label, (key, scale) in error_keys.items():
            if key in errors:
                err = errors[key][s:e+1]
                mean_err = np.mean(err) * scale
                max_err = np.max(err) * scale
                row += f"  {mean_err:>12.2f} (max:{max_err:>7.2f})"
            else:
                row += f"  {'N/A':>35}"
        print(row)
    
    # Overall
    row = f"{'OVERALL':<20} {'0':>5} {T-1:>5}"
    for label, (key, scale) in error_keys.items():
        if key in errors:
            err = errors[key]
            mean_err = np.mean(err) * scale
            max_err = np.max(err) * scale
            row += f"  {mean_err:>12.2f} (max:{max_err:>7.2f})"
        else:
            row += f"  {'N/A':>35}"
    print(row)
    
    # Last 30 steps (critical tail)
    tail_start = max(0, T-30)
    row = f"{'TAIL (last 30)':<20} {tail_start:>5} {T-1:>5}"
    for label, (key, scale) in error_keys.items():
        if key in errors:
            err = errors[key][tail_start:]
            mean_err = np.mean(err) * scale
            max_err = np.max(err) * scale
            row += f"  {mean_err:>12.2f} (max:{max_err:>7.2f})"
        else:
            row += f"  {'N/A':>35}"
    print(row)
    print()


def analyze_demo(hdf5_path, demo_idx, humanized_npz_path, humanized_sim_npz_path,
                 orig_replay_npz_path, out_dir, demo_label=None):
    """Full 4-way analysis for a single demo."""
    if demo_label is None:
        demo_label = f"demo_{demo_idx:02d}"
    
    print(f"\n{'#'*80}")
    print(f"  Analyzing: {demo_label}")
    print(f"{'#'*80}")
    
    # Load data
    data = load_all_sources(hdf5_path, demo_idx, humanized_npz_path,
                           humanized_sim_npz_path, orig_replay_npz_path)
    
    T = len(data['orig_demo']['joint_states'])
    print(f"  Trajectory length: {T} steps")
    for src, info in data.items():
        if info is not None:
            if isinstance(info, dict) and 'joint_states' in info:
                print(f"  {src}: joints={info['joint_states'].shape}", end="")
                if 'ee_pos' in info:
                    print(f", ee_pos={info['ee_pos'].shape}", end="")
                if 'task_success' in info:
                    print(f", success={info['task_success']}", end="")
                print()
    
    # Identify phases from original demo gripper
    gripper_cmds = data['orig_demo']['gripper_states'][:, 0]  # use first gripper finger pos
    approach_blend = data['hum_desired'].get('approach_blend', None) if data['hum_desired'] else None
    phases = identify_phases(gripper_cmds, approach_blend)
    print(f"  Identified {len(phases)} phases:")
    for ph in phases:
        print(f"    {ph['name']}: steps {ph['start']}-{ph['end']}")
    
    # Compute errors
    errors = compute_errors(data)
    
    # Print summary
    print_phase_summary(data, errors, phases, demo_label)
    
    # Generate plots
    os.makedirs(out_dir, exist_ok=True)
    plot_tcp_comparison(data, errors, phases, out_dir, demo_label)
    plot_joint_comparison(data, errors, phases, out_dir, demo_label)
    plot_gripper_and_phases(data, phases, out_dir, demo_label)
    plot_error_heatmap(data, errors, phases, out_dir, demo_label)
    
    return data, errors, phases


def main():
    parser = argparse.ArgumentParser(description="4-Way Trajectory Analysis")
    parser.add_argument("--hdf5", required=True)
    parser.add_argument("--demo_idx", type=int, required=True)
    parser.add_argument("--humanized_npz", required=True)
    parser.add_argument("--humanized_sim_npz", required=True)
    parser.add_argument("--orig_replay_npz", default=None)
    parser.add_argument("--out_dir", default="4way_analysis")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    
    analyze_demo(args.hdf5, args.demo_idx, args.humanized_npz, args.humanized_sim_npz,
                 args.orig_replay_npz, args.out_dir, args.label)


if __name__ == "__main__":
    main()
