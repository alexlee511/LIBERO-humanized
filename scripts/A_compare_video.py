#!/usr/bin/env python3
"""
A_compare_video.py
==================
Side-by-side comparison video: Original demo + one or more humanized demos.

Features:
  - Frame outline highlights at gripper state changes (magenta border)
  - Blend phase overlay (color-coded: RED=crit, ORANGE=part, GREEN=free)
  - TCP position/orientation error display
  - Object state tracking from sim_states
  - Mini graphs: TCP diff, blend timeline, orientation diff
  - Gripper transition markers

Usage:
    # Compare original vs one humanized demo:
    python A_compare_video.py \\
        --orig_sim  result/.../orig/.../humanized_sim.npz \\
        --orig_vid  result/.../orig/.../demo_00_replay_joint.mp4 \\
        --hum_sim   result/.../test/.../humanized_sim.npz \\
        --hum_vid   result/.../test/.../demo_00_replay_joint.mp4 \\
        --hum_npz   result/.../test/.../humanized.npz \\
        --hum_label "v12" \\
        --out_video comparison.mp4

    # Compare original vs multiple humanized demos:
    python A_compare_video.py \\
        --orig_sim  ... --orig_vid ... \\
        --hum_sim   sim1.npz sim2.npz \\
        --hum_vid   vid1.mp4 vid2.mp4 \\
        --hum_npz   npz1.npz npz2.npz \\
        --hum_label "v11" "v12" \\
        --out_video comparison.mp4

    # Batch mode from JSON:
    python A_compare_video.py --batch_json failed_demos.json --config_root result/v12_test
"""

import argparse, json, os, sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Color helpers ──

def blend_phase_str(b):
    if b >= 0.5: return "CRIT"
    elif b >= 0.05: return "PART"
    else: return "FREE"

def blend_phase_color(b):
    """BGR color for blend phase."""
    if b >= 0.5: return (0, 0, 255)      # RED
    elif b >= 0.05: return (0, 165, 255)  # ORANGE
    else: return (0, 255, 0)              # GREEN

def tcp_diff_color(mm):
    """BGR color for TCP position difference."""
    if mm < 5: return (0, 255, 0)         # GREEN
    elif mm < 20: return (0, 255, 255)    # YELLOW
    elif mm < 50: return (0, 165, 255)    # ORANGE
    else: return (0, 0, 255)              # RED

def add_text(frame, text, pos, color=(255,255,255), scale=0.5, thickness=1, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    if bg:
        cv2.rectangle(frame, (x-2, y-th-4), (x+tw+2, y+baseline+2), (0,0,0), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

def quat_angular_diff(q1, q2):
    T = min(len(q1), len(q2))
    diffs = np.zeros(T)
    for t in range(T):
        try:
            r1 = R.from_quat(q1[t])
            r2 = R.from_quat(q2[t])
            diffs[t] = np.degrees((r1.inv() * r2).magnitude())
        except Exception:
            diffs[t] = 0.0
    return diffs

def detect_gripper_transitions(gripper_cmds):
    trans = []
    for t in range(1, len(gripper_cmds)):
        s0, s1 = np.sign(gripper_cmds[t-1]), np.sign(gripper_cmds[t])
        if s0 != s1 and s0 != 0 and s1 != 0:
            trans.append(t)
    return trans

def load_npz_safe(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None

GRIPPER_BORDER_FRAMES = 5  # frames before/after transition to show border
BORDER_COLOR = (255, 0, 255)  # magenta
BORDER_WIDTH = 4


def draw_gripper_border(frame, frame_idx, transitions, border_frames=GRIPPER_BORDER_FRAMES):
    """Draw magenta border around frame if near a gripper state change."""
    for gt in transitions:
        if abs(frame_idx - gt) <= border_frames:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w-1, h-1), BORDER_COLOR, BORDER_WIDTH)
            return True
    return False


def make_comparison_video(orig_sim_path, orig_vid_path,
                          hum_sim_paths, hum_vid_paths, hum_npz_paths,
                          hum_labels, out_video_path, task_short="",
                          demo_idx=0):
    """Generate side-by-side comparison video.

    Args:
        orig_sim_path: path to original humanized_sim.npz
        orig_vid_path: path to original replay video
        hum_sim_paths: list of paths to humanized sim NPZs
        hum_vid_paths: list of paths to humanized replay videos
        hum_npz_paths: list of paths to humanized.npz (preprocessor output)
        hum_labels: list of labels (e.g. ["v11", "v12"])
        out_video_path: output video path
        task_short: task short name (e.g. "KS3")
        demo_idx: demo index
    """
    n_hum = len(hum_sim_paths)
    n_panels = 1 + n_hum  # orig + N humanized

    # Load data
    orig_sim = load_npz_safe(orig_sim_path)
    hum_sims = [load_npz_safe(p) for p in hum_sim_paths]
    hum_npzs = [load_npz_safe(p) for p in hum_npz_paths]

    if orig_sim is None:
        print(f"  SKIP: missing orig sim {orig_sim_path}")
        return False

    # Determine T
    T = len(orig_sim["joint_states_sim"])
    for hs in hum_sims:
        if hs is not None:
            T = min(T, len(hs["joint_states_sim"]))

    # Extract EE data
    has_ee = "ee_pos" in orig_sim
    orig_ee = orig_sim["ee_pos"][:T] if has_ee else None
    orig_eq = orig_sim["ee_quat"][:T] if has_ee and "ee_quat" in orig_sim else None

    hum_ees = []
    hum_eqs = []
    for hs in hum_sims:
        if hs is not None and "ee_pos" in hs:
            hum_ees.append(hs["ee_pos"][:T])
            hum_eqs.append(hs["ee_quat"][:T] if "ee_quat" in hs else None)
        else:
            hum_ees.append(None)
            hum_eqs.append(None)

    # Compute TCP diffs and orientation diffs
    tcp_diffs = []
    ori_diffs = []
    for i in range(n_hum):
        if orig_ee is not None and hum_ees[i] is not None:
            tcp_diffs.append(np.linalg.norm(orig_ee - hum_ees[i], axis=1) * 1000)
        else:
            tcp_diffs.append(None)
        if orig_eq is not None and hum_eqs[i] is not None:
            ori_diffs.append(quat_angular_diff(orig_eq, hum_eqs[i]))
        else:
            ori_diffs.append(None)

    # Gripper transitions (from orig demo actions)
    orig_grip = orig_sim.get("gripper_commands")
    if orig_grip is not None:
        orig_grip = orig_grip[:T].flatten()
        orig_transitions = detect_gripper_transitions(orig_grip)
    else:
        orig_transitions = []

    # Humanized gripper transitions and blend
    hum_transitions = []
    hum_blends = []
    for i in range(n_hum):
        if hum_npzs[i] is not None and "gripper_commands_human" in hum_npzs[i]:
            hg = hum_npzs[i]["gripper_commands_human"][:T].flatten()
            hum_transitions.append(detect_gripper_transitions(hg))
        else:
            hum_transitions.append(orig_transitions)
        if hum_npzs[i] is not None and "approach_blend" in hum_npzs[i]:
            hum_blends.append(hum_npzs[i]["approach_blend"][:T])
        else:
            hum_blends.append(None)

    # Success info
    orig_success = bool(orig_sim.get("task_success", False))
    orig_succ_step = int(orig_sim.get("task_success_step", -1))
    hum_successes = []
    hum_succ_steps = []
    for hs in hum_sims:
        if hs is not None:
            hum_successes.append(bool(hs.get("task_success", False)))
            hum_succ_steps.append(int(hs.get("task_success_step", -1)))
        else:
            hum_successes.append(False)
            hum_succ_steps.append(-1)

    # Object state comparison
    has_obj = "sim_states" in orig_sim
    obj_diffs = []
    if has_obj:
        orig_ss = orig_sim["sim_states"][:T]
        robot_qdim = 18
        for i in range(n_hum):
            if hum_sims[i] is not None and "sim_states" in hum_sims[i]:
                hum_ss = hum_sims[i]["sim_states"][:T]
                min_dim = min(orig_ss.shape[1], hum_ss.shape[1])
                if min_dim > robot_qdim + 5:
                    od = np.abs(orig_ss[:, robot_qdim:min_dim] -
                                hum_ss[:, robot_qdim:min_dim])
                    obj_diffs.append(np.max(od, axis=1))
                else:
                    obj_diffs.append(None)
            else:
                obj_diffs.append(None)

    # Open video captures
    all_vid_paths = [orig_vid_path] + hum_vid_paths
    caps = []
    for vp in all_vid_paths:
        if os.path.isfile(vp):
            caps.append(cv2.VideoCapture(vp))
        else:
            caps.append(None)

    if caps[0] is None:
        print(f"  SKIP: missing orig video {orig_vid_path}")
        return False

    fps = caps[0].get(cv2.CAP_PROP_FPS) or 20
    dims = []
    for c in caps:
        if c is not None:
            dims.append((int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        else:
            dims.append((256, 256))

    target_h = max(d[1] for d in dims)
    target_ws = [int(d[0] * target_h / max(d[1], 1)) for d in dims]

    gap_w = 3
    info_h = 160
    out_w = sum(target_ws) + gap_w * (n_panels - 1)
    out_h = target_h + info_h

    os.makedirs(os.path.dirname(out_video_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (out_w, out_h))

    # Labels
    labels = [("ORIGINAL", (0, 255, 0) if orig_success else (0, 0, 255))]
    for i in range(n_hum):
        l = hum_labels[i] if i < len(hum_labels) else f"HUM_{i}"
        c = (0, 255, 0) if hum_successes[i] else (0, 0, 255)
        labels.append((l, c))

    frame_idx = 0
    while True:
        frames = []
        any_ok = False
        for ci, cap in enumerate(caps):
            if cap is not None:
                ret, frame = cap.read()
                if not ret:
                    frames.append(np.zeros((dims[ci][1], dims[ci][0], 3), dtype=np.uint8))
                else:
                    frames.append(frame)
                    any_ok = True
            else:
                frames.append(np.zeros((dims[ci][1], dims[ci][0], 3), dtype=np.uint8))
        if not any_ok:
            break

        resized = []
        for ci, frame in enumerate(frames):
            f = cv2.resize(frame, (target_ws[ci], target_h))

            # Panel label and status
            label_text, label_color = labels[ci]
            status = "OK" if (orig_success if ci == 0 else hum_successes[ci-1]) else "FAIL"
            add_text(f, f"{label_text} - {status}", (5, 20), color=label_color)
            add_text(f, f"Frame {frame_idx}", (5, target_h - 10),
                     color=(200, 200, 200), scale=0.4)

            # Blend overlay for humanized panels
            if ci >= 1 and frame_idx < T:
                hi = ci - 1
                if hum_blends[hi] is not None:
                    b = hum_blends[hi][min(frame_idx, len(hum_blends[hi])-1)]
                    add_text(f, f"blend={b:.3f} [{blend_phase_str(b)}]",
                             (5, 40), color=blend_phase_color(b), scale=0.45)

            # Gripper state change border
            if ci == 0:
                draw_gripper_border(f, frame_idx, orig_transitions)
            else:
                hi = ci - 1
                draw_gripper_border(f, frame_idx, hum_transitions[hi])

            resized.append(f)

        # Assemble top row
        parts = [resized[0]]
        gap = np.zeros((target_h, gap_w, 3), dtype=np.uint8)
        for ci in range(1, n_panels):
            parts.append(gap)
            parts.append(resized[ci])
        top = np.hstack(parts)

        # Info bar
        info_bar = np.zeros((info_h, out_w, 3), dtype=np.uint8)

        # Title
        title = f"{task_short} demo {demo_idx}  |  Orig:{'OK' if orig_success else 'FAIL'}"
        for i in range(n_hum):
            title += f"  {hum_labels[i] if i < len(hum_labels) else f'H{i}'}:{'OK' if hum_successes[i] else 'FAIL'}"
        add_text(info_bar, title, (5, 16), color=(255,255,255), scale=0.45, bg=False)

        # TCP/Ori errors
        y_pos = 36
        for i in range(n_hum):
            if tcp_diffs[i] is not None and frame_idx < T:
                lbl = hum_labels[i] if i < len(hum_labels) else f"H{i}"
                tcp_val = tcp_diffs[i][frame_idx]
                add_text(info_bar,
                         f"TCP orig->{lbl}: {tcp_val:.1f}mm",
                         (5, y_pos), color=tcp_diff_color(tcp_val), scale=0.4, bg=False)
                if ori_diffs[i] is not None:
                    ori_val = ori_diffs[i][frame_idx]
                    add_text(info_bar,
                             f"  Ori: {ori_val:.1f}deg",
                             (250, y_pos), color=(180,180,180), scale=0.4, bg=False)
                y_pos += 16

        # Object state diff
        for i in range(n_hum):
            if i < len(obj_diffs) and obj_diffs[i] is not None and frame_idx < T:
                lbl = hum_labels[i] if i < len(hum_labels) else f"H{i}"
                ov = obj_diffs[i][frame_idx]
                color = (0, 255, 0) if ov < 0.05 else ((0, 255, 255) if ov < 0.1 else (0, 0, 255))
                add_text(info_bar, f"Obj orig->{lbl}: {ov:.4f}",
                         (5, y_pos), color=color, scale=0.35, bg=False)
                y_pos += 14

        # Blend display
        for i in range(n_hum):
            if hum_blends[i] is not None and frame_idx < T:
                lbl = hum_labels[i] if i < len(hum_labels) else f"H{i}"
                b = hum_blends[i][min(frame_idx, len(hum_blends[i])-1)]
                add_text(info_bar, f"{lbl} blend={b:.3f} [{blend_phase_str(b)}]",
                         (5, y_pos), color=blend_phase_color(b), scale=0.35, bg=False)
                y_pos += 14

        # Mini graph area
        graph_x0 = out_w // 2
        graph_w = out_w // 2 - 10

        # TCP diff graph
        if T > 0:
            all_tcp_max = 1
            for td in tcp_diffs:
                if td is not None:
                    all_tcp_max = max(all_tcp_max, td.max())

            bar_h_max = 40
            graph_y_base = 50
            colors_list = [(0, 255, 255), (0, 165, 255), (255, 0, 255)]

            for i in range(n_hum):
                if tcp_diffs[i] is not None:
                    col = colors_list[i % len(colors_list)]
                    for px in range(graph_w):
                        t_idx = int(px * T / graph_w)
                        if t_idx >= T: break
                        bh = min(int(tcp_diffs[i][t_idx] / all_tcp_max * bar_h_max), bar_h_max)
                        x = graph_x0 + px
                        cv2.line(info_bar, (x, graph_y_base), (x, graph_y_base - bh), col, 1)

            # Blend strip (first humanized)
            if hum_blends[0] is not None:
                for px in range(graph_w):
                    t_idx = int(px * T / graph_w)
                    if t_idx >= T: break
                    b = hum_blends[0][min(t_idx, len(hum_blends[0])-1)]
                    x = graph_x0 + px
                    cv2.line(info_bar, (x, graph_y_base+1), (x, graph_y_base+5),
                             blend_phase_color(b), 1)

            # Cursor
            if frame_idx < T:
                mx = graph_x0 + int(frame_idx * graph_w / T)
                cv2.line(info_bar, (mx, graph_y_base), (mx, 8), (255, 255, 255), 2)

            add_text(info_bar, f"TCP diff (max {all_tcp_max:.0f}mm)",
                     (graph_x0, 8), color=(180,180,180), scale=0.28, bg=False)

            # Gripper transition markers
            for gt in orig_transitions:
                gx = graph_x0 + int(gt * graph_w / T)
                cv2.line(info_bar, (gx, 10), (gx, graph_y_base), BORDER_COLOR, 1)

            # Success step markers
            if orig_succ_step > 0:
                sx = graph_x0 + int(orig_succ_step * graph_w / T)
                cv2.line(info_bar, (sx, 10), (sx, graph_y_base), (0, 255, 0), 2)
            for i in range(n_hum):
                if hum_succ_steps[i] > 0:
                    sx = graph_x0 + int(hum_succ_steps[i] * graph_w / T)
                    cv2.line(info_bar, (sx, 10), (sx, graph_y_base),
                             colors_list[i % len(colors_list)], 2)

        # Ori diff graph
        if T > 0:
            all_ori_max = 1
            for od in ori_diffs:
                if od is not None:
                    all_ori_max = max(all_ori_max, od.max())

            graph_y2 = 110
            bar_h2 = 35
            for i in range(n_hum):
                if ori_diffs[i] is not None:
                    col = colors_list[i % len(colors_list)]
                    for px in range(graph_w):
                        t_idx = int(px * T / graph_w)
                        if t_idx >= T: break
                        bh = min(int(ori_diffs[i][t_idx] / all_ori_max * bar_h2), bar_h2)
                        x = graph_x0 + px
                        cv2.line(info_bar, (x, graph_y2), (x, graph_y2 - bh), col, 1)

            if frame_idx < T:
                mx = graph_x0 + int(frame_idx * graph_w / T)
                cv2.line(info_bar, (mx, graph_y2), (mx, graph_y2 - bar_h2), (255,255,255), 2)

            add_text(info_bar, f"Ori diff (max {all_ori_max:.1f}deg)",
                     (graph_x0, graph_y2 - bar_h2 - 2), color=(180,180,180), scale=0.28, bg=False)

        # Legend
        add_text(info_bar, "Green=success  Magenta=gripper_transition  BottomStrip=blend  WhiteLine=cursor",
                 (5, info_h - 8), color=(120,120,120), scale=0.28, bg=False)

        canvas = np.vstack([top, info_bar])
        writer.write(canvas)
        frame_idx += 1

    for cap in caps:
        if cap is not None:
            cap.release()
    writer.release()
    print(f"  Video: {out_video_path} ({frame_idx} frames)")
    return True


def main():
    ap = argparse.ArgumentParser(
        description="Side-by-side comparison video: Original vs humanized demo(s)")

    # Single-video mode
    ap.add_argument("--orig_sim", help="Path to original humanized_sim.npz")
    ap.add_argument("--orig_vid", help="Path to original replay video")
    ap.add_argument("--hum_sim", nargs="+", help="Path(s) to humanized sim NPZ(s)")
    ap.add_argument("--hum_vid", nargs="+", help="Path(s) to humanized replay video(s)")
    ap.add_argument("--hum_npz", nargs="+", help="Path(s) to humanized.npz (preprocessor)")
    ap.add_argument("--hum_label", nargs="+", default=["humanized"],
                    help="Label(s) for humanized panel(s)")
    ap.add_argument("--out_video", default="comparison.mp4",
                    help="Output video path")
    ap.add_argument("--task", default="", help="Task short name (e.g. KS3)")
    ap.add_argument("--demo_idx", type=int, default=0)

    # Batch mode
    ap.add_argument("--batch_json", help="JSON file with list of demos to compare")
    ap.add_argument("--config_root", help="Root directory for batch mode")
    ap.add_argument("--orig_root", help="Override orig root for batch")
    ap.add_argument("--out_dir", default=None, help="Output directory for batch videos")

    args = ap.parse_args()

    if args.batch_json:
        # Batch mode
        if not os.path.isfile(args.batch_json):
            print(f"ERROR: batch JSON not found: {args.batch_json}")
            sys.exit(1)
        with open(args.batch_json) as f:
            demos = json.load(f)

        config_root = args.config_root or os.path.dirname(args.batch_json)
        orig_root = args.orig_root or config_root
        out_dir = args.out_dir or os.path.join(config_root, "comparison_videos")
        os.makedirs(out_dir, exist_ok=True)

        print(f"Batch mode: {len(demos)} demos")
        for d in demos:
            task = d["task"]
            demo = d["demo"]
            demo_str = f"demo_{demo:02d}"
            task_name = d.get("task_name", "")

            orig_sim_p = d.get("orig_sim", "")
            orig_vid_p = d.get("orig_vid", "")
            hum_sim_ps = d.get("hum_sims", [])
            hum_vid_ps = d.get("hum_vids", [])
            hum_npz_ps = d.get("hum_npzs", [])
            labels = d.get("labels", ["humanized"])

            out_path = os.path.join(out_dir, f"{task}_d{demo:02d}_compare.mp4")
            make_comparison_video(
                orig_sim_p, orig_vid_p,
                hum_sim_ps, hum_vid_ps, hum_npz_ps,
                labels, out_path, task, demo)
    else:
        # Single mode
        if not args.orig_sim or not args.orig_vid:
            print("ERROR: --orig_sim and --orig_vid required for single mode")
            sys.exit(1)
        hum_sims = args.hum_sim or []
        hum_vids = args.hum_vid or []
        hum_npzs = args.hum_npz or []
        # Pad lists to same length
        n = max(len(hum_sims), len(hum_vids))
        while len(hum_sims) < n: hum_sims.append("")
        while len(hum_vids) < n: hum_vids.append("")
        while len(hum_npzs) < n: hum_npzs.append("")

        make_comparison_video(
            args.orig_sim, args.orig_vid,
            hum_sims, hum_vids, hum_npzs,
            args.hum_label, args.out_video,
            args.task, args.demo_idx)


if __name__ == "__main__":
    main()
