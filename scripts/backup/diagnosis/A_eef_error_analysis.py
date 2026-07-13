#!/usr/bin/env python3
"""Compute EEF position and orientation errors: humanized vs original demo.

For each completed NPZ, loads joint_states_demo and joint_states_human,
runs FK via MuJoCo to get EEF pos/ori, and reports errors per-task.
Also reports orientation error specifically during critical phase (blend>=0.55).
"""
import os, sys, glob, warnings
import numpy as np

# Silence robosuite warnings
warnings.filterwarnings("ignore")
os.environ["MUJOCO_GL"] = "egl"

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mujoco
from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark

# Robosuite env setup
from A_preprocess_human_demo_16 import ControlEnv, unwrap_mujoco

RESULT_DIR = os.path.join(os.path.dirname(__file__),
    "result/humanized_npz/libero_10_humanized_v16p25")

TASK_SHORT = {
    "KITCHEN_SCENE3": "KS3", "KITCHEN_SCENE4": "KS4",
    "KITCHEN_SCENE6": "KS6", "KITCHEN_SCENE8": "KS8",
    "LIVING_ROOM_SCENE1": "LR1", "LIVING_ROOM_SCENE5": "LR5",
    "LIVING_ROOM_SCENE6": "LR6", "STUDY_SCENE1": "SS1",
}


def rotation_angle_deg(R1, R2):
    """Angle in degrees between two rotation matrices."""
    R_err = R1 @ R2.T
    trace = np.clip(R_err.trace(), -1.0, 3.0)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return np.degrees(angle)


def compute_eef_errors(model, data, tcp_id, q_demo, q_human, approach_blend):
    """Compute per-frame EEF position error (mm) and orientation error (deg)."""
    T = q_demo.shape[0]
    pos_err = np.zeros(T)
    ori_err = np.zeros(T)

    # FK for demo
    demo_pos = np.zeros((T, 3))
    demo_ori = np.zeros((T, 3, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_fwdPosition(model, data)
        demo_pos[t] = data.xpos[tcp_id].copy()
        demo_ori[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    # FK for humanized
    human_pos = np.zeros((T, 3))
    human_ori = np.zeros((T, 3, 3))
    for t in range(T):
        data.qpos[:] = 0.0
        data.qpos[:7] = q_human[t]
        mujoco.mj_fwdPosition(model, data)
        human_pos[t] = data.xpos[tcp_id].copy()
        human_ori[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    for t in range(T):
        pos_err[t] = np.linalg.norm(demo_pos[t] - human_pos[t]) * 1000  # mm
        ori_err[t] = rotation_angle_deg(demo_ori[t], human_ori[t])

    # Critical phase = blend >= 0.55
    crit_mask = approach_blend >= 0.55
    partial_mask = (approach_blend >= 0.10) & (approach_blend < 0.55)
    free_mask = approach_blend < 0.10

    return {
        "pos_err_all_mean": float(np.mean(pos_err)),
        "pos_err_all_max": float(np.max(pos_err)),
        "pos_err_crit_mean": float(np.mean(pos_err[crit_mask])) if crit_mask.any() else 0.0,
        "pos_err_partial_mean": float(np.mean(pos_err[partial_mask])) if partial_mask.any() else 0.0,
        "pos_err_free_mean": float(np.mean(pos_err[free_mask])) if free_mask.any() else 0.0,
        "ori_err_all_mean": float(np.mean(ori_err)),
        "ori_err_all_max": float(np.max(ori_err)),
        "ori_err_crit_mean": float(np.mean(ori_err[crit_mask])) if crit_mask.any() else 0.0,
        "ori_err_partial_mean": float(np.mean(ori_err[partial_mask])) if partial_mask.any() else 0.0,
        "ori_err_free_mean": float(np.mean(ori_err[free_mask])) if free_mask.any() else 0.0,
        "n_crit": int(crit_mask.sum()),
        "n_partial": int(partial_mask.sum()),
        "n_free": int(free_mask.sum()),
        "T": T,
    }


def main():
    B = get_benchmark("libero_10")()
    task_names = B.get_task_names()

    # Map task folder names to task info
    task_dirs = sorted(glob.glob(os.path.join(RESULT_DIR, "*_demo")))

    # Collect results per short name
    from collections import defaultdict
    task_results = defaultdict(list)

    for task_dir in task_dirs:
        folder_name = os.path.basename(task_dir)
        # Identify short name
        short = None
        for prefix, sn in TASK_SHORT.items():
            if folder_name.startswith(prefix):
                short = sn
                break
        if short is None:
            # Handle LR2a, LR2c
            if "LIVING_ROOM_SCENE2" in folder_name:
                if "alphabet_soup_and_the_tomato" in folder_name:
                    short = "LR2a"
                elif "cream_cheese_box_and_the_butter" in folder_name:
                    short = "LR2c"
        if short is None:
            print(f"SKIP unknown: {folder_name}")
            continue

        # Find task index for env creation
        task_name_full = folder_name.replace("_demo", "")
        # Match to benchmark task names
        task_idx = None
        for i, tn in enumerate(task_names):
            if tn.replace(" ", "_") in task_name_full or task_name_full.replace("_", " ").startswith(tn[:30]):
                task_idx = i
                break
        if task_idx is None:
            # Try exact folder match
            for i, tn in enumerate(task_names):
                tn_clean = tn.lower().replace(" ", "_")
                fn_clean = task_name_full.lower()
                if tn_clean[:40] == fn_clean[:40]:
                    task_idx = i
                    break

        if task_idx is None:
            print(f"SKIP can't match task: {folder_name}")
            continue

        # Build env once per task
        bddl_path = B.get_task_bddl_file_path(task_idx)
        print(f"\n{'='*60}")
        print(f"Task: {short} ({folder_name[:50]}...)")
        print(f"{'='*60}")

        env = ControlEnv(
            bddl_file_name=bddl_path, robots=["Panda"],
            controller="JOINT_POSITION", has_renderer=False,
            use_camera_obs=False, horizon=1000, ignore_done=True,
            hard_reset=True,
        )
        sim = env.sim
        model, data = unwrap_mujoco(sim)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")

        # Find all demo NPZs
        npz_files = sorted(glob.glob(os.path.join(task_dir, "humanized_demo/demo_*/humanized.npz")))
        print(f"  Found {len(npz_files)} demos")

        for npz_path in npz_files:
            npz = np.load(npz_path, allow_pickle=True)
            q_demo = npz["joint_states_demo"]    # (T, 7)
            q_human = npz["joint_states_human"]  # (T, 7)
            blend = npz["approach_blend"]        # (T,)

            errs = compute_eef_errors(model, data, tcp_id, q_demo, q_human, blend)
            task_results[short].append(errs)

        env.close()

    # ═══ Print Summary ═══
    print("\n" + "="*80)
    print("EEF ERROR SUMMARY (humanized vs original)")
    print("="*80)

    header = (f"{'Task':>5} | {'N':>3} | "
              f"{'Pos ALL':>8} | {'Pos Crit':>8} | {'Pos Part':>8} | {'Pos Free':>8} | "
              f"{'Ori ALL':>8} | {'Ori Crit':>8} | {'Ori Part':>8} | {'Ori Free':>8} | "
              f"{'MaxPos':>7} | {'MaxOri':>7}")
    print(header)
    print("-"*len(header))

    all_results = []
    for short in ["KS3","KS4","KS6","KS8","LR1","LR2a","LR2c","LR5","LR6","SS1"]:
        results = task_results.get(short, [])
        if not results:
            print(f"{short:>5} | --- no data ---")
            continue

        n = len(results)
        pos_all = np.mean([r["pos_err_all_mean"] for r in results])
        pos_crit = np.mean([r["pos_err_crit_mean"] for r in results])
        pos_part = np.mean([r["pos_err_partial_mean"] for r in results])
        pos_free = np.mean([r["pos_err_free_mean"] for r in results])
        ori_all = np.mean([r["ori_err_all_mean"] for r in results])
        ori_crit = np.mean([r["ori_err_crit_mean"] for r in results])
        ori_part = np.mean([r["ori_err_partial_mean"] for r in results])
        ori_free = np.mean([r["ori_err_free_mean"] for r in results])
        max_pos = np.max([r["pos_err_all_max"] for r in results])
        max_ori = np.max([r["ori_err_all_max"] for r in results])

        print(f"{short:>5} | {n:>3} | "
              f"{pos_all:>7.2f}m | {pos_crit:>7.2f}m | {pos_part:>7.2f}m | {pos_free:>7.2f}m | "
              f"{ori_all:>7.2f}° | {ori_crit:>7.2f}° | {ori_part:>7.2f}° | {ori_free:>7.2f}° | "
              f"{max_pos:>6.1f}m | {max_ori:>6.1f}°")
        all_results.extend(results)

    if all_results:
        print("-"*len(header))
        n = len(all_results)
        pos_all = np.mean([r["pos_err_all_mean"] for r in all_results])
        pos_crit = np.mean([r["pos_err_crit_mean"] for r in all_results])
        pos_part = np.mean([r["pos_err_partial_mean"] for r in all_results])
        pos_free = np.mean([r["pos_err_free_mean"] for r in all_results])
        ori_all = np.mean([r["ori_err_all_mean"] for r in all_results])
        ori_crit = np.mean([r["ori_err_crit_mean"] for r in all_results])
        ori_part = np.mean([r["ori_err_partial_mean"] for r in all_results])
        ori_free = np.mean([r["ori_err_free_mean"] for r in all_results])
        max_pos = np.max([r["pos_err_all_max"] for r in all_results])
        max_ori = np.max([r["ori_err_all_max"] for r in all_results])

        print(f"{'ALL':>5} | {n:>3} | "
              f"{pos_all:>7.2f}m | {pos_crit:>7.2f}m | {pos_part:>7.2f}m | {pos_free:>7.2f}m | "
              f"{ori_all:>7.2f}° | {ori_crit:>7.2f}° | {ori_part:>7.2f}° | {ori_free:>7.2f}° | "
              f"{max_pos:>6.1f}m | {max_ori:>6.1f}°")

        # Phase breakdown
        print("\n" + "="*60)
        print("PHASE BREAKDOWN (aggregate across all demos)")
        print("="*60)
        total_crit = sum(r["n_crit"] for r in all_results)
        total_part = sum(r["n_partial"] for r in all_results)
        total_free = sum(r["n_free"] for r in all_results)
        total_frames = sum(r["T"] for r in all_results)
        print(f"  Critical frames: {total_crit}/{total_frames} ({100*total_crit/total_frames:.1f}%)")
        print(f"  Partial frames:  {total_part}/{total_frames} ({100*total_part/total_frames:.1f}%)")
        print(f"  Free frames:     {total_free}/{total_frames} ({100*total_free/total_frames:.1f}%)")
        print(f"\n  Pos err units = mm, Ori err units = degrees")


if __name__ == "__main__":
    main()
