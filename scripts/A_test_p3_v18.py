#!/usr/bin/env python3
# A_test_p3_v18.py
# ──────────────────────────────────────────────────────────────
# Test A_preprocess_human_demo_3 + A_elbow_projector_18
# on KS4 (demo_0), KS6 (demo_2), LR1 (demo_0) in parallel.
#
# Results saved to: scripts/result/check_p3_v18/
# ──────────────────────────────────────────────────────────────

import os
import sys
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPTS_DIR),
                        "libero", "datasets", "libero_10")
RESULT_DIR = os.path.join(SCRIPTS_DIR, "result", "check_p3_v18")

TASKS = {
    "KS4": (
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        0,
    ),
    "KS6": (
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
        2,
    ),
    "LR1": (
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        0,
    ),
}

# Replay Kp for humanized demo
REPLAY_KP = 2.5

# ── Per-task preprocessing parameters ──
# (Different tasks need different smoothing/orientation trade-offs)
COMMON_ARGS = [
    "--approach_elbow_damp", "0.8",
    "--ori_weight", "1.0",
    "--ori_weight_antijerk", "0.5",
    "--blend_deadzone", "0.15",
    "--speed_thresh_frac", "0.25",
    "--gripper_lead", "10",
    "--gripper_lag", "5",
    "--tail_fraction", "0.05",
    "--tail_blend_max", "0.7",
    "--transition_margin", "0",
    "--transition_sigma", "5.0",
    "--proj_max_delta_deg", "0",
    "--max_delta_deg", "0",
    "--skip_ema",
]

TASK_ARGS = {
    # KS4: moderate temporal + strong orientation (cabinet task)
    "KS4": ["--w_ori", "5.0", "--approach_ori_boost", "5.0", "--w_temporal", "12.0"],
    # KS6: moderate temporal + strong orientation (microwave task)
    "KS6": ["--w_ori", "5.0", "--approach_ori_boost", "5.0", "--w_temporal", "12.0"],
    # LR1: light temporal + light orientation (basket, multiple grasps)
    "LR1": ["--w_ori", "3.0", "--approach_ori_boost", "5.0", "--w_temporal", "5.0"],
}


def run_task(label, task_name, demo_idx):
    """Run preprocess → replay → eval for one task. Returns summary string."""
    t0 = time.time()
    hdf5 = os.path.join(DATA_DIR, f"{task_name}_demo.hdf5")
    task_root = os.path.join(RESULT_DIR, "libero_10",
                             f"{task_name}_demo_v18")
    demo_tag = f"demo_{demo_idx:02d}"
    hum_dir = os.path.join(task_root, "humanized_demo", demo_tag)
    os.makedirs(hum_dir, exist_ok=True)
    log_path = os.path.join(RESULT_DIR, f"{label}_log.txt")

    results = {"label": label, "preprocess": False, "replay": False,
               "hum_success": None, "demo_success": None, "eval_done": False}

    with open(log_path, "w") as log:
        # ── Step 1: Preprocess with v3/v18 ──
        log.write(f"{'='*70}\n  PREPROCESS {label} (demo_{demo_idx})\n{'='*70}\n")
        log.flush()
        cmd1 = [
            PYTHON, "A_preprocess_human_demo_3.py",
            "--hdf5", hdf5,
            "--suite", "libero_10",
            "--demo_idx", str(demo_idx),
            "--projector", "18",
            "--out_dir", hum_dir,
            "--out_name", "humanized",
        ] + COMMON_ARGS + TASK_ARGS.get(label, [])

        p = subprocess.run(cmd1, cwd=SCRIPTS_DIR,
                           stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            log.write(f"\n[ERROR] Preprocess failed rc={p.returncode}\n")
            results["preprocess"] = False
            return results
        results["preprocess"] = True

        # ── Step 2: Replay + Eval via A_run_pipeline.py (with retry) ──
        MAX_RETRIES = 5
        for attempt in range(1, MAX_RETRIES + 1):
            log.write(f"\n{'='*70}\n  REPLAY + EVAL {label} (attempt {attempt}/{MAX_RETRIES})\n{'='*70}\n")
            log.flush()
            cmd2 = [
                PYTHON, "A_run_pipeline.py",
                "--hdf5", hdf5,
                "--suite", "libero_10",
                "--demo_idx", str(demo_idx),
                "--projector", "18",
                "--root_dir", task_root,
                "--steps", "replay", "eval",
                "--replay_mode", "both",
                "--no_save_views",
                "--kp_overshoot", str(REPLAY_KP),
            ]
            p = subprocess.run(cmd2, cwd=SCRIPTS_DIR,
                               stdout=log, stderr=subprocess.STDOUT)
            if p.returncode != 0:
                log.write(f"\n[ERROR] Replay+Eval failed rc={p.returncode}\n")
                return results

            # Check if humanized replay passed
            success_file_tmp = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
            hum_passed = False
            if os.path.isfile(success_file_tmp):
                with open(success_file_tmp) as sf:
                    for line in sf:
                        if line.startswith("task_success=") and "True" in line:
                            hum_passed = True
            if hum_passed:
                log.write(f"\n[OK] Humanized replay PASSED on attempt {attempt}\n")
                break
            else:
                log.write(f"\n[RETRY] Humanized replay FAILED on attempt {attempt}")
                if attempt < MAX_RETRIES:
                    log.write(f" — retrying...\n")
                else:
                    log.write(f" — no more retries.\n")
        results["replay"] = True

    # ── Parse success file ──
    success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
    if os.path.isfile(success_file):
        with open(success_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("task_success="):
                    results["hum_success"] = line.split("=")[1].strip()
                elif line.startswith("demo_replay_success="):
                    results["demo_success"] = line.split("=")[1].strip()

    # ── Parse eval summary ──
    eval_dir = os.path.join(task_root, "eval", demo_tag)
    for sub in ["eval_human", "eval_demo"]:
        summary = os.path.join(eval_dir, sub, "summary.txt")
        if os.path.isfile(summary):
            results["eval_done"] = True

    results["time"] = time.time() - t0
    return results


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"[Test] Results → {RESULT_DIR}")
    print(f"[Test] Tasks: {list(TASKS.keys())}")
    print(f"[Test] Running 3 tasks in parallel ...\n")
    t_start = time.time()

    # Run all 3 tasks in parallel using separate processes
    futures = {}
    with ProcessPoolExecutor(max_workers=3) as executor:
        for label, (task_name, demo_idx) in TASKS.items():
            f = executor.submit(run_task, label, task_name, demo_idx)
            futures[f] = label

        for future in as_completed(futures):
            label = futures[future]
            try:
                r = future.result()
                hum = r.get("hum_success", "?")
                demo = r.get("demo_success", "?")
                dt = r.get("time", 0)
                status = "OK" if r["replay"] else "FAIL"
                print(f"  [{label}] {status}  hum={hum}  demo={demo}  ({dt:.0f}s)")
            except Exception as e:
                print(f"  [{label}] EXCEPTION: {e}")

    total = time.time() - t_start
    print(f"\nTotal wall time: {total:.0f}s\n")

    # ── Print comparative summary ──
    print("=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    for label, (task_name, demo_idx) in TASKS.items():
        task_root = os.path.join(RESULT_DIR, "libero_10",
                                 f"{task_name}_demo_v18")
        demo_tag = f"demo_{demo_idx:02d}"
        hum_dir = os.path.join(task_root, "humanized_demo", demo_tag)
        success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")

        hum_ok = "?"
        demo_ok = "?"
        if os.path.isfile(success_file):
            with open(success_file) as f:
                for line in f:
                    if line.startswith("task_success="):
                        hum_ok = "PASS" if "True" in line else "FAIL"
                    elif line.startswith("demo_replay_success="):
                        demo_ok = "PASS" if "True" in line else "FAIL"

        # Read eval scores
        eval_dir = os.path.join(task_root, "eval", demo_tag)
        unified_h = "?"
        unified_d = "?"
        for sub, key in [("eval_human", "unified_h"), ("eval_demo", "unified_d")]:
            summary = os.path.join(eval_dir, sub, "summary.txt")
            if os.path.isfile(summary):
                with open(summary) as f:
                    for line in f:
                        if "unified" in line.lower():
                            parts = line.strip().split()
                            for p in parts:
                                try:
                                    val = float(p)
                                    if key == "unified_h":
                                        unified_h = f"{val:.4f}"
                                    else:
                                        unified_d = f"{val:.4f}"
                                    break
                                except ValueError:
                                    pass

        print(f"  {label:4s} | hum_replay={hum_ok:5s}  demo_replay={demo_ok:5s}"
              f"  | unified(hum)={unified_h}  unified(demo)={unified_d}")

    print()
    print(f"Logs:   {RESULT_DIR}/KS4_log.txt, KS6_log.txt, LR1_log.txt")
    print(f"Videos: {RESULT_DIR}/libero_10/*/video*/")
    print()


if __name__ == "__main__":
    main()
