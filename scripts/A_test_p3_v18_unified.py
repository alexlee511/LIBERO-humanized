#!/usr/bin/env python3
# A_test_p3_v18_unified.py
# ──────────────────────────────────────────────────────────────
# Test unified parameters (w_ori=5, boost=5, w_temporal=12) on
# KS4 / KS6 / LR1 with MULTIPLE demo indices to find configs
# where both humanized AND original demo replay succeed.
#
# Results saved to: scripts/result/check_p3_v18/unified/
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
RESULT_DIR = os.path.join(SCRIPTS_DIR, "result", "check_p3_v18", "unified")

# ── Tasks × demo indices to try ──
TASKS = {
    "KS4": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "LR1": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
}

# Try a few demo indices per task (spread across dataset)
DEMO_INDICES = {
    "KS4": [0, 1, 2, 3, 5],
    "KS6": [0, 1, 2, 3, 5],
    "LR1": [0, 1, 2, 3, 5],
}

# ── UNIFIED parameters (same for all tasks) ──
REPLAY_KP = 2.5
MAX_RETRIES = 5

UNIFIED_ARGS = [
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
    "--w_ori", "5.0",
    "--approach_ori_boost", "5.0",
    "--w_temporal", "12.0",
]


def run_task(label, task_name, demo_idx):
    """Run preprocess → replay → eval for one task+demo. Returns summary dict."""
    tag = f"{label}_d{demo_idx}"
    t0 = time.time()
    hdf5 = os.path.join(DATA_DIR, f"{task_name}_demo.hdf5")
    task_root = os.path.join(RESULT_DIR, "libero_10",
                             f"{task_name}_demo_v18")
    demo_tag = f"demo_{demo_idx:02d}"
    hum_dir = os.path.join(task_root, "humanized_demo", demo_tag)
    os.makedirs(hum_dir, exist_ok=True)
    log_path = os.path.join(RESULT_DIR, f"{tag}_log.txt")

    results = {"tag": tag, "label": label, "demo_idx": demo_idx,
               "preprocess": False, "replay": False,
               "hum_success": None, "demo_success": None, "eval_done": False}

    with open(log_path, "w") as log:
        # ── Step 1: Preprocess ──
        log.write(f"{'='*70}\n  PREPROCESS {tag}\n{'='*70}\n")
        log.flush()
        cmd1 = [
            PYTHON, "A_preprocess_human_demo_3.py",
            "--hdf5", hdf5,
            "--suite", "libero_10",
            "--demo_idx", str(demo_idx),
            "--projector", "18",
            "--out_dir", hum_dir,
            "--out_name", "humanized",
        ] + UNIFIED_ARGS

        p = subprocess.run(cmd1, cwd=SCRIPTS_DIR,
                           stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            log.write(f"\n[ERROR] Preprocess failed rc={p.returncode}\n")
            results["time"] = time.time() - t0
            return results
        results["preprocess"] = True

        # ── Step 2: Replay + Eval with retries ──
        for attempt in range(1, MAX_RETRIES + 1):
            log.write(f"\n{'='*70}\n  REPLAY + EVAL {tag} (attempt {attempt}/{MAX_RETRIES})\n{'='*70}\n")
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
                log.write(f"\n[ERROR] Pipeline failed rc={p.returncode}\n")
                results["time"] = time.time() - t0
                return results

            # Check success
            success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
            hum_passed = False
            demo_passed = False
            if os.path.isfile(success_file):
                with open(success_file) as sf:
                    for line in sf:
                        if line.startswith("task_success=") and "True" in line:
                            hum_passed = True
                        if line.startswith("demo_replay_success=") and "True" in line:
                            demo_passed = True

            results["hum_success"] = str(hum_passed)
            results["demo_success"] = str(demo_passed)

            if hum_passed:
                log.write(f"\n[OK] Humanized PASSED on attempt {attempt} (demo={demo_passed})\n")
                break
            else:
                log.write(f"\n[RETRY] Humanized FAILED on attempt {attempt}")
                if attempt < MAX_RETRIES:
                    log.write(" — retrying...\n")
                else:
                    log.write(" — no more retries.\n")

        results["replay"] = True

    # ── Parse final comparison scores ──
    eval_dir = os.path.join(task_root, "eval", demo_tag)
    comp_file = os.path.join(eval_dir, "compare_all", "comparison_summary.txt")
    if os.path.isfile(comp_file):
        results["eval_done"] = True
        results["comparison_file"] = comp_file

    # Parse average_unified for human/demo/sim
    for sub in ["eval_human", "eval_demo", "eval_sim"]:
        uf = os.path.join(eval_dir, sub, "average_unified.txt")
        if os.path.isfile(uf):
            with open(uf) as f:
                for line in f:
                    if "unified_score" in line:
                        results[f"unified_{sub}"] = line.split("=")[1].strip()
                    elif "unified_noMJE" in line:
                        results[f"noMJE_{sub}"] = line.split("=")[1].strip()

    # Parse average_metrics for detailed scores
    for sub in ["eval_human", "eval_demo"]:
        mf = os.path.join(eval_dir, sub, "average_metrics.txt")
        if os.path.isfile(mf):
            with open(mf) as f:
                for line in f:
                    line = line.strip()
                    for metric in ["SOAx", "EEA", "SOAq", "HJL", "MJE"]:
                        if line.startswith(f"{metric} "):
                            parts = line.split()
                            try:
                                results[f"{metric}_{sub}"] = float(parts[1])
                            except (IndexError, ValueError):
                                pass

    results["time"] = time.time() - t0
    return results


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Build list of all (label, task_name, demo_idx) jobs
    jobs = []
    for label, task_name in TASKS.items():
        for di in DEMO_INDICES[label]:
            jobs.append((label, task_name, di))

    print(f"[Test] Results → {RESULT_DIR}")
    print(f"[Test] UNIFIED params: w_ori=5.0, boost=5.0, w_temporal=12.0")
    print(f"[Test] Jobs: {len(jobs)} ({len(DEMO_INDICES['KS4'])} demos × 3 tasks)")
    print(f"[Test] Running {len(jobs)} jobs in parallel (max 6 workers) ...\n")
    t_start = time.time()

    all_results = []
    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = {}
        for label, task_name, di in jobs:
            f = executor.submit(run_task, label, task_name, di)
            futures[f] = f"{label}_d{di}"

        for future in as_completed(futures):
            tag = futures[future]
            try:
                r = future.result()
                all_results.append(r)
                hum = r.get("hum_success", "?")
                demo = r.get("demo_success", "?")
                dt = r.get("time", 0)
                print(f"  [{tag:8s}] hum={hum:5s}  demo={demo:5s}  ({dt:.0f}s)")
            except Exception as e:
                print(f"  [{tag:8s}] EXCEPTION: {e}")

    total = time.time() - t_start
    print(f"\nTotal wall time: {total:.0f}s\n")

    # ══════════════════════════════════════════════════════════
    #  RESULTS SUMMARY
    # ══════════════════════════════════════════════════════════
    print("=" * 100)
    print("  COMPREHENSIVE RESULTS (Unified: w_ori=5, boost=5, w_temporal=12)")
    print("=" * 100)

    # Sort by label then demo_idx
    all_results.sort(key=lambda r: (r["label"], r["demo_idx"]))

    # Header
    print(f"{'Tag':10s} | {'Hum':5s} {'Demo':5s} | {'unified(h)':>10s} {'noMJE(h)':>10s} "
          f"| {'unified(s)':>10s} {'noMJE(s)':>10s} "
          f"| {'SOAx(h)':>8s} {'EEA(h)':>8s} {'SOAq(h)':>8s} {'HJL(h)':>8s}")
    print("-" * 100)

    best_both = None  # best result where both hum AND demo pass
    best_hum = None   # best result where hum passes

    for r in all_results:
        tag = r["tag"]
        hum = "PASS" if r.get("hum_success") == "True" else "FAIL"
        demo = "PASS" if r.get("demo_success") == "True" else "FAIL"
        u_h = r.get("unified_eval_human", "?")
        n_h = r.get("noMJE_eval_human", "?")
        u_s = r.get("unified_eval_sim", "?")
        n_s = r.get("noMJE_eval_sim", "?")
        soax = r.get("SOAx_eval_human", "?")
        eea = r.get("EEA_eval_human", "?")
        soaq = r.get("SOAq_eval_human", "?")
        hjl = r.get("HJL_eval_human", "?")

        soax_s = f"{soax:.4f}" if isinstance(soax, float) else str(soax)
        eea_s = f"{eea:.4f}" if isinstance(eea, float) else str(eea)
        soaq_s = f"{soaq:.4f}" if isinstance(soaq, float) else str(soaq)
        hjl_s = f"{hjl:.4f}" if isinstance(hjl, float) else str(hjl)

        print(f"{tag:10s} | {hum:5s} {demo:5s} | {u_h:>10s} {n_h:>10s} "
              f"| {u_s:>10s} {n_s:>10s} "
              f"| {soax_s:>8s} {eea_s:>8s} {soaq_s:>8s} {hjl_s:>8s}")

        if hum == "PASS":
            if best_hum is None:
                best_hum = r
            if demo == "PASS":
                if best_both is None:
                    best_both = r

    print()

    # ── Detailed comparison for passing results ──
    print("=" * 100)
    print("  HUMAN-LIKENESS COMPARISON (humanized vs original demo)")
    print("=" * 100)

    for r in all_results:
        if r.get("hum_success") != "True":
            continue
        if not r.get("eval_done"):
            continue

        comp_file = r.get("comparison_file")
        if comp_file and os.path.isfile(comp_file):
            print(f"\n--- {r['tag']} ---")
            with open(comp_file) as f:
                print(f.read())

    # ── Summary of best results ──
    print("\n" + "=" * 100)
    print("  BEST RESULTS")
    print("=" * 100)
    if best_both:
        print(f"  Best (both pass): {best_both['tag']}")
    else:
        print("  No config found where BOTH humanized AND original demo pass.")
    if best_hum:
        print(f"  Best (hum pass):  {best_hum['tag']}")

    # Write summary to file
    summary_path = os.path.join(RESULT_DIR, "UNIFIED_SUMMARY.txt")
    with open(summary_path, "w") as sf:
        sf.write("# Unified Params Test Summary\n")
        sf.write(f"# w_ori=5.0, approach_ori_boost=5.0, w_temporal=12.0\n")
        sf.write(f"# Kp={REPLAY_KP}, MAX_RETRIES={MAX_RETRIES}\n\n")
        for r in all_results:
            tag = r["tag"]
            hum = "PASS" if r.get("hum_success") == "True" else "FAIL"
            demo = "PASS" if r.get("demo_success") == "True" else "FAIL"
            u_s = r.get("unified_eval_sim", "?")
            n_h = r.get("noMJE_eval_human", "?")
            sf.write(f"{tag:10s} hum={hum:5s} demo={demo:5s} unified(sim)={u_s} noMJE(hum)={n_h}\n")
        sf.write(f"\nBest (both pass): {best_both['tag'] if best_both else 'NONE'}\n")
        sf.write(f"Best (hum pass):  {best_hum['tag'] if best_hum else 'NONE'}\n")

    print(f"\nSummary saved to: {summary_path}")
    print(f"Logs: {RESULT_DIR}/*_log.txt")


if __name__ == "__main__":
    main()
