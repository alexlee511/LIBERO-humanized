#!/usr/bin/env python3
# A_test_p3_v18_all10.py
# ──────────────────────────────────────────────────────────────
# Test preprocessor v3 + projector v18 with unified parameters
# on ALL 10 tasks in libero_10.
#
# Strategy per task:
#   Phase A — Find a demo where original replay succeeds
#     Try demo indices [0,1,2,3,4] → replay original 5 times each.
#     If any attempt succeeds, use that demo for Phase B.
#     If all 5 demos × 5 attempts fail, save last video+status.
#
#   Phase B — Humanize & replay
#     Preprocess with unified params, then replay humanized 5 times.
#     On first success → run eval. If all 5 fail → retry next demo.
#
#   Phase C — Compare scores
#     Run A_human_likeness_evaluate.py to get all metrics.
#
# Results saved to: scripts/result/check_p3_v18/all10/
# ──────────────────────────────────────────────────────────────

import os
import sys
import subprocess
import time
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPTS_DIR),
                        "libero", "datasets", "libero_10")
RESULT_DIR = os.path.join(SCRIPTS_DIR, "result", "check_p3_v18", "all10")

# All 10 tasks in libero_10
ALL_TASKS = {
    "KS3": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KS4": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KS8": "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LR1": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LR2A": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LR2B": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LR5": "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LR6": "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "SS1": "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
}

DEMO_CANDIDATES = [0, 1, 2, 3, 4]  # Try up to 5 demos per task
REPLAY_RETRIES = 5                   # Replay attempts per demo
REPLAY_KP = 2.5
HUM_MIN_TRIES = 3                    # Minimum humanized replay attempts even after success

# ── Unified preprocessing parameters (defaults match code) ──
# These are now the defaults in A_preprocess_human_demo_3.py but
# we pass them explicitly for clarity and reproducibility.
UNIFIED_ARGS = [
    "--w_ori", "5.0",
    "--approach_ori_boost", "5.0",
    "--w_temporal", "12.0",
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
    "--proj_max_delta_deg", "0",
    "--max_delta_deg", "0",
    "--skip_ema",
]


def _check_success(success_file, key="task_success"):
    """Read a success file and return True/False/None."""
    if not os.path.isfile(success_file):
        return None
    with open(success_file) as f:
        for line in f:
            if line.strip().startswith(f"{key}="):
                return "True" in line
    return None


def _parse_scores(eval_dir, sub="eval_human"):
    """Parse average_metrics.txt and average_unified.txt for all metric scores."""
    scores = {}
    # Parse average_metrics.txt  (format: m_HJL = 0.989005   (raw_avg=...))
    metrics_file = os.path.join(eval_dir, sub, "average_metrics.txt")
    if os.path.isfile(metrics_file):
        with open(metrics_file) as f:
            for line in f:
                m = re.match(r"m_(\w+)\s*=\s*([0-9.eE+-]+)", line.strip())
                if m:
                    scores[m.group(1)] = float(m.group(2))
    # Parse average_unified.txt  (format: unified_score = 0.639004)
    unified_file = os.path.join(eval_dir, sub, "average_unified.txt")
    if os.path.isfile(unified_file):
        with open(unified_file) as f:
            for line in f:
                m1 = re.match(r"unified_score\s*=\s*([0-9.eE+-]+)", line.strip())
                if m1:
                    scores["unified"] = float(m1.group(1))
                m2 = re.match(r"unified_noMJE\s*=\s*([0-9.eE+-]+)", line.strip())
                if m2:
                    scores["unified_noMJE"] = float(m2.group(1))
    return scores


def replay_original(hdf5, task_name, demo_idx, out_dir, log, attempt):
    """Replay original demo once. Returns True if task_success=True."""
    tmp_dir = os.path.join(out_dir, f"_tmp_orig_d{demo_idx}_a{attempt}")
    os.makedirs(tmp_dir, exist_ok=True)
    
    video_path = os.path.join(out_dir, "video_original",
                              f"demo_{demo_idx:02d}_replay_joint.mp4")
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    
    cmd = [
        PYTHON, "A_libero_joint_replay.py",
        "--hdf5", hdf5,
        "--suite", "libero_10",
        "--demo_idx", str(demo_idx),
        "--control_freq", "20",
        "--speed", "1.0",
        "--out_video", video_path,
        "--out_success_dir", tmp_dir,
        "--no_save_views",
        "--no_collect_obs",
    ]
    
    log.write(f"\n  [Orig d{demo_idx} attempt {attempt}] Replaying original...\n")
    log.flush()
    p = subprocess.run(cmd, cwd=SCRIPTS_DIR, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log.write(f"  [Orig d{demo_idx} attempt {attempt}] Exit code {p.returncode}\n")
        return False
    
    success_file = os.path.join(tmp_dir, f"success_demo_{demo_idx}.txt")
    result = _check_success(success_file)
    log.write(f"  [Orig d{demo_idx} attempt {attempt}] success={result}\n")
    return result is True


def preprocess_humanize(hdf5, demo_idx, hum_dir, log):
    """Run preprocessor v3 + projector v18. Returns True on success."""
    cmd = [
        PYTHON, "A_preprocess_human_demo_3.py",
        "--hdf5", hdf5,
        "--suite", "libero_10",
        "--demo_idx", str(demo_idx),
        "--projector", "18",
        "--out_dir", hum_dir,
        "--out_name", "humanized",
    ] + UNIFIED_ARGS
    
    log.write(f"\n{'='*60}\n  PREPROCESS demo_{demo_idx}\n{'='*60}\n")
    log.flush()
    p = subprocess.run(cmd, cwd=SCRIPTS_DIR, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log.write(f"  [PREPROCESS] FAILED rc={p.returncode}\n")
        return False
    log.write(f"  [PREPROCESS] OK\n")
    return True


def replay_humanized(hdf5, demo_idx, task_root, hum_dir, log, attempt):
    """Replay humanized demo once (humanized + original). Returns (hum_pass, demo_pass)."""
    cmd = [
        PYTHON, "A_run_pipeline.py",
        "--hdf5", hdf5,
        "--suite", "libero_10",
        "--demo_idx", str(demo_idx),
        "--projector", "18",
        "--root_dir", task_root,
        "--steps", "replay",
        "--replay_mode", "both",
        "--no_save_views",
        "--kp_overshoot", str(REPLAY_KP),
    ]
    
    log.write(f"\n  [Hum d{demo_idx} attempt {attempt}] Replaying humanized+original...\n")
    log.flush()
    p = subprocess.run(cmd, cwd=SCRIPTS_DIR, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log.write(f"  [Hum d{demo_idx} attempt {attempt}] PIPELINE EXIT {p.returncode}\n")
        return False, False
    
    success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
    hum_pass = _check_success(success_file, "task_success") or False
    demo_pass = _check_success(success_file, "demo_replay_success") or False
    log.write(f"  [Hum d{demo_idx} attempt {attempt}] hum={hum_pass} demo={demo_pass}\n")
    return hum_pass, demo_pass


def run_eval(hdf5, demo_idx, task_root, hum_dir, log):
    """Run evaluation to get all human-likeness scores."""
    humanized_npz = os.path.join(hum_dir, "humanized.npz")
    humanized_sim_npz = os.path.join(hum_dir, "humanized_sim.npz")
    demo_tag = f"demo_{demo_idx:02d}"
    eval_dir = os.path.join(task_root, "eval", demo_tag)
    os.makedirs(eval_dir, exist_ok=True)
    
    cmd = [
        PYTHON, "A_human_likeness_evaluate.py",
        "--npz", humanized_npz,
        "--suite", "libero_10",
        "--control_freq", "20",
        "--out_dir", eval_dir,
    ]
    if os.path.isfile(humanized_sim_npz):
        cmd += ["--sim_npz", humanized_sim_npz]
    
    log.write(f"\n{'='*60}\n  EVAL demo_{demo_idx}\n{'='*60}\n")
    log.flush()
    p = subprocess.run(cmd, cwd=SCRIPTS_DIR, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log.write(f"  [EVAL] FAILED rc={p.returncode}\n")
        return False
    log.write(f"  [EVAL] OK\n")
    return True


def run_task(label, task_name):
    """Full pipeline for one task: find passing demo → humanize → eval."""
    t0 = time.time()
    hdf5 = os.path.join(DATA_DIR, f"{task_name}_demo.hdf5")
    task_root = os.path.join(RESULT_DIR, "libero_10",
                             f"{task_name}_demo_v18")
    log_path = os.path.join(RESULT_DIR, f"{label}_log.txt")
    
    result = {
        "label": label,
        "task_name": task_name,
        "demo_idx": None,
        "orig_pass": False,
        "hum_pass": False,
        "demo_pass": False,
        "hum_attempts": 0,
        "scores_human": {},
        "scores_demo": {},
        "scores_sim": {},
        "time": 0,
        "status": "NO_ORIG_PASS",
    }
    
    with open(log_path, "w") as log:
        log.write(f"{'='*70}\n  TASK: {label} = {task_name}\n{'='*70}\n\n")
        
        # ══ Phase A: Find a demo where original replay succeeds ══
        found_demo = None
        for demo_idx in DEMO_CANDIDATES:
            log.write(f"\n--- Trying demo_{demo_idx} for original replay ---\n")
            for attempt in range(1, REPLAY_RETRIES + 1):
                if replay_original(hdf5, task_name, demo_idx,
                                   task_root, log, attempt):
                    found_demo = demo_idx
                    log.write(f"\n  ✓ Original demo_{demo_idx} PASSED on attempt {attempt}\n")
                    break
            if found_demo is not None:
                break
            log.write(f"\n  ✗ Original demo_{demo_idx} FAILED all {REPLAY_RETRIES} attempts\n")
        
        if found_demo is None:
            log.write(f"\n[RESULT] No demo succeeded for original replay after "
                      f"{len(DEMO_CANDIDATES)} demos × {REPLAY_RETRIES} attempts.\n")
            result["status"] = "NO_ORIG_PASS"
            result["time"] = time.time() - t0
            return result
        
        result["demo_idx"] = found_demo
        result["orig_pass"] = True
        
        # ══ Phase B: Humanize & replay ══
        # Try the found demo first, then try other demos if needed
        demos_to_try = [found_demo] + [d for d in DEMO_CANDIDATES if d != found_demo]
        
        for demo_idx in demos_to_try:
            demo_tag = f"demo_{demo_idx:02d}"
            hum_dir = os.path.join(task_root, "humanized_demo", demo_tag)
            os.makedirs(hum_dir, exist_ok=True)
            
            # Preprocess
            if not preprocess_humanize(hdf5, demo_idx, hum_dir, log):
                log.write(f"  Preprocess failed for demo_{demo_idx}, trying next\n")
                continue
            
            # Replay humanized (min HUM_MIN_TRIES, max REPLAY_RETRIES)
            # Once we get a successful hum replay, save the sim npz separately
            # so further attempts don't overwrite a good replay with a failed one.
            best_hum_pass = False
            best_demo_pass = False
            for attempt in range(1, REPLAY_RETRIES + 1):
                hum_p, demo_p = replay_humanized(
                    hdf5, demo_idx, task_root, hum_dir, log, attempt)
                if hum_p and not best_hum_pass:
                    # First success — preserve the sim npz and success file
                    import shutil
                    sim_npz = os.path.join(hum_dir, "humanized_sim.npz")
                    best_sim = os.path.join(hum_dir, "humanized_sim_best.npz")
                    if os.path.isfile(sim_npz):
                        shutil.copy2(sim_npz, best_sim)
                    success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
                    best_success = os.path.join(hum_dir, f"success_demo_{demo_idx}_best.txt")
                    if os.path.isfile(success_file):
                        shutil.copy2(success_file, best_success)
                if hum_p:
                    best_hum_pass = True
                if demo_p:
                    best_demo_pass = True
                # Continue until min tries met AND we have a humanized pass
                if attempt >= HUM_MIN_TRIES and best_hum_pass:
                    break
            
            # Restore the best sim npz if the last attempt failed
            if best_hum_pass:
                import shutil
                best_sim = os.path.join(hum_dir, "humanized_sim_best.npz")
                sim_npz = os.path.join(hum_dir, "humanized_sim.npz")
                if os.path.isfile(best_sim):
                    shutil.copy2(best_sim, sim_npz)
            
            result["hum_attempts"] = max(result["hum_attempts"], attempt)
            
            if best_hum_pass:
                result["demo_idx"] = demo_idx
                result["hum_pass"] = True
                result["demo_pass"] = best_demo_pass
                
                # ══ Phase C: Evaluate ══
                if run_eval(hdf5, demo_idx, task_root, hum_dir, log):
                    eval_dir = os.path.join(task_root, "eval", demo_tag)
                    result["scores_human"] = _parse_scores(eval_dir, "eval_human")
                    result["scores_demo"] = _parse_scores(eval_dir, "eval_demo")
                    result["scores_sim"] = _parse_scores(eval_dir, "eval_sim")
                
                result["status"] = "BOTH_PASS" if best_demo_pass else "HUM_PASS_ONLY"
                break
            else:
                log.write(f"\n  Humanized demo_{demo_idx} failed all {REPLAY_RETRIES} attempts.\n")
                # If this was the found_demo (orig passed), note it
                if demo_idx == found_demo:
                    log.write(f"  (Original passed but humanized didn't for demo_{demo_idx})\n")
        
        if not result["hum_pass"]:
            result["status"] = "HUM_FAIL"
            # Still save eval from last attempt
            demo_idx = found_demo
            demo_tag = f"demo_{demo_idx:02d}"
            hum_dir = os.path.join(task_root, "humanized_demo", demo_tag)
            humanized_npz = os.path.join(hum_dir, "humanized.npz")
            if os.path.isfile(humanized_npz):
                eval_dir = os.path.join(task_root, "eval", demo_tag)
                if run_eval(hdf5, demo_idx, task_root, hum_dir, log):
                    result["scores_human"] = _parse_scores(eval_dir, "eval_human")
                    result["scores_demo"] = _parse_scores(eval_dir, "eval_demo")
    
    result["time"] = time.time() - t0
    return result


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    
    print(f"[Test] Results → {RESULT_DIR}")
    print(f"[Test] Tasks: {list(ALL_TASKS.keys())} ({len(ALL_TASKS)} total)")
    print(f"[Test] Demo candidates: {DEMO_CANDIDATES}")
    print(f"[Test] Replay retries: {REPLAY_RETRIES}")
    print(f"[Test] Running {len(ALL_TASKS)} tasks in parallel ...\n")
    t_start = time.time()
    
    # Run all tasks in parallel
    all_results = {}
    with ProcessPoolExecutor(max_workers=5) as executor:
        futures = {}
        for label, task_name in ALL_TASKS.items():
            f = executor.submit(run_task, label, task_name)
            futures[f] = label
        
        for future in as_completed(futures):
            label = futures[future]
            try:
                r = future.result()
                all_results[label] = r
                dt = r.get("time", 0)
                status = r["status"]
                demo_idx = r.get("demo_idx", "?")
                print(f"  [{label:5s}] {status:15s}  demo={demo_idx}  "
                      f"hum={r['hum_pass']}  ({dt:.0f}s)")
            except Exception as e:
                print(f"  [{label:5s}] EXCEPTION: {e}")
                all_results[label] = {"label": label, "status": "ERROR", "error": str(e)}
    
    total = time.time() - t_start
    print(f"\nTotal wall time: {total:.0f}s\n")
    
    # ══════════════════════════════════════════════════════════
    #  Print comprehensive summary
    # ══════════════════════════════════════════════════════════
    METRICS = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "unified", "unified_noMJE"]
    
    print("=" * 120)
    print("  COMPREHENSIVE RESULTS — ALL 10 libero_10 TASKS")
    print("  Unified params: w_ori=5.0, approach_ori_boost=5.0, w_temporal=12.0")
    print("=" * 120)
    
    # Header
    hdr = f"{'Task':5s} {'Status':15s} {'Demo':4s} {'Hum':4s} {'Orig':4s}"
    for m in METRICS:
        hdr += f" | {m+'(h)':>10s} {m+'(d)':>10s} {'Δ':>7s}"
    print(hdr)
    print("-" * len(hdr))
    
    for label in sorted(ALL_TASKS.keys()):
        r = all_results.get(label, {})
        status = r.get("status", "?")
        demo = str(r.get("demo_idx", "?"))
        hum = "PASS" if r.get("hum_pass") else "FAIL"
        orig = "PASS" if r.get("orig_pass") else "FAIL"
        
        row = f"{label:5s} {status:15s} {demo:>4s} {hum:4s} {orig:4s}"
        
        sh = r.get("scores_human", {})
        sd = r.get("scores_demo", {})
        
        for m in METRICS:
            vh = sh.get(m, None)
            vd = sd.get(m, None)
            if vh is not None:
                s_h = f"{vh:.4f}"
            else:
                s_h = "   -   "
            if vd is not None:
                s_d = f"{vd:.4f}"
            else:
                s_d = "   -   "
            if vh is not None and vd is not None:
                delta = vh - vd
                s_delta = f"{delta:+.4f}"
            else:
                s_delta = "   -  "
            row += f" | {s_h:>10s} {s_d:>10s} {s_delta:>7s}"
        
        print(row)
    
    print()
    
    # Sim scores comparison
    print("\n  SIM REPLAY SCORES (humanized_sim vs demo)")
    print("-" * 100)
    hdr2 = f"{'Task':5s} {'Demo':4s}"
    for m in METRICS:
        hdr2 += f" | {m+'(s)':>10s} {m+'(d)':>10s} {'Δ':>7s}"
    print(hdr2)
    print("-" * len(hdr2))
    
    for label in sorted(ALL_TASKS.keys()):
        r = all_results.get(label, {})
        demo = str(r.get("demo_idx", "?"))
        ss = r.get("scores_sim", {})
        sd = r.get("scores_demo", {})
        
        row = f"{label:5s} {demo:>4s}"
        for m in METRICS:
            vs = ss.get(m, None)
            vd = sd.get(m, None)
            s_s = f"{vs:.4f}" if vs is not None else "   -   "
            s_d = f"{vd:.4f}" if vd is not None else "   -   "
            s_delta = f"{vs-vd:+.4f}" if vs is not None and vd is not None else "   -  "
            row += f" | {s_s:>10s} {s_d:>10s} {s_delta:>7s}"
        print(row)
    
    print()
    
    # ── Save summary to file ──
    summary_path = os.path.join(RESULT_DIR, "SUMMARY.txt")
    with open(summary_path, "w") as sf:
        sf.write("LIBERO-10 ALL TASKS — Preprocessor v3 + Projector v18\n")
        sf.write(f"Unified params: w_ori=5, boost=5, w_temporal=12, Kp={REPLAY_KP}\n")
        sf.write(f"Total wall time: {total:.0f}s\n")
        sf.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        sf.write(f"{'Task':5s} {'Status':15s} {'Demo':4s} {'Hum':4s} {'Orig':4s}")
        for m in METRICS:
            sf.write(f" | {m}(h)  {m}(d)  Δ")
        sf.write("\n" + "-"*200 + "\n")
        
        for label in sorted(ALL_TASKS.keys()):
            r = all_results.get(label, {})
            status = r.get("status", "?")
            demo = str(r.get("demo_idx", "?"))
            hum = "PASS" if r.get("hum_pass") else "FAIL"
            orig = "PASS" if r.get("orig_pass") else "FAIL"
            sf.write(f"{label:5s} {status:15s} {demo:>4s} {hum:4s} {orig:4s}")
            
            sh = r.get("scores_human", {})
            sd = r.get("scores_demo", {})
            for m in METRICS:
                vh = sh.get(m)
                vd = sd.get(m)
                s_h = f"{vh:.4f}" if vh is not None else "-"
                s_d = f"{vd:.4f}" if vd is not None else "-"
                s_delta = f"{vh-vd:+.4f}" if vh is not None and vd is not None else "-"
                sf.write(f" | {s_h} {s_d} {s_delta}")
            sf.write("\n")
        
        # Sim scores
        sf.write("\n\nSIM REPLAY SCORES\n" + "-"*200 + "\n")
        for label in sorted(ALL_TASKS.keys()):
            r = all_results.get(label, {})
            demo = str(r.get("demo_idx", "?"))
            ss = r.get("scores_sim", {})
            sd = r.get("scores_demo", {})
            sf.write(f"{label:5s} d{demo}")
            for m in METRICS:
                vs = ss.get(m)
                vd = sd.get(m)
                s_s = f"{vs:.4f}" if vs is not None else "-"
                s_d = f"{vd:.4f}" if vd is not None else "-"
                s_delta = f"{vs-vd:+.4f}" if vs is not None and vd is not None else "-"
                sf.write(f" | {s_s} {s_d} {s_delta}")
            sf.write("\n")
        
        # Parameters
        sf.write("\n\nUNIFIED PARAMETERS\n" + "-"*60 + "\n")
        sf.write("w_ori = 5.0\n")
        sf.write("approach_ori_boost = 5.0\n")
        sf.write("w_temporal = 12.0\n")
        sf.write("approach_elbow_damp = 0.8\n")
        sf.write("blend_deadzone = 0.15\n")
        sf.write("speed_thresh_frac = 0.25\n")
        sf.write("gripper_lead = 10\n")
        sf.write("gripper_lag = 5\n")
        sf.write("tail_fraction = 0.05\n")
        sf.write("tail_blend_max = 0.7\n")
        sf.write("transition_margin = 0 (Phase 1.5 disabled)\n")
        sf.write("proj_max_delta_deg = 0 (no box constraint)\n")
        sf.write("max_delta_deg = 0 (no Phase 3 capping)\n")
        sf.write("skip_ema = True\n")
        sf.write("ori_weight = 1.0 (postprocess IK)\n")
        sf.write("ori_weight_antijerk = 0.5\n")
        sf.write("Kp_overshoot = 2.5\n")
        sf.write("projector = v18 (Hermite smoothstep)\n")
        sf.write("preprocessor = v3 (approach-aware)\n")
    
    print(f"Summary saved to: {summary_path}")
    
    # ── Copy best videos ──
    best_video_dir = os.path.join(RESULT_DIR, "best_videos")
    os.makedirs(best_video_dir, exist_ok=True)
    
    import shutil
    for label in sorted(ALL_TASKS.keys()):
        r = all_results.get(label, {})
        task_name = ALL_TASKS[label]
        demo_idx = r.get("demo_idx")
        if demo_idx is None:
            continue
        task_root = os.path.join(RESULT_DIR, "libero_10",
                                 f"{task_name}_demo_v18")
        demo_tag = f"demo_{demo_idx:02d}"
        
        # Humanized video
        hum_video = os.path.join(task_root, "video", f"{demo_tag}_replay_joint.mp4")
        if os.path.isfile(hum_video):
            dst = os.path.join(best_video_dir, f"{label}_d{demo_idx}_humanized.mp4")
            shutil.copy2(hum_video, dst)
        
        # Original video
        orig_video = os.path.join(task_root, "video_original", f"{demo_tag}_replay_joint.mp4")
        if os.path.isfile(orig_video):
            dst = os.path.join(best_video_dir, f"{label}_d{demo_idx}_original.mp4")
            shutil.copy2(orig_video, dst)
    
    n_vids = len([f for f in os.listdir(best_video_dir) if f.endswith('.mp4')])
    print(f"Best videos ({n_vids} files) → {best_video_dir}/")
    print()


if __name__ == "__main__":
    main()
