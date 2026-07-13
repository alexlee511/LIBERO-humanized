#!/usr/bin/env python3
"""
A_cycle_test_orig.py
====================
Monte Carlo cycle test for original demo replay success rates.

For each of 10 cycles:
  - Replay all 500 original demos (10 tasks × 50 demos)
  - Up to 5 retries per demo
  - 50 parallel workers
  - Record success/fail only (no saved files)

Then compute average success rate per task and overall,
and combined score with human-likeness metrics.

Usage:
    python A_cycle_test_orig.py [--cycles 10] [--max_retries 5] [--parallel 50]
"""

import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

TASK_MAP = {
    "KS3":  "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KS4":  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6":  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KS8":  "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LR1":  "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LR2a": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LR2b": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LR5":  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LR6":  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "SS1":  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
}
ALL_TASKS = ["KS3", "KS4", "KS6", "KS8", "LR1", "LR2a", "LR2b", "LR5", "LR6", "SS1"]
DATASET_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", "libero_10")
TMP_DIR = os.path.join(SCRIPTS_DIR, "result", "tmp", "cycle_test")
RESULT_DIR = os.path.join(SCRIPTS_DIR, "result")
ORIG_JSON = os.path.join(SCRIPTS_DIR, "result", "v12_test", "orig_eval_results.json")


def hdf5_path(task_short):
    return os.path.join(DATASET_DIR, f"{TASK_MAP[task_short]}_demo.hdf5")


def check_success(filepath):
    if not os.path.isfile(filepath):
        return False
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return False


def replay_demo(task_short, demo_idx, max_retries, cycle_id):
    """Replay one original demo up to max_retries times. Returns success bool."""
    tag = f"c{cycle_id}_{task_short}_d{demo_idx}"
    tmp = os.path.join(TMP_DIR, tag)

    for attempt in range(1, max_retries + 1):
        # Clean tmp for this attempt
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp, exist_ok=True)

        cmd = [
            PYTHON, "A_libero_joint_replay.py",
            "--hdf5", hdf5_path(task_short),
            "--suite", "libero_10",
            "--demo_idx", str(demo_idx),
            "--control_freq", "20",
            "--speed", "1.0",
            "--out_success_dir", tmp,
            "--no_save_views",
            "--no_collect_obs",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                           cwd=SCRIPTS_DIR)
        except subprocess.TimeoutExpired:
            continue

        sf = os.path.join(tmp, f"success_demo_{demo_idx}.txt")
        if check_success(sf):
            # Clean up
            shutil.rmtree(tmp, ignore_errors=True)
            return True

    # All attempts failed
    shutil.rmtree(tmp, ignore_errors=True)
    return False


def run_one_cycle(cycle_id, max_retries, parallel):
    """Run one full cycle of 500 demos. Returns dict of {(task, demo): bool}."""
    results = {}
    demos = [(t, d) for t in ALL_TASKS for d in range(50)]

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futs = {}
        for t, d in demos:
            fut = pool.submit(replay_demo, t, d, max_retries, cycle_id)
            futs[fut] = (t, d)

        done = 0
        for fut in as_completed(futs):
            t, d = futs[fut]
            try:
                results[(t, d)] = fut.result()
            except Exception as e:
                print(f"  [ERROR] {t}_d{d}: {e}", flush=True)
                results[(t, d)] = False
            done += 1
            if done % 50 == 0:
                n_ok = sum(1 for v in results.values() if v)
                print(f"  Cycle {cycle_id}: {done}/500 done, {n_ok} success so far",
                      flush=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--max_retries", type=int, default=5)
    ap.add_argument("--parallel", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"Cycle test: {args.cycles} cycles, {args.max_retries} retries, "
          f"{args.parallel} parallel")
    print(f"{'='*70}")

    # Store per-cycle results
    all_cycles = []  # list of dicts {(task, demo): bool}

    for c in range(1, args.cycles + 1):
        t0 = time.time()
        print(f"\n--- Cycle {c}/{args.cycles} ---", flush=True)
        results = run_one_cycle(c, args.max_retries, args.parallel)
        dt = time.time() - t0

        n_ok = sum(1 for v in results.values() if v)
        print(f"  Cycle {c} done: {n_ok}/500 ({100*n_ok/500:.1f}%) in {dt:.0f}s",
              flush=True)

        # Per-task summary for this cycle
        for t in ALL_TASKS:
            ok = sum(1 for (tk, d), v in results.items() if tk == t and v)
            print(f"    {t:5s}: {ok}/50", flush=True)

        all_cycles.append(results)

        # Save intermediate results after each cycle
        cycle_data = {
            "cycle": c,
            "results": {f"{t}_d{d}": v for (t, d), v in results.items()},
            "total_success": n_ok,
            "elapsed_s": dt,
        }
        intermediate_path = os.path.join(RESULT_DIR, "tmp", f"cycle_{c}.json")
        with open(intermediate_path, "w") as f:
            json.dump(cycle_data, f, indent=2)

    # ═══ Compute averages ═══
    print(f"\n{'='*70}")
    print("RESULTS ACROSS ALL CYCLES")
    print(f"{'='*70}")

    # Per-task: average success rate across cycles
    task_rates = {}
    for t in ALL_TASKS:
        per_cycle = []
        for cycle_results in all_cycles:
            ok = sum(1 for (tk, d), v in cycle_results.items() if tk == t and v)
            per_cycle.append(ok / 50.0)
        task_rates[t] = {
            "mean": float(np.mean(per_cycle)),
            "std": float(np.std(per_cycle)),
            "per_cycle": [float(x) for x in per_cycle],
            "per_cycle_count": [int(x * 50) for x in per_cycle],
        }

    overall_rates = []
    for cycle_results in all_cycles:
        n_ok = sum(1 for v in cycle_results.values() if v)
        overall_rates.append(n_ok / 500.0)

    overall_mean = float(np.mean(overall_rates))
    overall_std = float(np.std(overall_rates))

    # Print table
    print(f"\n{'Task':6s}  {'Mean SR':>8s}  {'Std':>6s}  Per-cycle counts")
    print("-" * 70)
    for t in ALL_TASKS:
        r = task_rates[t]
        counts = " ".join(f"{c:2d}" for c in r["per_cycle_count"])
        print(f"{t:6s}  {r['mean']:>7.1%}  {r['std']:>5.1%}  [{counts}]")
    print("-" * 70)
    counts = " ".join(f"{int(x*500):3d}" for x in overall_rates)
    print(f"{'TOTAL':6s}  {overall_mean:>7.1%}  {overall_std:>5.1%}  [{counts}]")

    # ═══ Combined score with HL metrics ═══
    print(f"\n{'='*70}")
    print("COMBINED SCORE (avg cycle SR × HL metrics)")
    print(f"{'='*70}")

    # Load HL metrics from orig
    if os.path.isfile(ORIG_JSON):
        with open(ORIG_JSON) as f:
            orig_data = json.load(f)

        # Compute average HL metrics from ALL demos that have metrics
        uni_vals = []
        noMJE_vals = []
        for e in orig_data:
            if "metrics_sim" in e and e["metrics_sim"]:
                u = e["metrics_sim"].get("unified_score")
                n = e["metrics_sim"].get("unified_noMJE")
                if u is not None:
                    uni_vals.append(u)
                if n is not None:
                    noMJE_vals.append(n)

        uni_avg = float(np.mean(uni_vals)) if uni_vals else 0.0
        noMJE_avg = float(np.mean(noMJE_vals)) if noMJE_vals else 0.0

        sxu = overall_mean * uni_avg
        sxn = overall_mean * noMJE_avg

        print(f"  Average cycle SR: {overall_mean:.4f} ± {overall_std:.4f}")
        print(f"  HL unified_score: {uni_avg:.4f} (from {len(uni_vals)} demos)")
        print(f"  HL unified_noMJE: {noMJE_avg:.4f}")
        print(f"  SxU = {overall_mean:.4f} × {uni_avg:.4f} = {sxu:.4f}")
        print(f"  SxN = {overall_mean:.4f} × {noMJE_avg:.4f} = {sxn:.4f}")

        # Per-task combined
        print(f"\n  Per-task combined:")
        print(f"  {'Task':6s}  {'SR':>7s}  {'UNI':>7s}  {'SxU':>7s}")
        print(f"  {'-'*35}")
        for t in ALL_TASKS:
            sr = task_rates[t]["mean"]
            t_uni = []
            for e in orig_data:
                if e["task"] == t and "metrics_sim" in e and e["metrics_sim"]:
                    u = e["metrics_sim"].get("unified_score")
                    if u is not None:
                        t_uni.append(u)
            t_uni_avg = float(np.mean(t_uni)) if t_uni else 0.0
            t_sxu = sr * t_uni_avg
            print(f"  {t:6s}  {sr:>6.1%}  {t_uni_avg:>7.4f}  {t_sxu:>7.4f}")
    else:
        print(f"  [WARN] No HL metrics file: {ORIG_JSON}")

    # ═══ Save final report ═══
    report = {
        "config": {
            "cycles": args.cycles,
            "max_retries": args.max_retries,
            "parallel": args.parallel,
        },
        "overall": {
            "mean_sr": overall_mean,
            "std_sr": overall_std,
            "per_cycle_sr": overall_rates,
        },
        "per_task": task_rates,
    }
    report_path = os.path.join(RESULT_DIR, "cycle_test_orig_results.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Saved: {report_path}")

    # Clean up tmp
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("\nDone!")


if __name__ == "__main__":
    main()
