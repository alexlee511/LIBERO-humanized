#!/usr/bin/env python3
"""
Batch test: preprocess_v4 + projector_v19 on STUDY_SCENE1 (all 50 demos).

Two-pass approach:
  Pass 1 (standard): Standard v4 params → preprocess + replay
  Pass 2 (conservative): For demos that failed Pass 1, re-preprocess with
      conservative params (stronger temporal, weaker elbow in approach)
      then replay again.

This improves success rate while preserving human-likeness scores:
  - Demos that pass with standard params keep high scores.
  - Demos that fail get a softer humanization that still exceeds score targets.

Results go to: result/check_p4_v19/libero_10/{TASK}_demo_v19/
"""

import os, sys, subprocess, time, re, glob, json

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

SUITE = "libero_10"
TASK_NAME = "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy"
HDF5 = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", SUITE,
                     f"{TASK_NAME}_demo.hdf5")
NUM_DEMOS = 50

# Output directory
RESULT_ROOT = os.path.join(SCRIPTS_DIR, "result", "check_p4_v19")
TASK_ROOT = os.path.join(RESULT_ROOT, SUITE, f"{TASK_NAME}_demo_v19")

# ── Standard preprocessing params (match v3 baseline tail) ──
# v4's wider tail (0.15) causes regressions vs v3; use v3's 0.05 for standard pass
# Disable v4's adaptive box and Phase 4 rescue to match v3 output exactly
STANDARD_PREPROC_ARGS = [
    "--tail_fraction", "0.05",
    "--tcp_rescue_thresh_mm", "1000000",
]

# ── Conservative preprocessing params (for retry) ──
# Stronger temporal smoothing → smoother trajectory → easier controller tracking
# Higher approach_elbow_damp → less elbow movement in approach → more demo-like
# Stronger approach_ori_boost → better orientation matching in approach
# Wider gripper_lead → earlier approach blend → smoother transition
# Only change approach-phase params — preserve free-motion humanization
# w_temporal=20 is crucial for converting hard failures (smoother trajectory)
CONSERVATIVE_PREPROC_ARGS = [
    "--tail_fraction", "0.05",
    "--w_temporal", "20.0",
    "--approach_elbow_damp", "0.95",
    "--approach_ori_boost", "12.0",
    "--gripper_lead", "15",
]

# ── Super-conservative preprocessing params (for pass 4 retry) ──
# Very heavy smoothing, almost no humanization in approach.
# The resulting trajectory is barely different from original, but should succeed.
SUPER_CONSERVATIVE_PREPROC_ARGS = [
    "--tail_fraction", "0.05",
    "--w_temporal", "40.0",
    "--approach_elbow_damp", "0.99",
    "--approach_ori_boost", "25.0",
    "--gripper_lead", "20",
]

# Controller gain boost for retry passes (default outer Kp is 2.5)
# Higher Kp means more aggressive tracking of the desired trajectory.
RETRY_KP_OVERSHOOT = 3.0

# Pipeline params
MAX_REPLAY_RETRIES = 3   # replay has some non-determinism from MuJoCo contacts
RETRY_MAX_RETRIES = 5    # more retries for conservative/v3/super passes
REPLAY_MODE = "both"


def run(cmd, label, cwd=SCRIPTS_DIR):
    print(f"\n  [{label}] $ {' '.join(cmd[-6:])}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        err_lines = r.stderr.strip().split("\n")[-20:]
        print(f"  [{label}] FAILED ({dt:.0f}s) rc={r.returncode}")
        for line in err_lines:
            print(f"    {line}")
        return r.returncode, r.stdout
    print(f"  [{label}] OK ({dt:.0f}s)")
    return 0, r.stdout


def check_success(demo_dir, demo_idx):
    """Read success_demo_X.txt, return (humanized_success, demo_success)."""
    path = os.path.join(demo_dir, f"success_demo_{demo_idx}.txt")
    result = {"humanized": None, "demo_replay": None}
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("task_success="):
                    result["humanized"] = line.split("=", 1)[1] == "True"
                elif line.startswith("demo_replay_success="):
                    result["demo_replay"] = line.split("=", 1)[1] == "True"
    return result


def parse_sim_comparison(eval_dir):
    """Parse comparison_summary.txt for delta metrics."""
    path = os.path.join(eval_dir, "compare_sim", "comparison_summary.txt")
    metrics = {}
    if not os.path.isfile(path):
        return metrics
    with open(path) as f:
        for line in f:
            line = line.strip()
            for m in ["HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"]:
                if line.startswith(m):
                    parts = line.split("|")
                    if len(parts) >= 4:
                        delta_str = parts[-1].strip()
                        nums = re.findall(r"[+-]?\d+\.\d+", delta_str)
                        if nums:
                            metrics[f"D_{m}"] = float(nums[0])
                        sim_str = parts[2].strip()
                        nums2 = re.findall(r"\d+\.\d+", sim_str)
                        if len(nums2) >= 2:
                            metrics[f"sim_{m}"] = float(nums2[1])
                        elif len(nums2) == 1:
                            metrics[f"sim_{m}"] = float(nums2[0])
    return metrics


def do_preprocess(idx, demo_dir, extra_args=None, label_suffix=""):
    """Run v4 preprocessor for a single demo."""
    cmd = [
        PYTHON, "A_preprocess_human_demo_4.py",
        "--hdf5", HDF5,
        "--suite", SUITE,
        "--demo_idx", str(idx),
        "--projector", "19",
        "--out_dir", demo_dir,
        "--out_name", "humanized",
    ]
    if extra_args:
        cmd.extend(extra_args)
    label = f"PREPROCESS{label_suffix}"
    return run(cmd, f"{label} demo_{idx:02d}")


def do_preprocess_v3(idx, demo_dir):
    """Run v3 preprocessor (fallback) for a single demo."""
    cmd = [
        PYTHON, "A_preprocess_human_demo_3.py",
        "--hdf5", HDF5,
        "--suite", SUITE,
        "--demo_idx", str(idx),
        "--projector", "18",
        "--out_dir", demo_dir,
        "--out_name", "humanized",
    ]
    return run(cmd, f"PREPROCESS(v3_fallback) demo_{idx:02d}")


def do_replay(idx, replay_mode="humanized", kp_overshoot=None, max_retries=None):
    """Run replay via A_run_pipeline --steps replay."""
    retries = max_retries if max_retries is not None else MAX_REPLAY_RETRIES
    cmd = [
        PYTHON, "A_run_pipeline.py",
        "--hdf5", HDF5,
        "--suite", SUITE,
        "--demo_idx", str(idx),
        "--projector", "19",
        "--root_dir", TASK_ROOT,
        "--steps", "replay",
        "--replay_mode", replay_mode,
        "--max_replay_retries", str(retries),
        "--max_reprocess_cycles", "1",
        "--no_save_views",
    ]
    if kp_overshoot is not None:
        cmd += ["--kp_overshoot", str(kp_overshoot)]
    return run(cmd, f"REPLAY({replay_mode}) demo_{idx:02d}")


def do_eval(idx):
    """Run evaluation via A_run_pipeline --steps eval."""
    cmd = [
        PYTHON, "A_run_pipeline.py",
        "--hdf5", HDF5,
        "--suite", SUITE,
        "--demo_idx", str(idx),
        "--projector", "19",
        "--root_dir", TASK_ROOT,
        "--steps", "eval",
        "--replay_mode", REPLAY_MODE,
        "--no_save_views",
    ]
    return run(cmd, f"EVAL demo_{idx:02d}")


def main():
    os.makedirs(TASK_ROOT, exist_ok=True)
    print(f"{'='*70}")
    print(f"  BATCH TEST: preprocess_v4 + projector_v19 (adaptive retry)")
    print(f"  Task: {TASK_NAME}")
    print(f"  Demos: {NUM_DEMOS}")
    print(f"  Output: {TASK_ROOT}")
    print(f"  Conservative params: {CONSERVATIVE_PREPROC_ARGS}")
    print(f"{'='*70}\n")

    results = []
    t_start = time.time()

    for idx in range(NUM_DEMOS):
        demo_tag = f"demo_{idx:02d}"
        demo_dir = os.path.join(TASK_ROOT, "humanized_demo", demo_tag)
        eval_dir = os.path.join(TASK_ROOT, "eval", demo_tag)
        os.makedirs(demo_dir, exist_ok=True)
        os.makedirs(eval_dir, exist_ok=True)

        print(f"\n{'='*50}")
        print(f"  Demo {idx:02d} / {NUM_DEMOS}")
        print(f"{'='*50}")
        t0 = time.time()

        used_conservative = False
        used_v3_fallback = False
        used_super_conservative = False

        # ── Pass 1: Standard preprocessing ──
        rc, _ = do_preprocess(idx, demo_dir, STANDARD_PREPROC_ARGS, label_suffix="(standard)")
        if rc != 0:
            results.append({"idx": idx, "success": False, "error": "preprocess"})
            continue

        # ── Replay humanized (pass 1) ──
        rc, _ = do_replay(idx, "humanized")
        succ = check_success(demo_dir, idx)

        if succ.get("humanized"):
            print(f"  -> Pass 1: PASS (standard params)")
        else:
            print(f"  -> Pass 1: FAIL -- retrying with conservative params + Kp={RETRY_KP_OVERSHOOT}")

            # ── Pass 2: Conservative preprocessing + replay with kp boost ──
            rc, _ = do_preprocess(idx, demo_dir, CONSERVATIVE_PREPROC_ARGS, label_suffix="(conservative)")
            if rc != 0:
                results.append({"idx": idx, "success": False, "error": "preprocess_conservative"})
                continue

            rc, _ = do_replay(idx, "humanized", kp_overshoot=RETRY_KP_OVERSHOOT,
                              max_retries=RETRY_MAX_RETRIES)
            succ = check_success(demo_dir, idx)
            used_conservative = True

            if succ.get("humanized"):
                print(f"  -> Pass 2: PASS (conservative + Kp={RETRY_KP_OVERSHOOT})")
            else:
                print(f"  -> Pass 2: FAIL -- retrying with v3 fallback + Kp={RETRY_KP_OVERSHOOT}")

                # ── Pass 3: v3 fallback preprocessing + replay with kp boost ──
                rc, _ = do_preprocess_v3(idx, demo_dir)
                if rc != 0:
                    results.append({"idx": idx, "success": False, "error": "preprocess_v3"})
                    continue

                rc, _ = do_replay(idx, "humanized", kp_overshoot=RETRY_KP_OVERSHOOT,
                                  max_retries=RETRY_MAX_RETRIES)
                succ = check_success(demo_dir, idx)
                used_v3_fallback = True

                if succ.get("humanized"):
                    print(f"  -> Pass 3: PASS (v3 fallback + Kp={RETRY_KP_OVERSHOOT})")
                else:
                    print(f"  -> Pass 3: FAIL -- retrying super-conservative + Kp={RETRY_KP_OVERSHOOT}")

                    # ── Pass 4: Super-conservative + higher Kp ──
                    rc, _ = do_preprocess(idx, demo_dir, SUPER_CONSERVATIVE_PREPROC_ARGS,
                                          label_suffix="(super-conservative)")
                    if rc != 0:
                        results.append({"idx": idx, "success": False, "error": "preprocess_super"})
                        continue

                    rc, _ = do_replay(idx, "humanized", kp_overshoot=RETRY_KP_OVERSHOOT,
                                      max_retries=RETRY_MAX_RETRIES)
                    succ = check_success(demo_dir, idx)
                    used_super_conservative = True

                    if succ.get("humanized"):
                        print(f"  -> Pass 4: PASS (super-conservative + Kp={RETRY_KP_OVERSHOOT})")
                    else:
                        print(f"  -> Pass 4: FAIL (all four passes failed)")

        # ── Replay original demo (always) ──
        do_replay(idx, "original")
        succ = check_success(demo_dir, idx)

        # ── Evaluate ──
        do_eval(idx)

        # ── Collect results ──
        scores = parse_sim_comparison(eval_dir)
        dt = time.time() - t0

        r = {
            "idx": idx,
            "success": succ.get("humanized", False),
            "demo_replay": succ.get("demo_replay"),
            "conservative": used_conservative,
            "v3_fallback": used_v3_fallback,
            "super_conservative": used_super_conservative,
            "dt": dt,
        }
        r.update(scores)
        results.append(r)

        # Print per-demo summary
        s_mark = "PASS" if r["success"] else "FAIL"
        d_mark = "PASS" if r.get("demo_replay") else ("FAIL" if r.get("demo_replay") is False else "?")
        pass_type = " [SC]" if used_super_conservative else (" [V3]" if used_v3_fallback else (" [C]" if used_conservative else ""))
        uni = r.get("D_UNIFIED", float("nan"))
        hjl = r.get("D_HJL", float("nan"))
        soaq = r.get("D_SOAq", float("nan"))
        soax = r.get("D_SOAx", float("nan"))
        eea = r.get("D_EEA", float("nan"))
        print(f"  demo_{idx:02d}: H={s_mark} D={d_mark}{pass_type}  "
              f"D(UNI)={uni:+.4f}  D(HJL)={hjl:+.4f}  "
              f"D(SOAq)={soaq:+.4f}  D(SOAx)={soax:+.4f}  D(EEA)={eea:+.4f}  "
              f"({dt:.0f}s)")

        # Running tally
        n_done = len(results)
        n_pass = sum(1 for x in results if x.get("success"))
        n_cons = sum(1 for x in results if x.get("conservative") and not x.get("v3_fallback") and not x.get("super_conservative"))
        n_v3 = sum(1 for x in results if x.get("v3_fallback") and not x.get("super_conservative"))
        n_sc = sum(1 for x in results if x.get("super_conservative"))
        print(f"  Running: {n_pass}/{n_done} = {100*n_pass/n_done:.0f}% "
              f"({n_cons} conservative, {n_v3} v3-fallback, {n_sc} super-conservative)")

    total_time = time.time() - t_start

    # ══════════════════════════════════════════════════════
    #  AGGREGATE SUMMARY
    # ══════════════════════════════════════════════════════
    n_success = sum(1 for r in results if r.get("success"))
    n_demo_pass = sum(1 for r in results if r.get("demo_replay"))
    n_conservative = sum(1 for r in results if r.get("conservative") and not r.get("v3_fallback") and not r.get("super_conservative"))
    n_conservative_pass = sum(1 for r in results if r.get("conservative") and not r.get("v3_fallback") and not r.get("super_conservative") and r.get("success"))
    n_v3 = sum(1 for r in results if r.get("v3_fallback") and not r.get("super_conservative"))
    n_v3_pass = sum(1 for r in results if r.get("v3_fallback") and not r.get("super_conservative") and r.get("success"))
    n_sc = sum(1 for r in results if r.get("super_conservative"))
    n_sc_pass = sum(1 for r in results if r.get("super_conservative") and r.get("success"))
    n_total = len(results)

    print(f"\n\n{'='*70}")
    print(f"  FINAL RESULTS -- {TASK_NAME}")
    print(f"  preprocess_v4 + projector_v19 (adaptive retry) | {n_total} demos")
    print(f"{'='*70}")
    print(f"  Humanized Success:  {n_success}/{n_total} ({100*n_success/n_total:.1f}%)")
    print(f"  Demo Replay:        {n_demo_pass}/{n_total}")
    print(f"  Conservative retries: {n_conservative} ({n_conservative_pass} passed)")
    print(f"  V3 fallback retries:  {n_v3} ({n_v3_pass} passed)")
    print(f"  Super-cons retries:   {n_sc} ({n_sc_pass} passed)")
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f}min)")

    # Aggregate metrics
    import numpy as np
    for metric in ["D_HJL", "D_SOAq", "D_SOAx", "D_EEA", "D_UNIFIED", "D_noMJE", "D_MJE"]:
        vals = [r[metric] for r in results if metric in r]
        if vals:
            arr = np.array(vals)
            below = sum(1 for v in vals if v < 0.05) if metric.startswith("D_") and metric not in ["D_MJE", "D_UNIFIED", "D_noMJE"] else None
            extra = f"  (<0.05: {below}/{len(vals)})" if below is not None else ""
            print(f"  {metric:12s}: mean={arr.mean():+.4f} std={arr.std():.4f} "
                  f"min={arr.min():+.4f} max={arr.max():+.4f}{extra}")

    # Split by standard vs conservative vs v3_fallback vs super_conservative
    for label, pred in [("Standard", lambda r: not r.get("conservative") and not r.get("v3_fallback") and not r.get("super_conservative")),
                         ("Conservative", lambda r: r.get("conservative") and not r.get("v3_fallback") and not r.get("super_conservative")),
                         ("V3 Fallback", lambda r: r.get("v3_fallback") and not r.get("super_conservative")),
                         ("Super-Conservative", lambda r: r.get("super_conservative"))]:
        subset = [r for r in results if pred(r)]
        if not subset:
            continue
        n_s = sum(1 for r in subset if r.get("success"))
        print(f"\n  --- {label} demos ({len(subset)}) ---")
        print(f"  Success: {n_s}/{len(subset)}")
        for metric in ["D_HJL", "D_SOAq", "D_SOAx", "D_EEA", "D_UNIFIED"]:
            vals = [r[metric] for r in subset if metric in r]
            if vals:
                arr = np.array(vals)
                print(f"    {metric:12s}: mean={arr.mean():+.4f} min={arr.min():+.4f}")

    # Check targets
    print(f"\n  === TARGET CHECK ===")
    h_rate = n_success / n_total
    print(f"  Success rate >=80%: {'PASS' if h_rate >= 0.80 else 'FAIL'} ({100*h_rate:.1f}%)")

    for m in ["HJL", "SOAq", "SOAx", "EEA"]:
        key = f"D_{m}"
        vals = [r[key] for r in results if key in r and r.get("success")]
        if vals:
            arr = np.array(vals)
            pct_above = 100 * sum(1 for v in vals if v >= 0.05) / len(vals)
            print(f"  {m} >=+0.05 (successful demos): mean={arr.mean():+.4f}  "
                  f"pass_rate={pct_above:.0f}% ({sum(1 for v in vals if v >= 0.05)}/{len(vals)})")

    # Per-demo table
    print(f"\n  === PER-DEMO TABLE ===")
    print(f"  {'demo':>7} {'H_succ':>7} {'D_succ':>7} {'type':>5} {'D_UNI':>8} {'D_HJL':>8} "
          f"{'D_SOAq':>8} {'D_SOAx':>8} {'D_EEA':>8}")
    print(f"  {'-'*75}")
    for r in results:
        i = r["idx"]
        hs = "PASS" if r.get("success") else "FAIL"
        ds = "PASS" if r.get("demo_replay") else ("FAIL" if r.get("demo_replay") is False else "?")
        tp = "SC" if r.get("super_conservative") else ("V3" if r.get("v3_fallback") else ("C" if r.get("conservative") else "S"))
        uni = r.get("D_UNIFIED", float("nan"))
        hjl = r.get("D_HJL", float("nan"))
        soaq = r.get("D_SOAq", float("nan"))
        soax = r.get("D_SOAx", float("nan"))
        eea = r.get("D_EEA", float("nan"))
        print(f"  demo_{i:02d} {hs:>7} {ds:>7} {tp:>5} {uni:>+8.4f} {hjl:>+8.4f} "
              f"{soaq:>+8.4f} {soax:>+8.4f} {eea:>+8.4f}")

    # Save summary
    summary_path = os.path.join(TASK_ROOT, "batch_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"# Batch Test: preprocess_v4 + projector_v19 (adaptive retry)\n")
        f.write(f"# Task: {TASK_NAME}\n")
        f.write(f"# Demos: {n_total}\n")
        f.write(f"# Humanized Success: {n_success}/{n_total} ({100*n_success/n_total:.1f}%)\n")
        f.write(f"# Demo Replay: {n_demo_pass}/{n_total}\n")
        f.write(f"# Conservative retries: {n_conservative} ({n_conservative_pass} passed)\n")
        f.write(f"# V3 fallback retries: {n_v3} ({n_v3_pass} passed)\n")
        f.write(f"# Super-cons retries: {n_sc} ({n_sc_pass} passed)\n")
        f.write(f"# Time: {total_time:.0f}s\n\n")
        for r in results:
            i = r["idx"]
            hs = "True" if r.get("success") else "False"
            tp = "super_conservative" if r.get("super_conservative") else ("v3_fallback" if r.get("v3_fallback") else ("conservative" if r.get("conservative") else "standard"))
            uni = r.get("D_UNIFIED", float("nan"))
            f.write(f"demo_{i:02d}: success={hs} type={tp} D_UNIFIED={uni:+.4f}\n")

    # Save detailed JSON
    json_path = os.path.join(TASK_ROOT, "batch_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n  Summary saved to: {summary_path}")
    print(f"  JSON: {json_path}")
    print(f"  Results dir: {TASK_ROOT}")


if __name__ == "__main__":
    main()
