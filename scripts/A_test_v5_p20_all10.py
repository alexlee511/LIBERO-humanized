#!/usr/bin/env python3
"""
A_test_v5_p20_all10.py
═══════════════════════════════════════════════════════════════
Parallel batch test: preprocess_v5 + projector_v20 on ALL libero_10 tasks.

Runs 10 tasks in parallel (one subprocess per task).
Each task processes 50 demos sequentially with multi-pass retry.

Multi-pass strategy:
  Pass 1 (standard):          Default v5 params, Kp=2.5
  Pass 2 (conservative):      w_temporal=25, Kp=3.0
  Pass 3 (super-conservative): w_temporal=40, approach_elbow_damp=0.99, Kp=3.0

Results: result/check_v5_p20_v2/libero_10/{TASK}_demo_v20/
"""

import os, sys, subprocess, time, re, glob, json
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

SUITE = "libero_10"
DATASETS_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", SUITE)
NUM_DEMOS = 10  # Quick test first; change to 50 for full run
REPLAY_MODE = "both"

# Output directory
RESULT_ROOT = os.path.join(SCRIPTS_DIR, "result", "check_v5_p20_v16")

# ── Preprocessing params ──
STANDARD_PREPROC_ARGS = ["--skip_ema"]  # projector: w_elbow=20, w_link7=6, w_temporal=15

CONSERVATIVE_PREPROC_ARGS = [
    "--skip_ema",
    "--w_temporal", "22.0",
    "--w_elbow", "30.0",
    "--approach_elbow_damp", "0.93",
    "--approach_ori_boost", "10.0",
    "--gripper_lead", "12",
    "--max_dev_deg", "25",
]

SUPER_CONSERVATIVE_PREPROC_ARGS = [
    "--skip_ema",
    "--w_temporal", "30.0",
    "--w_elbow", "36.0",
    "--approach_elbow_damp", "0.95",
    "--approach_ori_boost", "14.0",
    "--gripper_lead", "16",
    "--max_dev_deg", "20",
    "--approach_dev_reduce", "0.5",
]

# Replay settings
MAX_REPLAY_RETRIES = 3
RETRY_MAX_RETRIES = 5
RETRY_KP_OVERSHOOT = 3.0


# ═══════════════════════════════════════════════════════════════
#  Discover tasks
# ═══════════════════════════════════════════════════════════════

def discover_tasks():
    """Get all task names and hdf5 paths for libero_10."""
    import glob
    hdf5_files = sorted(glob.glob(os.path.join(DATASETS_DIR, "*_demo.hdf5")))
    tasks = []
    for h in hdf5_files:
        name = os.path.basename(h)[:-len("_demo.hdf5")]
        tasks.append((name, h))
    return tasks


# ═══════════════════════════════════════════════════════════════
#  Subprocess runner
# ═══════════════════════════════════════════════════════════════

def run(cmd, label, timeout=600):
    """Run a subprocess, return (returncode, stdout)."""
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=SCRIPTS_DIR, env=env)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -1, f"TIMEOUT ({timeout}s)"
    except Exception as e:
        return -1, str(e)


def check_success(task_root, idx):
    """Check replay success for a demo."""
    tag = f"demo_{idx:02d}"
    path = os.path.join(task_root, "humanized_demo", tag, f"success_demo_{idx}.txt")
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


def parse_sim_comparison(task_root, idx):
    """Parse comparison_summary.txt for delta metrics."""
    tag = f"demo_{idx:02d}"
    path = os.path.join(task_root, "eval", tag, "compare_sim", "comparison_summary.txt")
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
    return metrics


# ═══════════════════════════════════════════════════════════════
#  Per-task processing (runs in subprocess)
# ═══════════════════════════════════════════════════════════════

def process_single_task(task_name, hdf5_path):
    """Process all demos for a single task. Returns results dict."""
    task_root = os.path.join(RESULT_ROOT, SUITE, f"{task_name}_demo_v20")
    os.makedirs(task_root, exist_ok=True)

    # Short name for logging
    short = task_name[:40]

    results = {}
    n_pass = 0
    n_done = 0
    pass_types = {"standard": 0, "standard_retry": 0, "conservative": 0, "super_conservative": 0}

    for idx in range(NUM_DEMOS):
        t0 = time.time()
        demo_dir = os.path.join(task_root, "humanized_demo", f"demo_{idx:02d}")
        os.makedirs(demo_dir, exist_ok=True)

        success = False
        pass_type = "standard"

        # ── Pass 1: Standard ──
        cmd = [
            PYTHON, "A_preprocess_human_demo_5.py",
            "--hdf5", hdf5_path,
            "--suite", SUITE,
            "--demo_idx", str(idx),
            "--projector", "20",
            "--out_dir", demo_dir,
            "--out_name", "humanized",
        ] + STANDARD_PREPROC_ARGS
        rc, _ = run(cmd, f"PREPROCESS(S) {short} d{idx:02d}")
        if rc != 0:
            print(f"  [{short}] d{idx:02d} PREPROCESS FAILED", flush=True)
            results[idx] = {"success": False, "type": "error", "time": time.time()-t0}
            n_done += 1
            continue

        # Replay
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "replay", "--replay_mode", "humanized",
            "--max_replay_retries", str(MAX_REPLAY_RETRIES),
            "--max_reprocess_cycles", "1",
            "--no_save_views",
        ]
        rc, _ = run(cmd, f"REPLAY(S) {short} d{idx:02d}")
        succ = check_success(task_root, idx)
        if succ["humanized"]:
            success = True
            pass_type = "standard"

        # ── Pass 1.5: Standard retry with higher Kp ──
        if not success:
            cmd = [
                PYTHON, "A_run_pipeline.py",
                "--hdf5", hdf5_path, "--suite", SUITE,
                "--demo_idx", str(idx), "--projector", "20",
                "--root_dir", task_root,
                "--steps", "replay", "--replay_mode", "humanized",
                "--max_replay_retries", str(RETRY_MAX_RETRIES),
                "--max_reprocess_cycles", "1",
                "--no_save_views",
                "--kp_overshoot", str(RETRY_KP_OVERSHOOT),
            ]
            run(cmd, f"REPLAY(S2) {short} d{idx:02d}")
            succ = check_success(task_root, idx)
            if succ["humanized"]:
                success = True
                pass_type = "standard_retry"

        # ── Pass 2: Conservative ──
        if not success:
            cmd = [
                PYTHON, "A_preprocess_human_demo_5.py",
                "--hdf5", hdf5_path, "--suite", SUITE,
                "--demo_idx", str(idx), "--projector", "20",
                "--out_dir", demo_dir, "--out_name", "humanized",
            ] + CONSERVATIVE_PREPROC_ARGS
            run(cmd, f"PREPROCESS(C) {short} d{idx:02d}")

            cmd = [
                PYTHON, "A_run_pipeline.py",
                "--hdf5", hdf5_path, "--suite", SUITE,
                "--demo_idx", str(idx), "--projector", "20",
                "--root_dir", task_root,
                "--steps", "replay", "--replay_mode", "humanized",
                "--max_replay_retries", str(RETRY_MAX_RETRIES),
                "--max_reprocess_cycles", "1",
                "--no_save_views",
                "--kp_overshoot", str(RETRY_KP_OVERSHOOT),
            ]
            run(cmd, f"REPLAY(C) {short} d{idx:02d}")
            succ = check_success(task_root, idx)
            if succ["humanized"]:
                success = True
                pass_type = "conservative"

        # ── Pass 3: Super-conservative ──
        if not success:
            cmd = [
                PYTHON, "A_preprocess_human_demo_5.py",
                "--hdf5", hdf5_path, "--suite", SUITE,
                "--demo_idx", str(idx), "--projector", "20",
                "--out_dir", demo_dir, "--out_name", "humanized",
            ] + SUPER_CONSERVATIVE_PREPROC_ARGS
            run(cmd, f"PREPROCESS(SC) {short} d{idx:02d}")

            cmd = [
                PYTHON, "A_run_pipeline.py",
                "--hdf5", hdf5_path, "--suite", SUITE,
                "--demo_idx", str(idx), "--projector", "20",
                "--root_dir", task_root,
                "--steps", "replay", "--replay_mode", "humanized",
                "--max_replay_retries", str(RETRY_MAX_RETRIES),
                "--max_reprocess_cycles", "1",
                "--no_save_views",
                "--kp_overshoot", str(RETRY_KP_OVERSHOOT),
            ]
            run(cmd, f"REPLAY(SC) {short} d{idx:02d}")
            succ = check_success(task_root, idx)
            if succ["humanized"]:
                success = True
                pass_type = "super_conservative"

        # ── Replay original demo ──
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "replay", "--replay_mode", "original",
            "--max_replay_retries", str(MAX_REPLAY_RETRIES),
            "--max_reprocess_cycles", "1",
            "--no_save_views",
        ]
        run(cmd, f"REPLAY(orig) {short} d{idx:02d}")

        # ── Eval ──
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "eval", "--replay_mode", REPLAY_MODE,
            "--no_save_views",
        ]
        run(cmd, f"EVAL {short} d{idx:02d}")

        # ── Record ──
        succ_final = check_success(task_root, idx)
        h_pass = succ_final.get("humanized", False)
        d_pass = succ_final.get("demo_replay", False)
        metrics = parse_sim_comparison(task_root, idx)

        elapsed = time.time() - t0
        if h_pass:
            n_pass += 1
            pass_types[pass_type] += 1

        n_done += 1
        tag = {"standard": "S", "standard_retry": "S2", "conservative": "C", "super_conservative": "SC"}[pass_type]
        h_str = "PASS" if h_pass else "FAIL"
        d_str = "PASS" if d_pass else "FAIL"

        score_str = ""
        for m in ["UNIFIED", "HJL", "SOAq", "SOAx", "EEA"]:
            k = f"D_{m}"
            if k in metrics:
                score_str += f"  D({m})={metrics[k]:+.4f}"

        suffix_tag = f" [{tag}]" if pass_type != "standard" else ""
        print(f"  [{short}] d{idx:02d}: H={h_str} D={d_str}{suffix_tag}{score_str}  ({elapsed:.0f}s)",
              flush=True)

        results[idx] = {
            "success": h_pass,
            "demo_replay": d_pass,
            "type": pass_type,
            "metrics": metrics,
            "time": elapsed,
        }

    # ── Task summary ──
    rate = 100 * n_pass / max(1, n_done)
    print(f"\n  [{short}] TASK DONE: {n_pass}/{n_done} = {rate:.1f}%"
          f" (S={pass_types['standard']}, S2={pass_types['standard_retry']}, C={pass_types['conservative']}, SC={pass_types['super_conservative']})",
          flush=True)

    return task_name, results, n_pass, n_done


# ═══════════════════════════════════════════════════════════════
#  Main: parallel execution
# ═══════════════════════════════════════════════════════════════

def main():
    tasks = discover_tasks()
    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║  Test: preprocess_v5 + projector_v20 | libero_10       ║")
    print(f"║  Tasks: {len(tasks)} | Demos: {NUM_DEMOS} each | Parallel: {len(tasks)}          ║")
    print(f"╚══════════════════════════════════════════════════════════╝")
    print(f"  Result dir: {RESULT_ROOT}")
    print(f"  Standard params: {STANDARD_PREPROC_ARGS or '(defaults)'}")
    print(f"  Conservative params: {CONSERVATIVE_PREPROC_ARGS}")
    print(f"  Super-conservative params: {SUPER_CONSERVATIVE_PREPROC_ARGS}")
    print(f"  Retry Kp: {RETRY_KP_OVERSHOOT}, Max retries: {RETRY_MAX_RETRIES}")
    print(flush=True)

    t0_all = time.time()
    all_results = {}

    # Run all 10 tasks in parallel
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {}
        for task_name, hdf5_path in tasks:
            f = pool.submit(process_single_task, task_name, hdf5_path)
            futures[f] = task_name
            print(f"  Started: {task_name[:50]}", flush=True)

        print(f"\n  All {len(tasks)} tasks launched. Waiting for completion...\n", flush=True)

        for f in as_completed(futures):
            task_name = futures[f]
            try:
                tname, results, n_pass, n_done = f.result()
                all_results[tname] = {
                    "results": results,
                    "n_pass": n_pass,
                    "n_done": n_done,
                }
                rate = 100 * n_pass / max(1, n_done)
                print(f"\n╔═ COMPLETED: {tname[:50]}: {n_pass}/{n_done} = {rate:.1f}% ═╗\n",
                      flush=True)
            except Exception as e:
                print(f"\n╔═ ERROR: {task_name[:50]}: {e} ═╗\n", flush=True)
                all_results[task_name] = {"results": {}, "n_pass": 0, "n_done": 0}

    elapsed_all = time.time() - t0_all

    # ═══════════════════════════════════════════════════════════
    #  Final summary
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  FINAL RESULTS — libero_10 (preprocess_v5 + projector_v20)")
    print(f"  Total time: {elapsed_all:.0f}s ({elapsed_all/60:.1f}min)")
    print(f"{'='*70}\n")

    total_pass = 0
    total_done = 0

    # Per-task table
    print(f"{'Task':<55} {'Success':>10} {'Rate':>8}")
    print("-" * 75)

    task_scores = {}  # task -> {metric -> [values]}

    for task_name, hdf5_path in tasks:
        if task_name not in all_results:
            print(f"{task_name[:55]:<55} {'ERROR':>10} {'N/A':>8}")
            continue
        info = all_results[task_name]
        n_p = info["n_pass"]
        n_d = info["n_done"]
        rate = 100 * n_p / max(1, n_d)
        total_pass += n_p
        total_done += n_d
        print(f"{task_name[:55]:<55} {n_p:>3}/{n_d:<3}    {rate:>5.1f}%")

        # Collect per-demo scores for successful demos
        scores_list = {"D_HJL": [], "D_SOAq": [], "D_SOAx": [], "D_EEA": [],
                       "D_UNIFIED": [], "D_noMJE": []}
        for idx, r in info["results"].items():
            if r.get("success") and "metrics" in r:
                for m in scores_list:
                    if m in r["metrics"]:
                        scores_list[m].append(r["metrics"][m])
        task_scores[task_name] = scores_list

    print("-" * 75)
    overall_rate = 100 * total_pass / max(1, total_done)
    print(f"{'OVERALL':<55} {total_pass:>3}/{total_done:<3}    {overall_rate:>5.1f}%")
    print()

    # ── Score summary (successful demos only) ──
    all_scores = {"D_HJL": [], "D_SOAq": [], "D_SOAx": [], "D_EEA": [],
                  "D_UNIFIED": [], "D_noMJE": []}
    for ts in task_scores.values():
        for m in all_scores:
            all_scores[m].extend(ts[m])

    print(f"  Score summary (n={len(all_scores['D_HJL'])} successful demos):")
    print(f"  {'Metric':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}  {'≥0.05':>6}")
    print(f"  " + "-" * 56)
    for m in ["D_HJL", "D_SOAq", "D_SOAx", "D_EEA", "D_UNIFIED", "D_noMJE"]:
        vals = all_scores[m]
        if vals:
            arr = np.array(vals)
            n_above = int(np.sum(arr >= 0.05))
            print(f"  {m:<12} {arr.mean():>+8.4f} {arr.std():>8.4f} "
                  f"{arr.min():>+8.4f} {arr.max():>+8.4f}  {n_above:>3}/{len(arr)}")

    # ── Target check ──
    print(f"\n  === TARGET CHECK ===")
    print(f"  Success rate ≥80%: {'PASS' if overall_rate >= 80 else 'FAIL'} ({overall_rate:.1f}%)")
    for m, label in [("D_HJL", "HJL"), ("D_SOAq", "SOAq"), ("D_SOAx", "SOAx"), ("D_EEA", "EEA")]:
        vals = all_scores.get(m, [])
        if vals:
            mean_v = np.mean(vals)
            n_above = sum(1 for v in vals if v >= 0.05)
            status = "PASS" if mean_v >= 0.05 else "FAIL"
            print(f"  {label} ≥+0.05: {status} (mean={mean_v:+.4f}, pass_rate={100*n_above/len(vals):.0f}%)")

    # ── Per-task score detail ──
    print(f"\n  === PER-TASK DETAIL ===")
    print(f"  {'Task':<40} {'Succ':>5} {'D_HJL':>8} {'D_SOAq':>8} {'D_SOAx':>8} {'D_EEA':>8}")
    print(f"  " + "-" * 80)
    for task_name, _ in tasks:
        if task_name not in all_results:
            continue
        info = all_results[task_name]
        n_p = info["n_pass"]
        n_d = info["n_done"]
        ts = task_scores.get(task_name, {})
        def mean_or_na(k):
            vals = ts.get(k, [])
            return f"{np.mean(vals):>+8.4f}" if vals else f"{'N/A':>8}"
        short = task_name[:40]
        print(f"  {short:<40} {n_p:>2}/{n_d:<2} "
              f"{mean_or_na('D_HJL')} {mean_or_na('D_SOAq')} "
              f"{mean_or_na('D_SOAx')} {mean_or_na('D_EEA')}")

    # ── Save results ──
    summary_path = os.path.join(RESULT_ROOT, "all10_summary.txt")
    os.makedirs(RESULT_ROOT, exist_ok=True)

    with open(summary_path, "w") as f:
        f.write(f"# Test: preprocess_v5 + projector_v20 | libero_10\n")
        f.write(f"# Total: {total_pass}/{total_done} = {overall_rate:.1f}%\n")
        f.write(f"# Time: {elapsed_all:.0f}s\n\n")
        for task_name, _ in tasks:
            if task_name not in all_results:
                continue
            info = all_results[task_name]
            f.write(f"{task_name}: {info['n_pass']}/{info['n_done']}\n")

    json_path = os.path.join(RESULT_ROOT, "all10_results.json")
    # Convert int keys to str for JSON
    json_data = {}
    for tname, info in all_results.items():
        json_data[tname] = {
            "n_pass": info["n_pass"],
            "n_done": info["n_done"],
            "results": {str(k): v for k, v in info["results"].items()},
        }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)

    print(f"\n  Summary: {summary_path}")
    print(f"  JSON: {json_path}")


import numpy as np

if __name__ == "__main__":
    main()
