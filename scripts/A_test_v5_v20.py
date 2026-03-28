#!/usr/bin/env python3
"""
A_test_v5_v20.py — Test preprocessor v5 + projector v20 on all libero_10 tasks.

Processes all 10 tasks × 50 demos.  For each demo:
  1. Preprocess (A_preprocess_human_demo_5.py)
  2. Replay humanized + original (A_run_pipeline.py --steps replay)
  3. Evaluate (A_run_pipeline.py --steps eval)

Results: scripts/result/check_v5_v20/libero_10/{TASK}_demo_v20/

Supports single-task mode via --task argument.
"""

import os, sys, subprocess, time, re, json, glob
import numpy as np

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", "libero_10")

SUITE = "libero_10"
NUM_DEMOS = 50

# Output
RESULT_ROOT = os.path.join(SCRIPTS_DIR, "result", "check_v5_v20")

# ── Preprocessor params (single consistent set) ──
PREPROC_ARGS = [
    "--w_temporal", "15.0",
    "--approach_ori_boost", "8.0",
    "--approach_elbow_damp", "0.9",
    "--tail_fraction", "0.05",
    "--max_delta_deg", "3.0",
    "--max_delta_expand", "7.0",
    "--max_dev_deg", "20.0",
    "--approach_dev_reduce", "0.5",
    "--ori_weight", "1.0",
]

# Replay params
MAX_REPLAY_RETRIES = 15
KP_OVERSHOOT = None  # None = default (2.5)


def run(cmd, label, cwd=SCRIPTS_DIR):
    """Run subprocess, return (returncode, stdout)."""
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        err = r.stderr.strip().split("\n")[-10:]
        print(f"  [{label}] FAIL ({dt:.0f}s) rc={r.returncode}")
        for line in err:
            print(f"    {line}")
        return r.returncode, r.stdout
    print(f"  [{label}] OK ({dt:.0f}s)")
    return 0, r.stdout


def check_success(demo_dir, demo_idx):
    """Read success file → {humanized: bool, demo_replay: bool}."""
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


def parse_scores(eval_dir):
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
                        nums = re.findall(r"[+-]?\d+\.\d+", parts[-1].strip())
                        if nums:
                            metrics[f"D_{m}"] = float(nums[0])
    return metrics


def get_all_tasks():
    """List all task names from the dataset directory."""
    tasks = []
    for f in sorted(os.listdir(DATASET_DIR)):
        if f.endswith("_demo.hdf5"):
            tasks.append(f[:-len("_demo.hdf5")])
    return tasks


def process_demo(task_name, idx, task_root, hdf5, preproc_args, kp=None):
    """Process one demo: preprocess → replay → eval. Returns result dict."""
    demo_dir = os.path.join(task_root, "humanized_demo", f"demo_{idx:02d}")
    eval_dir = os.path.join(task_root, "eval", f"demo_{idx:02d}")
    os.makedirs(demo_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    t0 = time.time()

    # 1. Preprocess
    cmd = [
        PYTHON, "A_preprocess_human_demo_5.py",
        "--hdf5", hdf5, "--suite", SUITE,
        "--demo_idx", str(idx), "--projector", "20",
        "--out_dir", demo_dir, "--out_name", "humanized",
    ] + preproc_args
    rc, _ = run(cmd, f"PREPROC demo_{idx:02d}")
    if rc != 0:
        return {"idx": idx, "success": False, "error": "preprocess", "dt": time.time() - t0}

    # 2. Replay humanized
    cmd = [
        PYTHON, "A_run_pipeline.py",
        "--hdf5", hdf5, "--suite", SUITE,
        "--demo_idx", str(idx), "--projector", "20",
        "--root_dir", task_root,
        "--steps", "replay", "--replay_mode", "humanized",
        "--max_replay_retries", str(MAX_REPLAY_RETRIES),
        "--max_reprocess_cycles", "1",
        "--no_save_views",
    ]
    if kp is not None:
        cmd += ["--kp_overshoot", str(kp)]
    rc, _ = run(cmd, f"REPLAY(human) demo_{idx:02d}")

    succ = check_success(demo_dir, idx)
    if not succ.get("humanized"):
        # Replay original anyway for comparison
        cmd2 = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "replay", "--replay_mode", "original",
            "--max_replay_retries", str(MAX_REPLAY_RETRIES),
            "--max_reprocess_cycles", "1",
            "--no_save_views",
        ]
        run(cmd2, f"REPLAY(orig) demo_{idx:02d}")
        run([
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "eval", "--replay_mode", "both",
            "--no_save_views",
        ], f"EVAL demo_{idx:02d}")

        scores = parse_scores(eval_dir)
        r = {"idx": idx, "success": False, "demo_replay": succ.get("demo_replay"),
             "dt": time.time() - t0}
        r.update(scores)
        return r

    # 3. Replay original
    cmd = [
        PYTHON, "A_run_pipeline.py",
        "--hdf5", hdf5, "--suite", SUITE,
        "--demo_idx", str(idx), "--projector", "20",
        "--root_dir", task_root,
        "--steps", "replay", "--replay_mode", "original",
        "--max_replay_retries", str(MAX_REPLAY_RETRIES),
        "--max_reprocess_cycles", "1",
        "--no_save_views",
    ]
    run(cmd, f"REPLAY(orig) demo_{idx:02d}")
    succ = check_success(demo_dir, idx)

    # 4. Evaluate
    run([
        PYTHON, "A_run_pipeline.py",
        "--hdf5", hdf5, "--suite", SUITE,
        "--demo_idx", str(idx), "--projector", "20",
        "--root_dir", task_root,
        "--steps", "eval", "--replay_mode", "both",
        "--no_save_views",
    ], f"EVAL demo_{idx:02d}")

    scores = parse_scores(eval_dir)
    r = {"idx": idx, "success": succ.get("humanized", False),
         "demo_replay": succ.get("demo_replay"), "dt": time.time() - t0}
    r.update(scores)
    return r


def process_task(task_name, preproc_args, kp=None, start=0, end=NUM_DEMOS):
    """Process all demos for one task."""
    hdf5 = os.path.join(DATASET_DIR, f"{task_name}_demo.hdf5")
    task_root = os.path.join(RESULT_ROOT, SUITE, f"{task_name}_demo_v20")

    short_name = task_name[:40]
    print(f"\n{'='*70}")
    print(f"  TASK: {short_name}...")
    print(f"  Demos: {start}-{end-1}")
    print(f"  Output: {task_root}")
    print(f"{'='*70}")

    results = []
    t_start = time.time()

    for idx in range(start, end):
        print(f"\n  --- Demo {idx:02d}/{end} ---")
        r = process_demo(task_name, idx, task_root, hdf5, preproc_args, kp)
        results.append(r)

        # Print summary line
        hs = "PASS" if r.get("success") else "FAIL"
        ds = "PASS" if r.get("demo_replay") else ("FAIL" if r.get("demo_replay") is False else "?")
        uni = r.get("D_UNIFIED", float("nan"))
        hjl = r.get("D_HJL", float("nan"))
        soaq = r.get("D_SOAq", float("nan"))
        soax = r.get("D_SOAx", float("nan"))
        eea = r.get("D_EEA", float("nan"))
        dt = r.get("dt", 0)
        print(f"  demo_{idx:02d}: H={hs} D={ds}  "
              f"UNI={uni:+.4f} HJL={hjl:+.4f} SOAq={soaq:+.4f} "
              f"SOAx={soax:+.4f} EEA={eea:+.4f}  ({dt:.0f}s)")

        # Running tally
        n = len(results)
        n_pass = sum(1 for x in results if x.get("success"))
        print(f"  Running: {n_pass}/{n} = {100*n_pass/max(n,1):.0f}%")

    total_time = time.time() - t_start
    return results, total_time


def print_summary(task_name, results, total_time):
    """Print and save task summary."""
    n_total = len(results)
    n_success = sum(1 for r in results if r.get("success"))
    n_demo = sum(1 for r in results if r.get("demo_replay"))

    print(f"\n{'='*70}")
    print(f"  RESULTS: {task_name[:50]}")
    print(f"{'='*70}")
    print(f"  Humanized Success: {n_success}/{n_total} ({100*n_success/max(n_total,1):.1f}%)")
    print(f"  Demo Replay: {n_demo}/{n_total}")
    print(f"  Time: {total_time:.0f}s ({total_time/60:.1f}min)")

    # Means
    for metric in ["D_HJL", "D_SOAq", "D_SOAx", "D_EEA", "D_UNIFIED", "D_noMJE"]:
        vals = [r[metric] for r in results if metric in r and r.get("success")]
        if vals:
            arr = np.array(vals)
            below = sum(1 for v in vals if v < 0.05)
            print(f"  {metric:12s}: mean={arr.mean():+.4f} min={arr.min():+.4f} "
                  f"(<0.05: {below}/{len(vals)})")

    return n_success, n_total


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="Run specific task (glob pattern)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=NUM_DEMOS)
    ap.add_argument("--kp", type=float, default=KP_OVERSHOOT)
    # Allow overriding preprocessor params
    ap.add_argument("--w_temporal", type=float, default=None)
    ap.add_argument("--approach_ori_boost", type=float, default=None)
    ap.add_argument("--approach_elbow_damp", type=float, default=None)
    args = ap.parse_args()

    # Build preprocessor args
    preproc_args = list(PREPROC_ARGS)
    if args.w_temporal is not None:
        # Replace in the list
        for i, a in enumerate(preproc_args):
            if a == "--w_temporal":
                preproc_args[i+1] = str(args.w_temporal)
                break
    if args.approach_ori_boost is not None:
        for i, a in enumerate(preproc_args):
            if a == "--approach_ori_boost":
                preproc_args[i+1] = str(args.approach_ori_boost)
                break
    if args.approach_elbow_damp is not None:
        for i, a in enumerate(preproc_args):
            if a == "--approach_elbow_damp":
                preproc_args[i+1] = str(args.approach_elbow_damp)
                break

    # Get tasks
    all_tasks = get_all_tasks()
    if args.task:
        import fnmatch
        tasks = [t for t in all_tasks if fnmatch.fnmatch(t, args.task)]
        if not tasks:
            print(f"No tasks matching '{args.task}'")
            print(f"Available: {all_tasks}")
            sys.exit(1)
    else:
        tasks = all_tasks

    print(f"Tasks: {len(tasks)}")
    print(f"Demos per task: {args.start}-{args.end-1}")
    print(f"Preproc args: {preproc_args}")
    print(f"Kp: {args.kp or 'default (2.5)'}")

    all_results = {}
    grand_t0 = time.time()

    for task_name in tasks:
        results, dt = process_task(task_name, preproc_args, args.kp,
                                   args.start, args.end)
        n_s, n_t = print_summary(task_name, results, dt)
        all_results[task_name] = {
            "results": results,
            "success": n_s,
            "total": n_t,
            "time": dt,
        }

    # ══════════════════════════════════════════════════════
    #  Grand summary across all tasks
    # ══════════════════════════════════════════════════════
    grand_time = time.time() - grand_t0
    if len(tasks) > 1:
        print(f"\n\n{'='*70}")
        print(f"  GRAND SUMMARY — {len(tasks)} tasks")
        print(f"{'='*70}")

        total_success = sum(v["success"] for v in all_results.values())
        total_demos = sum(v["total"] for v in all_results.values())
        print(f"  Overall: {total_success}/{total_demos} = "
              f"{100*total_success/max(total_demos,1):.1f}%")
        print(f"  Time: {grand_time:.0f}s ({grand_time/60:.1f}min)")

        # Per-task summary
        print(f"\n  {'Task':>50s}  {'Rate':>8s}  {'HJL':>8s}  {'SOAq':>8s}  "
              f"{'SOAx':>8s}  {'EEA':>8s}")
        print(f"  {'-'*100}")

        all_successful = []
        for tn in tasks:
            info = all_results[tn]
            rs = info["results"]
            ns = info["success"]
            nt = info["total"]
            rate = f"{ns}/{nt}"

            succ = [r for r in rs if r.get("success")]
            all_successful.extend(succ)
            means = {}
            for m in ["D_HJL", "D_SOAq", "D_SOAx", "D_EEA"]:
                vals = [r[m] for r in succ if m in r]
                means[m] = np.mean(vals) if vals else float("nan")

            short = tn[:50]
            print(f"  {short:>50s}  {rate:>8s}  "
                  f"{means['D_HJL']:+8.4f}  {means['D_SOAq']:+8.4f}  "
                  f"{means['D_SOAx']:+8.4f}  {means['D_EEA']:+8.4f}")

        # Overall metric means
        print(f"\n  === TARGET CHECK ===")
        rate = total_success / max(total_demos, 1)
        print(f"  Success rate >=80%: {'PASS' if rate >= 0.80 else 'FAIL'} ({100*rate:.1f}%)")
        for m in ["HJL", "SOAq", "SOAx", "EEA"]:
            key = f"D_{m}"
            vals = [r[key] for r in all_successful if key in r]
            if vals:
                arr = np.array(vals)
                pct = 100 * sum(1 for v in vals if v >= 0.05) / len(vals)
                print(f"  {m} >=+0.05: mean={arr.mean():+.4f}  "
                      f"pass_rate={pct:.0f}% ({sum(1 for v in vals if v >= 0.05)}/{len(vals)})")

    # Save JSON
    os.makedirs(RESULT_ROOT, exist_ok=True)
    json_path = os.path.join(RESULT_ROOT, "all_results.json")
    save_data = {}
    for tn, info in all_results.items():
        save_data[tn] = {
            "success": info["success"],
            "total": info["total"],
            "time": info["time"],
            "per_demo": info["results"],
        }
    with open(json_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Results saved to: {json_path}")


if __name__ == "__main__":
    main()
