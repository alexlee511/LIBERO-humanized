#!/usr/bin/env python3
"""
A_test_smooth.py
═══════════════════════════════════════════════════════════════
Test SC_notail tier with jerk-smoothing (Phase 3) on all 10 tasks × 20 demos.
Based on A_test_6config.py structure, single config only.

Usage:
    python A_test_smooth.py
    python A_test_smooth.py --jerk_sigma 2.0
    python A_test_smooth.py --num_demos 5   # quick test
"""

import os, sys, subprocess, time, re, glob, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SUITE = "libero_10"
DATASETS_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", SUITE)
NUM_DEMOS = 20
MAX_RETRIES = 3
KP_OVERSHOOT = 3.0

# SC_notail tier args (same as A_test_6config.py)
SC_NOTAIL_ARGS = [
    "--skip_ema",
    "--w_temporal", "30.0",
    "--w_elbow", "36.0",
    "--approach_elbow_damp", "0.95",
    "--approach_ori_boost", "14.0",
    "--gripper_lead", "16",
    "--max_dev_deg", "20",
    "--approach_dev_reduce", "0.5",
    "--tail_fraction", "0.0",
    "--tail_max", "0.0",
]


def discover_tasks():
    hdf5_files = sorted(glob.glob(os.path.join(DATASETS_DIR, "*_demo.hdf5")))
    tasks = []
    for h in hdf5_files:
        name = os.path.basename(h)[:-len("_demo.hdf5")]
        tasks.append((name, h))
    return tasks


def run_cmd(cmd, label, timeout=600):
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=SCRIPTS_DIR, env=env)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -1, f"TIMEOUT ({timeout}s)"
    except Exception as e:
        return -1, str(e)


def check_success(task_root, idx):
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


def parse_comparison(task_root, idx, compare_type="compare_sim"):
    tag = f"demo_{idx:02d}"
    path = os.path.join(task_root, "eval", tag, compare_type, "comparison_summary.txt")
    metrics = {}
    if not os.path.isfile(path):
        return metrics
    with open(path) as f:
        for line in f:
            line = line.strip()
            for m in ["HJL", "MJE", "SOAq", "SOAx", "EEA"]:
                if line.startswith(m):
                    parts = line.split("|")
                    if len(parts) >= 4:
                        nums = re.findall(r"[+-]?\d+\.\d+", parts[-1].strip())
                        if nums:
                            metrics[f"D_{m}"] = float(nums[0])
            for tag_name in ["UNIFIED", "noMJE"]:
                if tag_name in line and "|" in line:
                    parts = line.split("|")
                    if len(parts) >= 4:
                        nums = re.findall(r"[+-]?\d+\.\d+", parts[-1].strip())
                        if nums:
                            metrics[f"D_{tag_name}"] = float(nums[0])
    return metrics


def process_single_task(task_name, hdf5_path, tier_args, result_root, num_demos):
    """Process all demos for a single task. Returns results."""
    task_root = os.path.join(result_root, SUITE, f"{task_name}_demo_v20")
    os.makedirs(task_root, exist_ok=True)
    short = task_name[:40]

    results = {}
    n_pass = 0

    for idx in range(num_demos):
        t0 = time.time()
        demo_dir = os.path.join(task_root, "humanized_demo", f"demo_{idx:02d}")
        os.makedirs(demo_dir, exist_ok=True)

        # ── Preprocess (with --smooth_jerk) ──
        cmd = [
            PYTHON, "A_preprocess_human_demo_5.py",
            "--hdf5", hdf5_path,
            "--suite", SUITE,
            "--demo_idx", str(idx),
            "--projector", "20",
            "--out_dir", demo_dir,
            "--out_name", "humanized",
        ] + tier_args
        rc, out = run_cmd(cmd, f"PREPROC {short} d{idx:02d}")
        if rc != 0:
            results[idx] = {"success": False, "type": "error", "time": time.time()-t0,
                            "preproc_log": out[-500:] if out else ""}
            print(f"  [{short}] d{idx:02d}: PREPROC ERROR ({time.time()-t0:.0f}s)", flush=True)
            continue

        # ── Replay humanized ──
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "replay", "--replay_mode", "humanized",
            "--max_replay_retries", str(MAX_RETRIES),
            "--max_reprocess_cycles", "1",
            "--no_save_views",
            "--kp_overshoot", str(KP_OVERSHOOT),
        ]
        run_cmd(cmd, f"REPLAY {short} d{idx:02d}")

        # ── Replay original demo ──
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "replay", "--replay_mode", "original",
            "--max_replay_retries", str(MAX_RETRIES),
            "--max_reprocess_cycles", "1",
            "--no_save_views",
        ]
        run_cmd(cmd, f"REPLAY(orig) {short} d{idx:02d}")

        # ── Eval ──
        cmd = [
            PYTHON, "A_run_pipeline.py",
            "--hdf5", hdf5_path, "--suite", SUITE,
            "--demo_idx", str(idx), "--projector", "20",
            "--root_dir", task_root,
            "--steps", "eval", "--replay_mode", "both",
            "--no_save_views",
        ]
        run_cmd(cmd, f"EVAL {short} d{idx:02d}")

        # ── Collect results ──
        succ = check_success(task_root, idx)
        h_pass = succ.get("humanized", False)
        d_pass = succ.get("demo_replay", False)
        sim_deltas = parse_comparison(task_root, idx, "compare_sim")
        human_deltas = parse_comparison(task_root, idx, "compare_human")

        elapsed = time.time() - t0
        if h_pass:
            n_pass += 1

        score_parts = []
        for m in ["UNIFIED", "HJL", "SOAq", "SOAx", "EEA", "MJE", "noMJE"]:
            k = f"D_{m}"
            if k in sim_deltas:
                score_parts.append(f"D({m})={sim_deltas[k]:+.4f}")
        score_str = "  ".join(score_parts)
        h_str = "PASS" if h_pass else "FAIL"
        d_str = "PASS" if d_pass else "FAIL"
        print(f"  [{short}] d{idx:02d}: H={h_str} D={d_str}  {score_str}  ({elapsed:.0f}s)",
              flush=True)

        results[idx] = {
            "success": h_pass, "demo_replay": d_pass,
            "sim_deltas": sim_deltas, "human_deltas": human_deltas,
            "time": elapsed,
        }

    rate = 100 * n_pass / max(1, num_demos)
    print(f"\n  [{short}] DONE: {n_pass}/{num_demos} = {rate:.1f}%\n", flush=True)
    return task_name, results, n_pass


def main():
    parser = argparse.ArgumentParser(description="Test SC_notail + jerk smoothing")
    parser.add_argument("--num_demos", type=int, default=20)
    parser.add_argument("--jerk_sigma", type=float, default=1.5,
                        help="Gaussian sigma for jerk smoothing (default: 1.5)")
    parser.add_argument("--jerk_passes", type=int, default=2,
                        help="Number of smooth+IK passes (default: 2)")
    parser.add_argument("--tag", default="smooth",
                        help="Result subdirectory tag (default: smooth)")
    args = parser.parse_args()

    num_demos = args.num_demos
    RESULT_ROOT = os.path.join(SCRIPTS_DIR, "result", f"test_{args.tag}")
    os.makedirs(RESULT_ROOT, exist_ok=True)

    # Build tier args: SC_notail + smooth_jerk
    tier_args = list(SC_NOTAIL_ARGS) + [
        "--smooth_jerk",
        "--jerk_sigma", str(args.jerk_sigma),
        "--jerk_passes", str(args.jerk_passes),
    ]

    tasks = discover_tasks()

    print(f"\n{'='*70}")
    print(f"  SC_notail + smooth_jerk (sigma={args.jerk_sigma}, passes={args.jerk_passes})")
    print(f"  Tasks: {len(tasks)} | Demos: {num_demos} each")
    print(f"  Result: {RESULT_ROOT}")
    print(f"  Args: {tier_args}")
    print(f"{'='*70}\n", flush=True)

    t0_all = time.time()
    all_results = {}

    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {}
        for task_name, hdf5_path in tasks:
            f = pool.submit(process_single_task, task_name, hdf5_path,
                            tier_args, RESULT_ROOT, num_demos)
            futures[f] = task_name

        for f in as_completed(futures):
            task_name = futures[f]
            try:
                tname, results, n_pass = f.result()
                all_results[tname] = {"results": results, "n_pass": n_pass}
            except Exception as e:
                print(f"  ERROR: {task_name[:40]}: {e}", flush=True)
                all_results[task_name] = {"results": {}, "n_pass": 0}

    elapsed = time.time() - t0_all

    # ── Summary ──
    total_pass = sum(v["n_pass"] for v in all_results.values())
    total_done = len(tasks) * num_demos
    rate = 100 * total_pass / total_done

    all_sim_d = {k: [] for k in ["D_HJL","D_MJE","D_SOAq","D_SOAx","D_EEA","D_UNIFIED","D_noMJE"]}
    orig_pass = 0
    per_task = {}

    for task_name, _ in tasks:
        if task_name not in all_results:
            continue
        info = all_results[task_name]
        t_sim = {k: [] for k in all_sim_d}
        t_orig_pass = 0
        for idx, r in info["results"].items():
            if r.get("demo_replay"):
                t_orig_pass += 1
                orig_pass += 1
            if r.get("success"):
                for k in all_sim_d:
                    v = r.get("sim_deltas", {}).get(k)
                    if v is not None:
                        all_sim_d[k].append(v)
                        t_sim[k].append(v)
        per_task[task_name] = {
            "hum_pass": info["n_pass"], "orig_pass": t_orig_pass,
            "sim_deltas": {k: np.mean(v) if v else None for k, v in t_sim.items()},
        }

    summary_lines = []
    def pr(s):
        print(s, flush=True)
        summary_lines.append(s)

    pr(f"\n{'='*110}")
    pr(f"  SC_notail + smooth_jerk RESULTS  ({elapsed:.0f}s = {elapsed/60:.1f}min)")
    pr(f"  sigma={args.jerk_sigma}, passes={args.jerk_passes}")
    pr(f"{'='*110}")
    pr(f"  Overall: {total_pass}/{total_done} = {rate:.1f}% success  "
       f"(orig: {orig_pass}/{total_done} = {100*orig_pass/total_done:.1f}%)")
    pr("")
    pr(f"  {'Task':<45} {'Hum':>5} {'Orig':>5} {'D_UNI':>8} {'D_HJL':>8} "
       f"{'D_MJE':>8} {'D_SOAq':>8} {'D_SOAx':>8} {'D_EEA':>8} {'D_noM':>8}")
    pr(f"  {'-'*120}")

    for task_name, _ in tasks:
        if task_name not in per_task:
            continue
        t = per_task[task_name]
        short = task_name[:45]
        def fmt(k):
            v = t["sim_deltas"].get(k)
            return f"{v:+8.4f}" if v is not None else f"{'N/A':>8}"
        pr(f"  {short:<45} {t['hum_pass']:>2}/{num_demos:<2}  {t['orig_pass']:>2}/{num_demos:<2}  "
           f"{fmt('D_UNIFIED')} {fmt('D_HJL')} {fmt('D_MJE')} {fmt('D_SOAq')} "
           f"{fmt('D_SOAx')} {fmt('D_EEA')} {fmt('D_noMJE')}")

    pr(f"  {'-'*120}")
    def avg_fmt(k):
        vals = all_sim_d.get(k, [])
        return f"{np.mean(vals):+8.4f}" if vals else f"{'N/A':>8}"
    pr(f"  {'OVERALL (sim vs orig demo):':<45} {total_pass:>2}/{total_done:<3} "
       f"{orig_pass:>2}/{total_done:<3} "
       f"{avg_fmt('D_UNIFIED')} {avg_fmt('D_HJL')} {avg_fmt('D_MJE')} "
       f"{avg_fmt('D_SOAq')} {avg_fmt('D_SOAx')} {avg_fmt('D_EEA')} {avg_fmt('D_noMJE')}")

    # Target check
    pr(f"\n  === TARGET CHECK (sim replay vs original demo) ===")
    pr(f"  Success ≥80%: {'PASS' if rate >= 80 else 'FAIL'} ({rate:.1f}%)")
    for m, label, thresh in [("D_HJL","HJL",0.05), ("D_SOAq","SOAq",0.04),
                              ("D_SOAx","SOAx",0.05), ("D_EEA","EEA",0.05)]:
        vals = all_sim_d.get(m, [])
        if vals:
            mean_v = np.mean(vals)
            status = "PASS" if mean_v >= thresh else "FAIL"
            pr(f"  {label} ≥{thresh:+.2f}: {status} (mean={mean_v:+.4f})")
    vals_uni = all_sim_d.get("D_UNIFIED", [])
    if vals_uni:
        mu = np.mean(vals_uni)
        pr(f"  UNIFIED ≥+0.02: {'PASS' if mu >= 0.02 else 'FAIL'} (mean={mu:+.4f})")
    vals_mje = all_sim_d.get("D_MJE", [])
    if vals_mje:
        mu = np.mean(vals_mje)
        pr(f"  MJE (info): mean={mu:+.4f}")
    vals_nomje = all_sim_d.get("D_noMJE", [])
    if vals_nomje:
        mu = np.mean(vals_nomje)
        pr(f"  noMJE (info): mean={mu:+.4f}")

    # Comparison with SC_notail baseline
    pr(f"\n  === COMPARISON: SC_notail baseline → SC_notail+smooth ===")
    baseline = {"D_UNIFIED": -0.0137, "D_HJL": +0.0638, "D_MJE": -0.1037,
                "D_SOAq": +0.0370, "D_SOAx": +0.0698, "D_EEA": +0.1086,
                "D_noMJE": +0.0694}
    for k, bv in baseline.items():
        vals = all_sim_d.get(k, [])
        if vals:
            nv = np.mean(vals)
            label = k.replace("D_", "")
            diff = nv - bv
            pr(f"  {label:<8}: baseline={bv:+.4f}  smooth={nv:+.4f}  change={diff:+.4f}")

    # Save summary
    with open(os.path.join(RESULT_ROOT, "summary.txt"), "w") as f:
        f.write("\n".join(summary_lines))

    # Save JSON
    json_data = {
        "config": f"SC_notail+smooth(sigma={args.jerk_sigma},passes={args.jerk_passes})",
        "success_rate": rate, "total_pass": total_pass, "total_done": total_done,
        "orig_pass": orig_pass, "elapsed": elapsed,
        "sim_deltas": {k: float(np.mean(v)) if v else None for k, v in all_sim_d.items()},
        "per_task": {},
    }
    for tname, info in all_results.items():
        json_data["per_task"][tname] = {
            "n_pass": info["n_pass"],
            "results": {str(k): v for k, v in info["results"].items()},
        }
    with open(os.path.join(RESULT_ROOT, "results.json"), "w") as f:
        json.dump(json_data, f, indent=2, default=str)

    print(f"\n  Results saved to: {RESULT_ROOT}")


if __name__ == "__main__":
    main()
