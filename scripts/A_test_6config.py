#!/usr/bin/env python3
"""
A_test_6config.py
═══════════════════════════════════════════════════════════════
Test 6 configurations: S/C/SC tiers × (with/without tail blend)
Each config: 20 demos × 10 tasks = 200 demos
Max 3 retries per demo (replay only, no tier escalation).
Same parameters for all tasks within a tier.

Configs:
  1. S_tail      – Standard tier, tail blend ON
  2. S_notail    – Standard tier, tail blend OFF (tail_fraction=0, tail_max=0)
  3. C_tail      – Conservative tier, tail blend ON
  4. C_notail    – Conservative tier, tail blend OFF
  5. SC_tail     – Super-conservative tier, tail blend ON
  6. SC_notail   – Super-conservative tier, tail blend OFF
"""

import os, sys, subprocess, time, re, glob, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = sys.executable
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SUITE = "libero_10"
DATASETS_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", SUITE)
NUM_DEMOS = 20
MAX_RETRIES = 3          # max replay retries per demo
KP_OVERSHOOT = 3.0       # Kp boost for retries

# ── Tier parameters (same for all tasks) ──
TIERS = {
    "S": [
        "--skip_ema",
    ],
    "C": [
        "--skip_ema",
        "--w_temporal", "22.0",
        "--w_elbow", "30.0",
        "--approach_elbow_damp", "0.93",
        "--approach_ori_boost", "10.0",
        "--gripper_lead", "12",
        "--max_dev_deg", "25",
    ],
    "SC": [
        "--skip_ema",
        "--w_temporal", "30.0",
        "--w_elbow", "36.0",
        "--approach_elbow_damp", "0.95",
        "--approach_ori_boost", "14.0",
        "--gripper_lead", "16",
        "--max_dev_deg", "20",
        "--approach_dev_reduce", "0.5",
    ],
}

# Tail-off args
NO_TAIL_ARGS = ["--tail_fraction", "0.0", "--tail_max", "0.0"]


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
    """Parse comparison_summary.txt for delta metrics."""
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
                        delta_str = parts[-1].strip()
                        nums = re.findall(r"[+-]?\d+\.\d+", delta_str)
                        if nums:
                            metrics[f"D_{m}"] = float(nums[0])
            for tag_name in ["UNIFIED", "noMJE"]:
                if tag_name in line and "|" in line:
                    parts = line.split("|")
                    if len(parts) >= 4:
                        delta_str = parts[-1].strip()
                        nums = re.findall(r"[+-]?\d+\.\d+", delta_str)
                        if nums:
                            metrics[f"D_{tag_name}"] = float(nums[0])
    return metrics


def parse_absolute_metrics(task_root, idx, eval_type="eval_sim"):
    """Parse average_metrics.txt and average_unified.txt for absolute scores."""
    tag = f"demo_{idx:02d}"
    met_path = os.path.join(task_root, "eval", tag, eval_type, "average_metrics.txt")
    uni_path = os.path.join(task_root, "eval", tag, eval_type, "average_unified.txt")
    metrics = {}
    if os.path.isfile(met_path):
        with open(met_path) as f:
            for line in f:
                m = re.match(r'm_(\w+)\s*=\s*([\d.]+)', line)
                if m:
                    metrics[m.group(1)] = float(m.group(2))
    if os.path.isfile(uni_path):
        with open(uni_path) as f:
            for line in f:
                m = re.match(r'unified_score\s*=\s*([\d.]+)', line)
                if m: metrics['unified'] = float(m.group(1))
                m = re.match(r'unified_noMJE\s*=\s*([\d.]+)', line)
                if m: metrics['noMJE'] = float(m.group(1))
    return metrics


def process_single_task(task_name, hdf5_path, tier_name, tier_args, result_root):
    """Process all demos for a single task with one tier. Returns results."""
    task_root = os.path.join(result_root, SUITE, f"{task_name}_demo_v20")
    os.makedirs(task_root, exist_ok=True)
    short = task_name[:40]

    results = {}
    n_pass = 0

    for idx in range(NUM_DEMOS):
        t0 = time.time()
        demo_dir = os.path.join(task_root, "humanized_demo", f"demo_{idx:02d}")
        os.makedirs(demo_dir, exist_ok=True)

        # ── Preprocess ──
        cmd = [
            PYTHON, "A_preprocess_human_demo_5.py",
            "--hdf5", hdf5_path,
            "--suite", SUITE,
            "--demo_idx", str(idx),
            "--projector", "20",
            "--out_dir", demo_dir,
            "--out_name", "humanized",
        ] + tier_args
        rc, out = run_cmd(cmd, f"PREPROC({tier_name}) {short} d{idx:02d}")
        if rc != 0:
            results[idx] = {"success": False, "type": "error", "time": time.time()-t0}
            continue

        # ── Replay humanized (with retries) ──
        success = False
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
        run_cmd(cmd, f"REPLAY({tier_name}) {short} d{idx:02d}")
        succ = check_success(task_root, idx)
        success = succ.get("humanized", False)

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
        run_cmd(cmd, f"EVAL({tier_name}) {short} d{idx:02d}")

        # ── Collect results ──
        succ_final = check_success(task_root, idx)
        h_pass = succ_final.get("humanized", False)
        d_pass = succ_final.get("demo_replay", False)
        sim_deltas = parse_comparison(task_root, idx, "compare_sim")
        human_deltas = parse_comparison(task_root, idx, "compare_human")
        sim_abs = parse_absolute_metrics(task_root, idx, "eval_sim")
        demo_abs = parse_absolute_metrics(task_root, idx, "eval_demo")
        human_abs = parse_absolute_metrics(task_root, idx, "eval_human")

        elapsed = time.time() - t0
        if h_pass:
            n_pass += 1

        # Summary line
        score_parts = []
        for m in ["UNIFIED", "HJL", "SOAq", "SOAx", "EEA", "MJE", "noMJE"]:
            k = f"D_{m}"
            if k in sim_deltas:
                score_parts.append(f"D({m})={sim_deltas[k]:+.4f}")
        score_str = "  ".join(score_parts)
        h_str = "PASS" if h_pass else "FAIL"
        d_str = "PASS" if d_pass else "FAIL"
        print(f"  [{short}] d{idx:02d}: H={h_str} D={d_str}  {score_str}  ({elapsed:.0f}s)", flush=True)

        results[idx] = {
            "success": h_pass, "demo_replay": d_pass,
            "sim_deltas": sim_deltas, "human_deltas": human_deltas,
            "sim_abs": sim_abs, "demo_abs": demo_abs, "human_abs": human_abs,
            "time": elapsed,
        }

    rate = 100 * n_pass / max(1, NUM_DEMOS)
    print(f"\n  [{short}] DONE [{tier_name}]: {n_pass}/{NUM_DEMOS} = {rate:.1f}%\n", flush=True)
    return task_name, results, n_pass


def run_config(config_name, tier_name, use_tail, result_root):
    """Run one full configuration (10 tasks in parallel)."""
    tasks = discover_tasks()
    tier_args = list(TIERS[tier_name])
    if not use_tail:
        tier_args += NO_TAIL_ARGS

    print(f"\n{'='*70}")
    print(f"  CONFIG: {config_name}  (tier={tier_name}, tail={'ON' if use_tail else 'OFF'})")
    print(f"  Tasks: {len(tasks)} | Demos: {NUM_DEMOS} each | Result: {result_root}")
    print(f"  Args: {tier_args}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    all_results = {}

    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {}
        for task_name, hdf5_path in tasks:
            f = pool.submit(process_single_task, task_name, hdf5_path,
                            tier_name, tier_args, result_root)
            futures[f] = task_name

        for f in as_completed(futures):
            task_name = futures[f]
            try:
                tname, results, n_pass = f.result()
                all_results[tname] = {"results": results, "n_pass": n_pass}
            except Exception as e:
                print(f"  ERROR: {task_name[:40]}: {e}", flush=True)
                all_results[task_name] = {"results": {}, "n_pass": 0}

    elapsed = time.time() - t0

    # ── Summary ──
    total_pass = sum(v["n_pass"] for v in all_results.values())
    total_done = len(tasks) * NUM_DEMOS
    rate = 100 * total_pass / total_done

    # Collect scores
    all_sim_d = {k: [] for k in ["D_HJL","D_MJE","D_SOAq","D_SOAx","D_EEA","D_UNIFIED","D_noMJE"]}
    all_human_d = {k: [] for k in all_sim_d}
    orig_pass = 0
    per_task = {}

    for task_name, _ in tasks:
        if task_name not in all_results:
            continue
        info = all_results[task_name]
        t_sim = {k: [] for k in all_sim_d}
        t_hum_pass = 0
        t_orig_pass = 0
        for idx, r in info["results"].items():
            if r.get("demo_replay"):
                t_orig_pass += 1
                orig_pass += 1
            if r.get("success"):
                t_hum_pass += 1
                for k in all_sim_d:
                    v = r.get("sim_deltas", {}).get(k)
                    if v is not None:
                        all_sim_d[k].append(v)
                        t_sim[k].append(v)
                    vh = r.get("human_deltas", {}).get(k)
                    if vh is not None:
                        all_human_d[k].append(vh)
        per_task[task_name] = {
            "hum_pass": info["n_pass"], "orig_pass": t_orig_pass,
            "sim_deltas": {k: np.mean(v) if v else None for k, v in t_sim.items()},
        }

    # Print summary
    summary_lines = []
    def pr(s):
        print(s, flush=True)
        summary_lines.append(s)

    pr(f"\n{'='*90}")
    pr(f"  {config_name} RESULTS  ({elapsed:.0f}s = {elapsed/60:.1f}min)")
    pr(f"{'='*90}")
    pr(f"  Overall: {total_pass}/{total_done} = {rate:.1f}% success  (orig: {orig_pass}/{total_done} = {100*orig_pass/total_done:.1f}%)")
    pr("")
    pr(f"  {'Task':<45} {'Hum':>5} {'Orig':>5} {'D_UNI':>8} {'D_HJL':>8} {'D_MJE':>8} {'D_SOAq':>8} {'D_SOAx':>8} {'D_EEA':>8} {'D_noM':>8}")
    pr(f"  {'-'*120}")
    for task_name, _ in tasks:
        if task_name not in per_task:
            continue
        t = per_task[task_name]
        short = task_name[:45]
        def fmt(k):
            v = t["sim_deltas"].get(k)
            return f"{v:+8.4f}" if v is not None else f"{'N/A':>8}"
        pr(f"  {short:<45} {t['hum_pass']:>2}/{NUM_DEMOS:<2}  {t['orig_pass']:>2}/{NUM_DEMOS:<2}  "
           f"{fmt('D_UNIFIED')} {fmt('D_HJL')} {fmt('D_MJE')} {fmt('D_SOAq')} {fmt('D_SOAx')} {fmt('D_EEA')} {fmt('D_noMJE')}")

    pr(f"  {'-'*120}")
    def avg_fmt(d, k):
        vals = d.get(k, [])
        return f"{np.mean(vals):+8.4f}" if vals else f"{'N/A':>8}"
    pr(f"  {'OVERALL (sim vs orig demo):':<45} {total_pass:>2}/{total_done:<3} {orig_pass:>2}/{total_done:<3} "
       f"{avg_fmt(all_sim_d,'D_UNIFIED')} {avg_fmt(all_sim_d,'D_HJL')} {avg_fmt(all_sim_d,'D_MJE')} "
       f"{avg_fmt(all_sim_d,'D_SOAq')} {avg_fmt(all_sim_d,'D_SOAx')} {avg_fmt(all_sim_d,'D_EEA')} {avg_fmt(all_sim_d,'D_noMJE')}")

    # Target check
    pr(f"\n  === TARGET CHECK (sim replay vs original demo) ===")
    pr(f"  Success ≥80%: {'PASS' if rate >= 80 else 'FAIL'} ({rate:.1f}%)")
    for m, label, thresh in [("D_HJL","HJL",0.05), ("D_SOAq","SOAq",0.04), ("D_SOAx","SOAx",0.05), ("D_EEA","EEA",0.05)]:
        vals = all_sim_d.get(m, [])
        if vals:
            mean_v = np.mean(vals)
            status = "PASS" if mean_v >= thresh else "FAIL"
            pr(f"  {label} ≥{thresh:+.2f}: {status} (mean={mean_v:+.4f})")
    vals_uni = all_sim_d.get("D_UNIFIED", [])
    if vals_uni:
        mu = np.mean(vals_uni)
        pr(f"  UNIFIED ≥+0.02: {'PASS' if mu >= 0.02 else 'FAIL'} (mean={mu:+.4f})")
    vals_nomje = all_sim_d.get("D_noMJE", [])
    if vals_nomje:
        mu = np.mean(vals_nomje)
        pr(f"  noMJE (info): mean={mu:+.4f}")

    # Save summary
    os.makedirs(result_root, exist_ok=True)
    with open(os.path.join(result_root, "summary.txt"), "w") as f:
        f.write("\n".join(summary_lines))

    # Save JSON
    json_data = {}
    for tname, info in all_results.items():
        json_data[tname] = {
            "n_pass": info["n_pass"],
            "results": {str(k): v for k, v in info["results"].items()},
        }
    with open(os.path.join(result_root, "results.json"), "w") as f:
        json.dump(json_data, f, indent=2, default=str)

    return {
        "config": config_name,
        "success_rate": rate,
        "total_pass": total_pass,
        "total_done": total_done,
        "orig_pass": orig_pass,
        "sim_deltas": {k: float(np.mean(v)) if v else None for k, v in all_sim_d.items()},
        "human_deltas": {k: float(np.mean(v)) if v else None for k, v in all_human_d.items()},
        "per_task": per_task,
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=None,
                        help="Which configs to run, e.g. S_tail C_notail")
    parser.add_argument("--num_demos", type=int, default=20)
    args = parser.parse_args()
    global NUM_DEMOS
    NUM_DEMOS = args.num_demos

    RESULT_BASE = os.path.join(SCRIPTS_DIR, "result", "test_6config")
    os.makedirs(RESULT_BASE, exist_ok=True)

    configs = [
        ("S_tail",    "S",  True),
        ("S_notail",  "S",  False),
        ("C_tail",    "C",  True),
        ("C_notail",  "C",  False),
        ("SC_tail",   "SC", True),
        ("SC_notail", "SC", False),
    ]

    if args.configs:
        configs = [(name, tier, tail) for name, tier, tail in configs if name in args.configs]

    all_config_results = {}
    t0_all = time.time()

    for config_name, tier_name, use_tail in configs:
        result_root = os.path.join(RESULT_BASE, config_name)
        res = run_config(config_name, tier_name, use_tail, result_root)
        all_config_results[config_name] = res

    total_elapsed = time.time() - t0_all

    # ── Cross-config comparison ──
    print(f"\n{'='*110}")
    print(f"  CROSS-CONFIG COMPARISON  (total time: {total_elapsed:.0f}s = {total_elapsed/60:.1f}min)")
    print(f"{'='*110}")
    print(f"  {'Config':<14} {'Succ%':>6} {'Orig%':>6} | {'D_UNI':>8} {'D_HJL':>8} {'D_MJE':>8} {'D_SOAq':>8} {'D_SOAx':>8} {'D_EEA':>8} {'D_noMJE':>8}")
    print(f"  {'-'*100}")
    for cname in [c[0] for c in configs]:
        if cname not in all_config_results:
            continue
        r = all_config_results[cname]
        def f(k): return f"{r['sim_deltas'][k]:+8.4f}" if r['sim_deltas'].get(k) is not None else f"{'N/A':>8}"
        orig_rate = 100 * r['orig_pass'] / max(1, r['total_done'])
        print(f"  {cname:<14} {r['success_rate']:>5.1f}% {orig_rate:>5.1f}% | {f('D_UNIFIED')} {f('D_HJL')} {f('D_MJE')} {f('D_SOAq')} {f('D_SOAx')} {f('D_EEA')} {f('D_noMJE')}")

    # Save cross-config summary
    with open(os.path.join(RESULT_BASE, "cross_config_summary.json"), "w") as f:
        json.dump(all_config_results, f, indent=2, default=str)

    print(f"\n  Results saved to: {RESULT_BASE}")


if __name__ == "__main__":
    main()
