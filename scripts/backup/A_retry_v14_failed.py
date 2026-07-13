#!/usr/bin/env python3
"""
A_retry_v14_failed.py
=====================
1. Retry V14 failed demos up to N more times (parallel replay)
2. Recompute metrics for newly-successful demos
3. Update v14_results.json
4. Generate comparison_videos (orig old succeed & v14 fail)
5. Generate comparison_videos_new (orig_new succeed & v14 fail)
6. Full 8-way comparison report

Usage:
    python A_retry_v14_failed.py --max_retries 10 --parallel 10
"""

import argparse, json, os, subprocess, sys, time, shutil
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
SUITE = "libero_10"
DATASET_DIR = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets", "libero_10")

V14_ROOT = os.path.join(SCRIPTS_DIR, "result", "v14_test", "v14")
V14_JSON = os.path.join(SCRIPTS_DIR, "result", "v14_test", "v14_results.json")
ORIG_DIR = os.path.join(SCRIPTS_DIR, "result", "orig")
ORIG_JSON = os.path.join(SCRIPTS_DIR, "result", "v12_test", "orig_eval_results.json")
ORIGNEW_JSON = os.path.join(SCRIPTS_DIR, "result", "orig_new", "orig_new_results.json")
TMP_DIR = os.path.join(SCRIPTS_DIR, "result", "tmp", "v14_retry")

REPLAY_ARGS = [
    "--kp_overshoot", "3.5",
    "--clip_margin", "200",
    "--inner_kp", "120",
    "--use_feedforward",
    "--per_joint_lead",
    "--init_humanized_pose",
    "--per_joint_kp",
    "--substep_interp", "5",
]


def hdf5_path(task_short):
    return os.path.join(DATASET_DIR, f"{TASK_MAP[task_short]}_demo.hdf5")


def v14_paths(task_short, demo_idx):
    """Return dict of V14 file paths for a demo."""
    full = TASK_MAP[task_short]
    dd = f"demo_{demo_idx:02d}"
    task_dir = os.path.join(V14_ROOT, SUITE, f"{full}_demo")
    hum_dir = os.path.join(task_dir, "humanized_demo", dd)
    return {
        "hum_dir":    hum_dir,
        "humanized":  os.path.join(hum_dir, "humanized.npz"),
        "sim":        os.path.join(hum_dir, "humanized_sim.npz"),
        "success":    os.path.join(hum_dir, f"success_demo_{demo_idx}.txt"),
        "video":      os.path.join(task_dir, "video", f"{dd}_replay_joint.mp4"),
        "eval_dir":   os.path.join(task_dir, "eval", dd),
    }


def orig_paths(task_short, demo_idx):
    full = TASK_MAP[task_short]
    dd = f"demo_{demo_idx:02d}"
    task_dir = os.path.join(ORIG_DIR, SUITE, f"{full}_demo")
    hum_dir = os.path.join(task_dir, "humanized_demo", dd)
    return {
        "sim":   os.path.join(hum_dir, "humanized_sim.npz"),
        "video": os.path.join(task_dir, "video", f"{dd}_replay_joint.mp4"),
    }


def check_success(filepath):
    if not os.path.isfile(filepath):
        return False
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return False


def replay_one(task_short, demo_idx, hum_dir, humanized_npz, video_path):
    """Run one replay attempt. Returns True on success."""
    cmd = [
        PYTHON, "A_libero_joint_replay.py",
        "--hdf5", hdf5_path(task_short),
        "--suite", SUITE,
        "--demo_idx", str(demo_idx),
        "--control_freq", "20",
        "--humanized_npz", humanized_npz,
        "--out_video", video_path,
        "--out_success_dir", hum_dir,
        "--collect_obs",
    ] + REPLAY_ARGS
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       cwd=SCRIPTS_DIR)
    except subprocess.TimeoutExpired:
        return False
    sf = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
    return check_success(sf)


def retry_demo(task_short, demo_idx, max_retries):
    """Retry a failed V14 demo. Returns (success, n_attempts)."""
    p = v14_paths(task_short, demo_idx)
    tag = f"{task_short}_d{demo_idx}"

    if not os.path.isfile(p["humanized"]):
        print(f"  [{tag}] SKIP: no humanized.npz", flush=True)
        return False, 0

    for attempt in range(1, max_retries + 1):
        ok = replay_one(task_short, demo_idx,
                        p["hum_dir"], p["humanized"], p["video"])
        if ok:
            print(f"  [{tag}] SUCCESS attempt {attempt}/{max_retries}", flush=True)
            return True, attempt
        print(f"  [{tag}] attempt {attempt}/{max_retries} failed", flush=True)

    print(f"  [{tag}] FAILED after {max_retries} attempts", flush=True)
    return False, max_retries


def compute_metrics_batch(task_short, demo_indices):
    """Compute HL metrics for given demos of one task."""
    import mujoco
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs.env_wrapper import ControlEnv
    sys.path.insert(0, SCRIPTS_DIR)
    from A_human_likeness_evaluate import evaluate_trajectory, unwrap_mujoco, METRIC_KEYS

    full = TASK_MAP[task_short]
    B = get_benchmark(SUITE)()
    task_idx = B.get_task_names().index(full)
    bddl = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl, robots=["Panda"],
        controller="JOINT_POSITION", has_renderer=False,
        use_camera_obs=False, horizon=1000, ignore_done=True,
        hard_reset=True,
    )
    sim = env.sim
    model, data = unwrap_mujoco(sim)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2")
    elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link4")
    wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link6")
    arm_names = [f"robot0_joint{i}" for i in range(1, 8)]
    qpos_adrs = [model.joint(n).qposadr[0] for n in arm_names]
    dt = 1.0 / 20.0

    results = {}
    for di in demo_indices:
        p = v14_paths(task_short, di)
        if not os.path.isfile(p["sim"]):
            continue
        try:
            npz = np.load(p["sim"], allow_pickle=True)
            js = npz["joint_states_sim"]
            raw, norm, unified, unified_noMJE, _ = evaluate_trajectory(
                js, model, data, shoulder_id, elbow_id, wrist_id,
                qpos_adrs, dt, label=f"{task_short}_d{di}")
            m = {}
            for k in METRIC_KEYS:
                m[f"m_{k}"] = float(np.mean(norm[k]))
            m["unified_score"] = float(np.mean(unified))
            m["unified_noMJE"] = float(np.mean(unified_noMJE))
            results[di] = m
        except Exception as e:
            print(f"  [WARN] metrics {task_short}_d{di}: {e}", flush=True)

    env.close()
    return results


def generate_comparison_videos(v14_results, label, out_dir, filter_json_path):
    """Generate comparison videos for demos where filter succeeded but V14 failed."""
    # Load filter set (orig or orig_new)
    with open(filter_json_path) as f:
        filter_data = json.load(f)
    filter_success = set()
    for e in filter_data:
        if e.get("success"):
            filter_success.add((e["task"], e["demo"]))

    v14_failed = set()
    for e in v14_results:
        if not e.get("success"):
            v14_failed.add((e["task"], e["demo"]))

    # Demos where filter succeeded but v14 failed
    target = sorted(v14_failed & filter_success)
    if not target:
        print(f"  No demos to compare for {label}")
        return

    print(f"  Generating {len(target)} comparison videos → {out_dir}")
    os.makedirs(out_dir, exist_ok=True)

    # Build batch JSON
    batch = []
    for task, demo in target:
        op = orig_paths(task, demo)
        vp = v14_paths(task, demo)
        entry = {
            "task": task,
            "demo": demo,
            "task_name": TASK_MAP[task],
            "orig_sim": op["sim"],
            "orig_vid": op["video"],
            "hum_sims": [vp["sim"]],
            "hum_vids": [vp["video"]],
            "hum_npzs": [vp["humanized"]],
            "labels": ["v14"],
        }
        batch.append(entry)

    batch_json = os.path.join(out_dir, f"_batch_{label}.json")
    with open(batch_json, "w") as f:
        json.dump(batch, f, indent=2)

    cmd = [
        PYTHON, "A_compare_video.py",
        "--batch_json", batch_json,
        "--out_dir", out_dir,
    ]
    ret = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True, timeout=3600)
    if ret.returncode != 0:
        print(f"  [WARN] compare_video returned {ret.returncode}")
        if ret.stderr:
            print(ret.stderr[-500:])
    print(f"  Done: {out_dir}")


def generate_report(v14_results):
    """Generate full 8-way comparison report."""
    # Load all result sets
    result_files = {
        "Original":     ORIG_JSON,
        "Orig_new":     ORIGNEW_JSON,
        "V11_baseline": os.path.join(SCRIPTS_DIR, "result", "v11_p3lead50_lag20_fix1", "v11_results.json"),
        "V11_p3":       os.path.join(SCRIPTS_DIR, "result", "v11_p3lead50_lag20_fix1", "test_results.json"),
        "V12":          os.path.join(SCRIPTS_DIR, "result", "v12_test", "v12_results_updated.json"),
        "V13":          os.path.join(SCRIPTS_DIR, "result", "v13_test", "v13_results.json"),
        "V15":          os.path.join(SCRIPTS_DIR, "result", "v15_test", "v15_results.json"),
    }
    all_data = {}
    for name, path in result_files.items():
        if os.path.isfile(path):
            with open(path) as f:
                all_data[name] = json.load(f)
        else:
            print(f"  [WARN] Missing: {path}")
    all_data["V14"] = v14_results

    versions = ["Original", "Orig_new", "V11_baseline", "V11_p3", "V12", "V13", "V14", "V15"]
    versions = [v for v in versions if v in all_data]
    metric_keys = ["m_HJL", "m_MJE", "m_SOAq", "m_SOAx", "m_EEA"]
    score_keys = ["unified_score", "unified_noMJE"]
    all_keys = metric_keys + score_keys

    def avg(lst): return float(np.mean(lst)) if lst else 0.0

    lines = []
    lines.append("=" * 100)
    lines.append("FULL 8-WAY COMPARISON REPORT (V14 updated with retries)")
    lines.append("=" * 100)
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # ── Per-task success rates ──
    lines.append("-" * 100)
    lines.append("PER-TASK SUCCESS RATE")
    lines.append("-" * 100)
    header = f"{'Task':8s}"
    for v in versions:
        header += f" {v:>12s}"
    lines.append(header)
    lines.append("-" * 100)

    totals = {v: 0 for v in versions}
    counts = {v: 0 for v in versions}
    for t in ALL_TASKS:
        row = f"{t:8s}"
        for v in versions:
            data = all_data[v]
            n_task = sum(1 for e in data if e["task"] == t)
            n_ok = sum(1 for e in data if e["task"] == t and e.get("success"))
            totals[v] += n_ok
            counts[v] += n_task
            row += f" {n_ok:>4d}/{n_task:<4d}   "
        lines.append(row)

    row = f"{'TOTAL':8s}"
    for v in versions:
        pct = 100 * totals[v] / counts[v] if counts[v] else 0
        row += f" {totals[v]:>4d}/{counts[v]:<4d}   "
    lines.append("-" * 100)
    lines.append(row)

    row = f"{'SR%':8s}"
    for v in versions:
        pct = 100 * totals[v] / counts[v] if counts[v] else 0
        row += f" {pct:>10.1f}%  "
    lines.append(row)

    # ── Metric averages (success only) ──
    lines.append("")
    lines.append("-" * 100)
    lines.append("METRIC AVERAGES (successful demos only)")
    lines.append("-" * 100)

    for mk in all_keys:
        row = f"{mk:20s}"
        for v in versions:
            vals = []
            for e in all_data[v]:
                if e.get("success") and "metrics_sim" in e:
                    val = e["metrics_sim"].get(mk)
                    if val is not None:
                        vals.append(val)
            row += f" {avg(vals):>10.4f}  "
        lines.append(row)

    # ── Combined Score: SR * unified_score ──
    lines.append("")
    lines.append("-" * 100)
    lines.append("COMBINED SCORES")
    lines.append("-" * 100)

    for v in versions:
        sr = totals[v] / counts[v] if counts[v] else 0
        uni_vals = []
        noMJE_vals = []
        for e in all_data[v]:
            if e.get("success") and "metrics_sim" in e:
                u = e["metrics_sim"].get("unified_score")
                n = e["metrics_sim"].get("unified_noMJE")
                if u is not None: uni_vals.append(u)
                if n is not None: noMJE_vals.append(n)
        uni_avg = avg(uni_vals)
        noMJE_avg = avg(noMJE_vals)
        sxu = sr * uni_avg
        sxn = sr * noMJE_avg
        lines.append(f"  {v:15s}: SR={sr:.4f}  UNI={uni_avg:.4f}  noMJE={noMJE_avg:.4f}  "
                      f"SxU={sxu:.4f}  SxN={sxn:.4f}")

    # ── Per-task metric breakdown ──
    lines.append("")
    lines.append("-" * 100)
    lines.append("PER-TASK UNIFIED SCORE (successful demos)")
    lines.append("-" * 100)
    header = f"{'Task':8s}"
    for v in versions:
        header += f" {v:>12s}"
    lines.append(header)
    lines.append("-" * 100)

    for t in ALL_TASKS:
        row = f"{t:8s}"
        for v in versions:
            vals = []
            for e in all_data[v]:
                if e["task"] == t and e.get("success") and "metrics_sim" in e:
                    u = e["metrics_sim"].get("unified_score")
                    if u is not None:
                        vals.append(u)
            row += f" {avg(vals):>10.4f}  "
        lines.append(row)

    # ── V14 retry summary ──
    lines.append("")
    lines.append("-" * 100)
    lines.append("V14 RETRY DETAIL")
    lines.append("-" * 100)
    orig_failed_count = sum(1 for e in v14_results
                            if not e.get("success") and e.get("retries", 0) <= 10)
    new_failed_count = sum(1 for e in v14_results if not e.get("success"))
    lines.append(f"  Before retries: 452/500 (from v14_results.json, 48 failed at retries<=10)")
    n_ok = sum(1 for e in v14_results if e.get("success"))
    lines.append(f"  After  retries: {n_ok}/500")
    lines.append(f"  Still failing:  {500 - n_ok}")

    still_failing = [(e["task"], e["demo"]) for e in v14_results if not e.get("success")]
    if still_failing:
        from collections import defaultdict
        by_task = defaultdict(list)
        for t, d in still_failing:
            by_task[t].append(d)
        for t in sorted(by_task):
            demos = sorted(by_task[t])
            lines.append(f"    {t}: {', '.join(f'd{d}' for d in demos)}")

    report_text = "\n".join(lines)
    report_path = os.path.join(SCRIPTS_DIR, "result", "tmp", "comparison_8way_v14retry.txt")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\n  Report saved: {report_path}")
    print(report_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_retries", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--skip_retry", action="store_true")
    ap.add_argument("--skip_metrics", action="store_true")
    ap.add_argument("--skip_videos", action="store_true")
    ap.add_argument("--skip_report", action="store_true")
    args = ap.parse_args()

    # Load current V14 results
    with open(V14_JSON) as f:
        v14_results = json.load(f)

    failed = [e for e in v14_results if not e.get("success")]
    n_ok = sum(1 for e in v14_results if e.get("success"))
    print(f"[Info] V14 results: {n_ok}/{len(v14_results)} success, {len(failed)} failed")

    # ═══ Phase 1: Retry failed demos ═══
    if not args.skip_retry and failed:
        print(f"\n{'='*60}")
        print(f"Phase 1: Retrying {len(failed)} failed V14 demos "
              f"(max_retries={args.max_retries}, parallel={args.parallel})")
        print(f"{'='*60}")
        os.makedirs(TMP_DIR, exist_ok=True)

        from collections import defaultdict
        by_task = defaultdict(list)
        for e in failed:
            by_task[e["task"]].append(e["demo"])
        for t in sorted(by_task):
            print(f"  {t}: {sorted(by_task[t])}")

        retry_results = {}

        def do_retry(entry):
            return (entry["task"], entry["demo"],
                    *retry_demo(entry["task"], entry["demo"], args.max_retries))

        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futs = [pool.submit(do_retry, e) for e in failed]
            for fut in as_completed(futs):
                try:
                    task, demo, ok, att = fut.result()
                    retry_results[(task, demo)] = (ok, att)
                except Exception as e:
                    print(f"  [ERROR] {e}", flush=True)

        n_fixed = sum(1 for v in retry_results.values() if v[0])
        print(f"\n  Fixed {n_fixed}/{len(failed)} previously-failed demos")

        # Update results
        idx_map = {(e["task"], e["demo"]): i for i, e in enumerate(v14_results)}
        for (task, demo), (ok, att) in retry_results.items():
            idx = idx_map[(task, demo)]
            if ok:
                v14_results[idx]["success"] = True
            old_retries = v14_results[idx].get("retries", 10)
            v14_results[idx]["retries"] = old_retries + att

        n_ok = sum(1 for e in v14_results if e.get("success"))
        print(f"  V14 success: {n_ok}/{len(v14_results)}")

        # Save intermediate
        with open(V14_JSON, "w") as f:
            json.dump(v14_results, f, indent=2)
        print(f"  Saved {V14_JSON}")
    else:
        print("  Skipping retries")

    # ═══ Phase 2: Recompute metrics for newly-successful demos ═══
    if not args.skip_metrics:
        print(f"\n{'='*60}")
        print("Phase 2: Recomputing metrics for demos needing update")
        print(f"{'='*60}")

        # Find demos that need metric recomputation
        # (newly successful or missing metrics)
        idx_map = {(e["task"], e["demo"]): i for i, e in enumerate(v14_results)}
        need_metrics = {}
        for e in v14_results:
            if not e.get("metrics_sim"):
                need_metrics.setdefault(e["task"], []).append(e["demo"])

        if need_metrics:
            for ts in ALL_TASKS:
                demos = need_metrics.get(ts, [])
                if not demos:
                    continue
                print(f"  [{ts}] Computing metrics for {len(demos)} demos...", flush=True)
                t0 = time.time()
                task_metrics = compute_metrics_batch(ts, demos)
                for di, m in task_metrics.items():
                    idx = idx_map[(ts, di)]
                    v14_results[idx]["metrics_sim"] = m
                print(f"  [{ts}] Done ({len(task_metrics)}/{len(demos)}, "
                      f"{time.time()-t0:.0f}s)", flush=True)

            with open(V14_JSON, "w") as f:
                json.dump(v14_results, f, indent=2)
            print(f"  Saved {V14_JSON}")
        else:
            print("  All demos already have metrics")

    # ═══ Phase 3: Comparison videos (orig old succeed, v14 fail) ═══
    if not args.skip_videos:
        print(f"\n{'='*60}")
        print("Phase 3: Comparison videos (orig succeed & v14 fail)")
        print(f"{'='*60}")
        cv_dir = os.path.join(SCRIPTS_DIR, "result", "v14_test", "comparison_videos")
        generate_comparison_videos(v14_results, "orig_old", cv_dir, ORIG_JSON)

        print(f"\n{'='*60}")
        print("Phase 4: Comparison videos_new (orig_new succeed & v14 fail)")
        print(f"{'='*60}")
        cvn_dir = os.path.join(SCRIPTS_DIR, "result", "v14_test", "comparison_videos_new")
        generate_comparison_videos(v14_results, "orig_new", cvn_dir, ORIGNEW_JSON)

    # ═══ Phase 4: Full 8-way report ═══
    if not args.skip_report:
        print(f"\n{'='*60}")
        print("Phase 5: Full 8-way comparison report")
        print(f"{'='*60}")
        generate_report(v14_results)

    # ═══ Summary ═══
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    n_ok = sum(1 for e in v14_results if e.get("success"))
    print(f"  V14: {n_ok}/{len(v14_results)} ({100*n_ok/len(v14_results):.1f}%)")
    for t in ALL_TASKS:
        ok = sum(1 for e in v14_results if e["task"] == t and e.get("success"))
        total = sum(1 for e in v14_results if e["task"] == t)
        print(f"    {t:5s}: {ok:2d}/{total}")
    print("\nDone!")


if __name__ == "__main__":
    main()
