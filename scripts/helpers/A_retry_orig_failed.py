#!/usr/bin/env python3
"""
Retry failed original demo replays and build orig_new.

1. Copy successful demos from orig/ to orig_new/
2. Retry failed demos up to 10 times each (parallel 10)
3. Store all results (success or final failure) in orig_new/
4. Compute human-likeness metrics for all demos (batched by task)
5. Save orig_new_results.json
"""

import argparse, json, os, sys, shutil, subprocess, time
import numpy as np

PYTHON = sys.executable
SCRIPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

TASK_MAP = {
    "KS3": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KS4": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KS8": "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LR1": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LR2a": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LR2b": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LR5": "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LR6": "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "SS1": "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
}

DATASET_ROOT = os.path.join(SCRIPT_DIR, '..', 'libero', 'datasets', 'libero_10')
SUITE = "libero_10"
ALL_TASKS = ["KS3", "KS4", "KS6", "KS8", "LR1", "LR2a", "LR2b", "LR5", "LR6", "SS1"]


def get_hdf5(task_short):
    return os.path.join(DATASET_ROOT, f"{TASK_MAP[task_short]}_demo.hdf5")


def get_demo_dir(base_dir, task_short, demo_idx):
    return os.path.join(base_dir, SUITE, f"{TASK_MAP[task_short]}_demo",
                        "humanized_demo", f"demo_{demo_idx:02d}")


def check_success(demo_dir, demo_idx):
    sf = os.path.join(demo_dir, f"success_demo_{demo_idx}.txt")
    if not os.path.exists(sf):
        return False
    with open(sf) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=")[1].strip() == "True"
    return False


def replay_one_attempt(task_short, demo_idx, out_dir):
    """Run a single replay attempt. Returns True if successful."""
    hdf5 = get_hdf5(task_short)
    cmd = [
        PYTHON, "A_libero_joint_replay.py",
        "--hdf5", hdf5,
        "--suite", SUITE,
        "--demo_idx", str(demo_idx),
        "--control_freq", "20",
        "--speed", "1.0",
        "--out_success_dir", out_dir,
        "--no_save_views",
        "--collect_obs",
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                       cwd=SCRIPT_DIR)
    except subprocess.TimeoutExpired:
        return False
    return check_success(out_dir, demo_idx)


def retry_failed_demo(task_short, demo_idx, final_dir, tmp_dir, max_retries):
    """Retry a failed demo up to max_retries. Returns (success, n_attempts)."""
    tag = f"{task_short}_d{demo_idx}"
    for attempt in range(1, max_retries + 1):
        attempt_dir = os.path.join(tmp_dir, f"{tag}_att{attempt}")
        os.makedirs(attempt_dir, exist_ok=True)

        ok = replay_one_attempt(task_short, demo_idx, attempt_dir)
        if ok:
            # Move successful attempt to final_dir
            if os.path.exists(final_dir):
                shutil.rmtree(final_dir)
            shutil.copytree(attempt_dir, final_dir)
            print(f"  [{tag}] SUCCESS attempt {attempt}/{max_retries}", flush=True)
            return True, attempt
        print(f"  [{tag}] attempt {attempt}/{max_retries} failed", flush=True)

    # All failed → copy last attempt
    last = os.path.join(tmp_dir, f"{tag}_att{max_retries}")
    if os.path.exists(last):
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)
        shutil.copytree(last, final_dir)
    print(f"  [{tag}] FAILED after {max_retries} attempts", flush=True)
    return False, max_retries


def compute_metrics_batch(task_short, demo_indices, base_dir):
    """Compute metrics for multiple demos of one task (reuses one env)."""
    import mujoco
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs.env_wrapper import ControlEnv
    sys.path.insert(0, SCRIPT_DIR)
    from A_human_likeness_evaluate import (
        evaluate_trajectory, unwrap_mujoco, METRIC_KEYS
    )

    task_full = TASK_MAP[task_short]
    B = get_benchmark(SUITE)()
    task_idx = B.get_task_names().index(task_full)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl_path, robots=["Panda"],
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
        demo_dir = get_demo_dir(base_dir, task_short, di)
        npz_path = os.path.join(demo_dir, "humanized_sim.npz")
        if not os.path.exists(npz_path):
            continue
        try:
            npz_data = np.load(npz_path, allow_pickle=True)
            joint_states_sim = npz_data["joint_states_sim"]
            raw, norm, unified, unified_noMJE, diag = evaluate_trajectory(
                joint_states_sim, model, data, shoulder_id, elbow_id,
                wrist_id, qpos_adrs, dt, label=f"{task_short}_d{di}"
            )
            m = {}
            for k in METRIC_KEYS:
                m[f"m_{k}"] = float(np.mean(norm[k]))
            m["unified_score"] = float(np.mean(unified))
            m["unified_noMJE"] = float(np.mean(unified_noMJE))
            results[di] = m
        except Exception as e:
            print(f"  [WARN] Metrics {task_short}_d{di}: {e}", flush=True)

    env.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_dir", default="result/orig")
    ap.add_argument("--out_dir", default="result/orig_new")
    ap.add_argument("--tmp_dir", default="result/tmp")
    ap.add_argument("--max_retries", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--skip_copy", action="store_true")
    ap.add_argument("--skip_retry", action="store_true")
    ap.add_argument("--skip_metrics", action="store_true")
    args = ap.parse_args()

    orig_dir = os.path.join(SCRIPT_DIR, args.orig_dir)
    out_dir = os.path.join(SCRIPT_DIR, args.out_dir)
    tmp_dir = os.path.join(SCRIPT_DIR, args.tmp_dir)

    # Load orig results
    with open(os.path.join(orig_dir, "orig_results.json")) as f:
        orig_results = json.load(f)

    successful = [r for r in orig_results if r["success"]]
    failed = [r for r in orig_results if not r["success"]]
    print(f"[Info] Loaded {len(orig_results)} entries: "
          f"{len(successful)} success, {len(failed)} failed")

    # ── Phase 1: Copy successful demos ──
    if not args.skip_copy:
        print(f"\n{'='*60}")
        print(f"Phase 1: Copying {len(successful)} successful demos")
        print(f"{'='*60}")
        copied = 0
        for r in successful:
            src = get_demo_dir(orig_dir, r["task"], r["demo"])
            dst = get_demo_dir(out_dir, r["task"], r["demo"])
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(src):
                shutil.copytree(src, dst)
                copied += 1
        print(f"  Copied {copied} demos (skipped {len(successful)-copied} existing)")

    # ── Phase 2: Retry failed demos in parallel ──
    if not args.skip_retry and failed:
        print(f"\n{'='*60}")
        print(f"Phase 2: Retrying {len(failed)} failed demos "
              f"(max_retries={args.max_retries}, parallel={args.parallel})")
        print(f"{'='*60}")
        os.makedirs(tmp_dir, exist_ok=True)

        # Group failed by task for display
        from collections import defaultdict
        by_task = defaultdict(list)
        for r in failed:
            by_task[r["task"]].append(r["demo"])
        for t in sorted(by_task):
            print(f"  {t}: {len(by_task[t])} failed demos")

        # Launch parallel retries using subprocess workers
        # Each worker handles one failed demo with up to max_retries attempts
        import concurrent.futures
        retry_results = {}

        def do_retry(entry):
            task, demo = entry["task"], entry["demo"]
            final = get_demo_dir(out_dir, task, demo)
            return (task, demo, *retry_failed_demo(
                task, demo, final, tmp_dir, args.max_retries))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futs = [pool.submit(do_retry, e) for e in failed]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    task, demo, ok, att = fut.result()
                    retry_results[(task, demo)] = (ok, att)
                except Exception as e:
                    print(f"  [ERROR] {e}", flush=True)

        n_fixed = sum(1 for v in retry_results.values() if v[0])
        print(f"\n  Fixed {n_fixed}/{len(failed)} previously-failed demos")
    else:
        retry_results = {}

    # ── Phase 3: Build results JSON ──
    print(f"\n{'='*60}")
    print("Phase 3: Building orig_new_results.json")
    print(f"{'='*60}")

    new_results = []
    for r in orig_results:
        entry = {"task": r["task"], "demo": r["demo"], "tag": r["tag"]}
        if r["success"]:
            entry["success"] = True
            entry["retries"] = r.get("retries", 1)
            entry["was_orig_success"] = True
        else:
            key = (r["task"], r["demo"])
            if key in retry_results:
                ok, att = retry_results[key]
                entry["success"] = ok
                entry["retries"] = att
            else:
                dd = get_demo_dir(out_dir, r["task"], r["demo"])
                entry["success"] = check_success(dd, r["demo"])
                entry["retries"] = r.get("retries", 0)
            entry["was_orig_success"] = False
        new_results.append(entry)

    n_new = sum(1 for r in new_results if r["success"])
    print(f"  Success: {len(successful)} → {n_new}/{len(new_results)}")

    # Save without metrics first
    out_json = os.path.join(out_dir, "orig_new_results.json")
    with open(out_json, "w") as f:
        json.dump(new_results, f, indent=2)

    # ── Phase 4: Compute metrics (batched per task) ──
    if not args.skip_metrics:
        print(f"\n{'='*60}")
        print("Phase 4: Computing human-likeness metrics (per task)")
        print(f"{'='*60}")

        # Index new_results by (task, demo)
        idx_map = {}
        for i, r in enumerate(new_results):
            idx_map[(r["task"], r["demo"])] = i

        for ts in ALL_TASKS:
            demos = [r["demo"] for r in new_results if r["task"] == ts]
            t0 = time.time()
            print(f"  [{ts}] Evaluating {len(demos)} demos...", flush=True)

            task_metrics = compute_metrics_batch(ts, demos, out_dir)
            for di, m in task_metrics.items():
                idx = idx_map[(ts, di)]
                new_results[idx]["metrics_sim"] = m

            dt = time.time() - t0
            print(f"  [{ts}] Done ({len(task_metrics)}/{len(demos)} computed, "
                  f"{dt:.0f}s)", flush=True)

        with open(out_json, "w") as f:
            json.dump(new_results, f, indent=2)
        print(f"\n  Saved {out_json}")

    # ── Summary ──
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    n_final = sum(1 for r in new_results if r["success"])
    print(f"  Original: {len(successful)}/{len(orig_results)} "
          f"({100*len(successful)/len(orig_results):.1f}%)")
    print(f"  Orig_new: {n_final}/{len(new_results)} "
          f"({100*n_final/len(new_results):.1f}%)")

    print(f"\n  Per-task:")
    for t in ALL_TASKS:
        o = sum(1 for r in orig_results if r["task"] == t and r["success"])
        n = sum(1 for r in new_results if r["task"] == t and r["success"])
        total = sum(1 for r in new_results if r["task"] == t)
        print(f"    {t:5s}: {o:2d}/{total} → {n:2d}/{total}")

    print("\nDone!")


if __name__ == "__main__":
    main()
