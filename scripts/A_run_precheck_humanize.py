#!/usr/bin/env python3
# A_run_precheck_humanize.py
# ──────────────────────────────────────────────────────────────
# Two-phase pipeline for KS4, KS6, LR1:
#   Phase 1 (Pre-check): Replay original demos in parallel
#            - Kp=2.5, collect_obs for TCP pos/ori analysis
#            - Video saved, retry up to 3× per demo, try next demo on fail
#   Phase 2 (Humanize):  If all 3 pre-checks pass, run full humanized
#            pipeline (preprocess + replay + eval) via A_projector_check_task.py
# ──────────────────────────────────────────────────────────────

import argparse
import os
import sys
import time
import shutil
import subprocess
import tempfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
DATASETS_ROOT = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets")

# ── Task definitions ──
TASKS = {
    "KS4": {
        "hdf5": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5",
        "task_pattern": "KITCHEN_SCENE4_*",
    },
    "KS6": {
        "hdf5": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo.hdf5",
        "task_pattern": "KITCHEN_SCENE6_*",
    },
    "LR1": {
        "hdf5": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo.hdf5",
        "task_pattern": "LIVING_ROOM_SCENE1_*",
    },
}

# ── Best humanization parameters ──
HUMANIZE_PARAMS = {
    "w_ori": 0.0,
    "approach_ori_boost": 8.0,
    "approach_elbow_damp": 0.8,
    "ori_weight": 1.0,
    "ori_weight_antijerk": 0.5,
    "tail_fraction": 0.05,
    "tail_blend_max": 0.7,
    "speed_thresh_frac": 0.25,
    "gripper_lead": 10,
    "gripper_lag": 5,
    "blend_deadzone": 0.15,
}


def parse_success_file(path):
    info = {}
    if not os.path.isfile(path):
        return info
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" not in line or line.startswith("#"):
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if val in ("True", "true"):
                val = True
            elif val in ("False", "false"):
                val = False
            info[key] = val
    return info


# ═══════════════════════════════════════════════════════════════
#  Phase 1: Pre-check — original demo replay
# ═══════════════════════════════════════════════════════════════

def precheck_single_task(task_key, suite, kp_overshoot, out_dir, max_demo_search=5):
    """Try original demo replay for a task. Returns dict with results."""
    task = TASKS[task_key]
    hdf5 = os.path.join(DATASETS_ROOT, suite, task["hdf5"])
    task_out = os.path.join(out_dir, task_key)
    os.makedirs(task_out, exist_ok=True)

    result = {
        "task_key": task_key,
        "success": False,
        "demo_idx": None,
        "step": None,
        "npz_path": None,
        "video_path": None,
        "attempts_log": [],
    }

    for demo_idx in range(max_demo_search):
        demo_dir = os.path.join(task_out, f"demo_{demo_idx}")
        os.makedirs(demo_dir, exist_ok=True)
        video_path = os.path.join(demo_dir, f"precheck_demo_{demo_idx}.mp4")

        for attempt in range(1, 4):  # 3 retries per demo
            attempt_dir = os.path.join(demo_dir, f"attempt_{attempt}")
            os.makedirs(attempt_dir, exist_ok=True)

            cmd = [
                PYTHON, os.path.join(SCRIPTS_DIR, "A_libero_joint_replay.py"),
                "--hdf5", hdf5,
                "--suite", suite,
                "--demo_idx", str(demo_idx),
                "--control_freq", "20",
                "--kp_overshoot", str(kp_overshoot),
                "--out_video", video_path,
                "--out_success_dir", attempt_dir,
                "--no_save_views",
                "--collect_obs",
            ]

            log_tag = f"{task_key} demo_{demo_idx} attempt_{attempt}"
            try:
                t0 = time.time()
                ret = subprocess.run(
                    cmd, cwd=SCRIPTS_DIR,
                    capture_output=True, text=True, timeout=600)
                dt = time.time() - t0

                success_file = os.path.join(attempt_dir, f"success_demo_{demo_idx}.txt")
                npz_file = os.path.join(attempt_dir, "humanized_sim.npz")
                info = parse_success_file(success_file)
                ok = info.get("task_success", False) is True
                step = info.get("task_success_step", None)

                result["attempts_log"].append(
                    f"  {log_tag}: {'OK' if ok else 'FAIL'} ({dt:.0f}s)"
                    + (f" step={step}" if ok else ""))

                if ok:
                    # Copy npz to stable location
                    final_npz = os.path.join(task_out, f"precheck_demo_{demo_idx}.npz")
                    if os.path.isfile(npz_file):
                        shutil.copy2(npz_file, final_npz)
                    result["success"] = True
                    result["demo_idx"] = demo_idx
                    result["step"] = step
                    result["npz_path"] = final_npz
                    result["video_path"] = video_path
                    return result

            except subprocess.TimeoutExpired:
                result["attempts_log"].append(f"  {log_tag}: TIMEOUT")
            except Exception as e:
                result["attempts_log"].append(f"  {log_tag}: ERROR: {e}")

        result["attempts_log"].append(f"  {task_key} demo_{demo_idx}: FAILED 3/3 attempts")

    return result


def compute_tcp_analysis(npz_path, hdf5_path, demo_idx, suite):
    """Compute TCP pos/ori comparison between demo and sim from saved npz."""
    import mujoco
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    d = np.load(npz_path)
    q_demo = d["joint_states_demo"]  # (T, 7)
    q_sim = d["joint_states_sim"]    # (T, 7)

    # Get task name from hdf5
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        task_name = base[:-len("_demo.hdf5")]
    else:
        task_name = base[:-len(".hdf5")]

    B = get_benchmark(suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl, robots=["Panda"],
        controller="JOINT_POSITION", has_renderer=False,
        use_camera_obs=False, horizon=1000, ignore_done=True, hard_reset=True)
    sim = env.sim
    model = sim.model._model if hasattr(sim.model, '_model') else sim.model
    data = sim.data._data if hasattr(sim.data, '_data') else sim.data

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
    T = min(len(q_demo), len(q_sim))

    pos_demo = np.zeros((T, 3))
    pos_sim = np.zeros((T, 3))
    ori_demo = np.zeros((T, 3, 3))
    ori_sim = np.zeros((T, 3, 3))

    for t in range(T):
        # Demo FK
        data.qpos[:] = 0.0
        data.qpos[:7] = q_demo[t]
        mujoco.mj_forward(model, data)
        pos_demo[t] = data.xpos[tcp_id].copy()
        ori_demo[t] = data.xmat[tcp_id].reshape(3, 3).copy()

        # Sim FK
        data.qpos[:] = 0.0
        data.qpos[:7] = q_sim[t]
        mujoco.mj_forward(model, data)
        pos_sim[t] = data.xpos[tcp_id].copy()
        ori_sim[t] = data.xmat[tcp_id].reshape(3, 3).copy()

    # Position errors
    pos_err = np.linalg.norm(pos_demo - pos_sim, axis=1) * 1000  # mm

    # Orientation errors (degrees)
    ori_err = np.zeros(T)
    for t in range(T):
        R_err = ori_demo[t] @ ori_sim[t].T
        trace = np.clip(R_err.trace(), -1.0, 3.0)
        angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        ori_err[t] = np.degrees(angle)

    # Quarter breakdown
    q_len = T // 4
    quarters = {}
    for qi, label in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        s = qi * q_len
        e = (qi + 1) * q_len if qi < 3 else T
        quarters[label] = {
            "pos_mean": pos_err[s:e].mean(),
            "pos_max": pos_err[s:e].max(),
            "ori_mean": ori_err[s:e].mean(),
            "ori_max": ori_err[s:e].max(),
        }

    # Jerk analysis
    dt = 0.05  # 20 Hz
    vel_demo = np.diff(q_demo[:T], axis=0) / dt
    vel_sim = np.diff(q_sim[:T], axis=0) / dt
    acc_demo = np.diff(vel_demo, axis=0) / dt
    acc_sim = np.diff(vel_sim, axis=0) / dt
    jerk_demo = np.diff(acc_demo, axis=0) / dt
    jerk_sim = np.diff(acc_sim, axis=0) / dt
    jerk_rms_demo = np.sqrt(np.mean(jerk_demo**2))
    jerk_rms_sim = np.sqrt(np.mean(jerk_sim**2))
    jerk_ratio = jerk_rms_sim / jerk_rms_demo if jerk_rms_demo > 0 else float('inf')

    try:
        env.close()
    except:
        pass

    return {
        "T": T,
        "pos_mean_mm": pos_err.mean(),
        "pos_max_mm": pos_err.max(),
        "ori_mean_deg": ori_err.mean(),
        "ori_max_deg": ori_err.max(),
        "jerk_ratio": jerk_ratio,
        "quarters": quarters,
    }


# ═══════════════════════════════════════════════════════════════
#  Phase 2: Humanize — run A_projector_check_task.py per task
# ═══════════════════════════════════════════════════════════════

def humanize_single_task(task_key, demo_idx, suite, out_root, params):
    """Run full humanized pipeline for one task using A_projector_check_task.py."""
    task = TASKS[task_key]
    t0 = time.time()

    cmd = [
        PYTHON, os.path.join(SCRIPTS_DIR, "A_projector_check_task.py"),
        "--suite", suite,
        "--projector", "17",
        "--demo_idx", str(demo_idx),
        "--task", task["task_pattern"],
        "--steps", "preprocess", "replay", "eval",
        "--replay_mode", "both",
        "--root_dir", out_root,
        "--max_demo_search", "1",  # we already know the demo_idx
        # Humanization params
        "--w_ori", str(params["w_ori"]),
        "--approach_ori_boost", str(params["approach_ori_boost"]),
        "--approach_elbow_damp", str(params["approach_elbow_damp"]),
        "--ori_weight", str(params["ori_weight"]),
        "--ori_weight_antijerk", str(params["ori_weight_antijerk"]),
        "--tail_fraction", str(params["tail_fraction"]),
        "--tail_blend_max", str(params["tail_blend_max"]),
        "--speed_thresh_frac", str(params["speed_thresh_frac"]),
        "--gripper_lead", str(params["gripper_lead"]),
        "--gripper_lag", str(params["gripper_lag"]),
        "--blend_deadzone", str(params["blend_deadzone"]),
        "--tag", "kp25_precheck",
    ]

    log_path = os.path.join(out_root, f"{task_key}_humanize.log")
    with open(log_path, "w") as logf:
        ret = subprocess.run(
            cmd, cwd=SCRIPTS_DIR,
            stdout=logf, stderr=subprocess.STDOUT, timeout=1800)

    dt = time.time() - t0

    # Parse results from the log
    result = {
        "task_key": task_key,
        "demo_idx": demo_idx,
        "returncode": ret.returncode,
        "time": dt,
        "log_path": log_path,
    }

    # Try to find success file and unified scores
    # The check task saves results under result/check_v17/{suite}/{task}_demo_v17/
    # But since we override root_dir, it's under out_root/{suite}/{task}_demo_v17/
    import glob
    pattern = os.path.join(out_root, suite, f"*{task_key.replace('KS', 'KITCHEN_SCENE').replace('LR', 'LIVING_ROOM_SCENE')}*_v17",
                           "humanized_demo", f"demo_{demo_idx:02d}", f"success_demo_{demo_idx}.txt")
    matches = glob.glob(pattern)
    if matches:
        sinfo = parse_success_file(matches[0])
        result["humanized_success"] = sinfo.get("task_success", "?")
        result["demo_replay_success"] = sinfo.get("demo_replay_success", "?")

    # Parse unified score from log
    try:
        with open(log_path) as f:
            log_text = f.read()
        for line in log_text.splitlines():
            if "Result:" in line or "human=" in line:
                result["result_line"] = line.strip()
                break
    except:
        pass

    return result


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Two-phase: pre-check + humanize for KS4/KS6/LR1")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--kp", type=float, default=2.5,
                    help="Outer Kp overshoot (default: 2.5)")
    ap.add_argument("--out_dir", default="/tmp/kp25_precheck_humanize",
                    help="Output directory")
    ap.add_argument("--skip_precheck", action="store_true",
                    help="Skip precheck and go straight to humanize")
    ap.add_argument("--max_demo_search", type=int, default=5,
                    help="Max demos to try per task (default: 5)")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    precheck_dir = os.path.join(out_dir, "precheck")
    humanize_dir = os.path.join(out_dir, "humanize")
    os.makedirs(precheck_dir, exist_ok=True)
    os.makedirs(humanize_dir, exist_ok=True)

    task_keys = ["KS4", "KS6", "LR1"]

    print("=" * 70)
    print(f"  Pre-check + Humanize Pipeline")
    print(f"  Kp = {args.kp}")
    print(f"  Tasks: {task_keys}")
    print(f"  Suite: {args.suite}")
    print(f"  Output: {out_dir}")
    print("=" * 70)

    # ──────────────────────────────────────────────
    #  PHASE 1: Pre-check (parallel)
    # ──────────────────────────────────────────────
    precheck_results = {}

    if not args.skip_precheck:
        print(f"\n{'━'*70}")
        print(f"  PHASE 1: Pre-check — Original demo replay (Kp={args.kp})")
        print(f"{'━'*70}\n")

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=3) as pool:
            futures = {}
            for tk in task_keys:
                f = pool.submit(precheck_single_task, tk, args.suite,
                                args.kp, precheck_dir, args.max_demo_search)
                futures[f] = tk

            for f in as_completed(futures):
                tk = futures[f]
                res = f.result()
                precheck_results[tk] = res
                status = "✓" if res["success"] else "✗"
                demo_str = f"demo_{res['demo_idx']}" if res['demo_idx'] is not None else "none"
                print(f"  [{tk}] {status}  {demo_str}")
                for log_line in res["attempts_log"]:
                    print(f"    {log_line}")

        precheck_dt = time.time() - t0
        print(f"\n  Pre-check completed in {precheck_dt:.0f}s")

        # ── Pre-check results summary ──
        all_pass = all(precheck_results[tk]["success"] for tk in task_keys)

        print(f"\n{'─'*70}")
        print(f"  PRE-CHECK RESULTS (Kp={args.kp})")
        print(f"{'─'*70}")
        print(f"  {'Task':<6} {'Status':<8} {'Demo':<8} {'Step':<8} {'Video'}")
        print(f"  {'─'*60}")
        for tk in task_keys:
            r = precheck_results[tk]
            status = "PASS" if r["success"] else "FAIL"
            demo = f"demo_{r['demo_idx']}" if r['demo_idx'] is not None else "—"
            step = str(r["step"]) if r["step"] else "—"
            vid = r["video_path"] if r["video_path"] else "—"
            print(f"  {tk:<6} {status:<8} {demo:<8} {step:<8} {vid}")

        # ── TCP pos/ori analysis ──
        if any(precheck_results[tk]["success"] for tk in task_keys):
            print(f"\n{'─'*70}")
            print(f"  TCP POSITION & ORIENTATION ANALYSIS")
            print(f"{'─'*70}")
            print(f"  {'Task':<6} {'T':>5} {'Pos mean':>10} {'Pos max':>10} {'Ori mean':>10} {'Ori max':>10} {'Jerk ratio':>11}")
            print(f"  {'':6} {'':>5} {'(mm)':>10} {'(mm)':>10} {'(°)':>10} {'(°)':>10} {'(sim/demo)':>11}")
            print(f"  {'─'*65}")

            for tk in task_keys:
                r = precheck_results[tk]
                if not r["success"] or not r["npz_path"]:
                    print(f"  {tk:<6} {'FAIL — no data':>50}")
                    continue
                task = TASKS[tk]
                hdf5 = os.path.join(DATASETS_ROOT, args.suite, task["hdf5"])
                try:
                    analysis = compute_tcp_analysis(r["npz_path"], hdf5,
                                                   r["demo_idx"], args.suite)
                    r["tcp_analysis"] = analysis
                    print(f"  {tk:<6} {analysis['T']:>5} "
                          f"{analysis['pos_mean_mm']:>10.2f} {analysis['pos_max_mm']:>10.2f} "
                          f"{analysis['ori_mean_deg']:>10.2f} {analysis['ori_max_deg']:>10.2f} "
                          f"{analysis['jerk_ratio']:>11.3f}")
                except Exception as e:
                    print(f"  {tk:<6} ERROR: {e}")

            # Quarter breakdown
            print(f"\n  {'─'*60}")
            print(f"  Per-quarter breakdown (pos_mean mm / ori_mean °):")
            for tk in task_keys:
                r = precheck_results[tk]
                if "tcp_analysis" not in r:
                    continue
                qs = r["tcp_analysis"]["quarters"]
                q_str = "  ".join(
                    f"{label}:{qs[label]['pos_mean']:.1f}/{qs[label]['ori_mean']:.2f}"
                    for label in ["Q1", "Q2", "Q3", "Q4"])
                print(f"  {tk}: {q_str}")

        if not all_pass:
            print(f"\n  ⚠ Not all tasks passed pre-check. Checking which failed ...")
            for tk in task_keys:
                if not precheck_results[tk]["success"]:
                    print(f"    {tk}: FAILED all demos — will skip humanization for this task")
            print(f"\n  Proceeding with humanization for passing tasks only.")

        # Save pre-check summary
        summary_path = os.path.join(out_dir, "precheck_summary.txt")
        with open(summary_path, "w") as sf:
            sf.write(f"# Pre-check Summary\n")
            sf.write(f"# Kp = {args.kp}\n\n")
            for tk in task_keys:
                r = precheck_results[tk]
                sf.write(f"{tk}: {'PASS' if r['success'] else 'FAIL'}")
                if r['demo_idx'] is not None:
                    sf.write(f"  demo_{r['demo_idx']}  step={r['step']}")
                sf.write("\n")
                if "tcp_analysis" in r:
                    a = r["tcp_analysis"]
                    sf.write(f"  pos: mean={a['pos_mean_mm']:.2f}mm max={a['pos_max_mm']:.2f}mm\n")
                    sf.write(f"  ori: mean={a['ori_mean_deg']:.2f}° max={a['ori_max_deg']:.2f}°\n")
                    sf.write(f"  jerk_ratio: {a['jerk_ratio']:.3f}\n")
                for log in r["attempts_log"]:
                    sf.write(f"  {log}\n")
                sf.write("\n")
        print(f"\n  Summary saved to {summary_path}")
    else:
        # Skip precheck — assume demo_0 for all tasks
        print("[INFO] Skipping pre-check")
        for tk in task_keys:
            precheck_results[tk] = {"success": True, "demo_idx": 0}

    # ──────────────────────────────────────────────
    #  PHASE 2: Humanize (parallel)
    # ──────────────────────────────────────────────
    passing_tasks = [tk for tk in task_keys if precheck_results[tk]["success"]]

    if not passing_tasks:
        print("\n  No tasks passed pre-check. Exiting.")
        return

    print(f"\n{'━'*70}")
    print(f"  PHASE 2: Humanized Pipeline")
    print(f"{'━'*70}")
    print(f"  Tasks:  {passing_tasks}")
    print(f"  Params:")
    for k, v in HUMANIZE_PARAMS.items():
        print(f"    {k}: {v}")
    print(f"  Kp (replay): {args.kp}")
    print()

    t0 = time.time()
    humanize_results = {}

    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {}
        for tk in passing_tasks:
            demo_idx = precheck_results[tk]["demo_idx"]
            f = pool.submit(humanize_single_task, tk, demo_idx,
                            args.suite, humanize_dir, HUMANIZE_PARAMS)
            futures[f] = tk

        for f in as_completed(futures):
            tk = futures[f]
            res = f.result()
            humanize_results[tk] = res
            rc_str = "OK" if res["returncode"] == 0 else f"FAIL(rc={res['returncode']})"
            h_succ = res.get("humanized_success", "?")
            d_succ = res.get("demo_replay_success", "?")
            print(f"  [{tk}] {rc_str}  humanized={h_succ}  demo_replay={d_succ}  "
                  f"({res['time']:.0f}s)")
            if "result_line" in res:
                print(f"    {res['result_line']}")

    humanize_dt = time.time() - t0
    print(f"\n  Humanize phase completed in {humanize_dt:.0f}s")

    # ── Humanize results summary ──
    print(f"\n{'─'*70}")
    print(f"  HUMANIZE RESULTS")
    print(f"{'─'*70}")
    print(f"  {'Task':<6} {'Demo':<8} {'Hum':>5} {'DemoR':>6} {'RC':>4} {'Time':>6} {'Log'}")
    print(f"  {'─'*70}")
    for tk in passing_tasks:
        r = humanize_results[tk]
        h_s = "✓" if r.get("humanized_success") is True else ("✗" if r.get("humanized_success") is False else "?")
        d_s = "✓" if r.get("demo_replay_success") is True else ("✗" if r.get("demo_replay_success") is False else "?")
        print(f"  {tk:<6} demo_{r['demo_idx']:<3} {h_s:>5} {d_s:>6} {r['returncode']:>4} {r['time']:>5.0f}s {r['log_path']}")

    # Show where videos are
    print(f"\n  Video locations:")
    print(f"    Pre-check videos: {precheck_dir}/*/demo_*/precheck_demo_*.mp4")

    import glob
    for tk in passing_tasks:
        di = precheck_results[tk]["demo_idx"]
        pattern = os.path.join(humanize_dir, args.suite, "*" + TASKS[tk]["hdf5"].split("_demo.hdf5")[0].split("_", 2)[-1][:20] + "*",
                               "video*", f"demo_{di:02d}*.mp4")
        vids = glob.glob(pattern)
        if vids:
            for v in vids:
                print(f"    [{tk}] {v}")
        else:
            # Try broader search
            pattern2 = os.path.join(humanize_dir, "**", "*.mp4")
            vids2 = glob.glob(pattern2, recursive=True)
            for v in vids2:
                if tk.replace("KS", "KITCHEN_SCENE").replace("LR", "LIVING_ROOM_SCENE") in v:
                    print(f"    [{tk}] {v}")

    # Also tail the humanize logs for key results
    print(f"\n{'─'*70}")
    print(f"  DETAILED HUMANIZE LOG TAILS")
    print(f"{'─'*70}")
    for tk in passing_tasks:
        r = humanize_results[tk]
        print(f"\n  ── {tk} (last 30 lines) ──")
        try:
            with open(r["log_path"]) as lf:
                lines = lf.readlines()
                for line in lines[-30:]:
                    print(f"  {line.rstrip()}")
        except:
            print(f"  (could not read log)")

    print(f"\n{'═'*70}")
    print(f"  DONE — Total time: {time.time() - t0:.0f}s (humanize) + precheck")
    print(f"{'═'*70}")


if __name__ == "__main__":
    main()
