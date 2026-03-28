#!/usr/bin/env python3
# A_projector_check_task.py
"""
Per-task test pipeline for approach-aware humanisation.

For every task in a given suite, runs:
  1. A_preprocess_human_demo_2.py  (approach-aware preprocessor)
  2. A_run_pipeline.py --steps replay eval  (replay + evaluate)

Then parses success files + evaluation metrics and prints a summary table.

Usage:
  python A_projector_check_task.py --suite libero_10 --projector 17 --demo_idx 0
  python A_projector_check_task.py --suite libero_10 --projector 17 --task "KITCHEN_SCENE3_turn_on_the_stove_*"
  python A_projector_check_task.py --suite libero_10 --projector 16 --preprocessor 1   # use original preprocessor
"""

import argparse
import fnmatch
import glob
import os
import shutil
import subprocess
import sys
import time


SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_ROOT = os.path.join(SCRIPTS_DIR, "..", "libero", "datasets")


# ─────────── helpers ───────────

def infer_task_name(hdf5_path):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[:-len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[:-len(".hdf5")]
    return base


def find_hdf5_files(suite):
    d = os.path.join(DATASETS_ROOT, suite)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Suite directory not found: {d}")
    files = sorted(glob.glob(os.path.join(d, "*.hdf5")))
    return files


def run(cmd, tag="CMD"):
    """Run subprocess, print status, return exit code.
    Prints a heartbeat line every 60 seconds so the terminal stays alive.
    """
    print(f"\n{'─'*60}")
    print(f"  [{tag}]  $ {' '.join(cmd)}")
    print(f"{'─'*60}", flush=True)
    t0 = time.time()

    proc = subprocess.Popen(cmd, cwd=SCRIPTS_DIR,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True)

    last_heartbeat = t0
    output_lines = []
    import select
    while True:
        # Use select for non-blocking I/O with 10s timeout
        readable, _, _ = select.select([proc.stdout], [], [], 10.0)
        if readable:
            line = proc.stdout.readline()
            if line:
                print(line, end='', flush=True)
                output_lines.append(line)
            elif proc.poll() is not None:
                break
        else:
            # Timeout — print heartbeat if 60s elapsed
            now = time.time()
            if now - last_heartbeat >= 60.0:
                elapsed = now - t0
                print(f"  [{tag}] ... still running ({elapsed:.0f}s elapsed)", flush=True)
                last_heartbeat = now
            if proc.poll() is not None:
                break
    # Drain remaining output
    for line in proc.stdout:
        print(line, end='', flush=True)

    proc.wait()
    dt = time.time() - t0
    status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
    print(f"  [{tag}] {status} ({dt:.1f}s)", flush=True)
    return proc.returncode


def parse_success_file(path):
    """Parse success_demo_{idx}.txt → dict."""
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


def parse_unified_score(eval_dir, tag="eval_human"):
    """Parse average_unified.txt from eval subdirectory."""
    p = os.path.join(eval_dir, tag, "average_unified.txt")
    if not os.path.isfile(p):
        return None, None
    unified = None
    noMJE = None
    with open(p) as f:
        for line in f:
            if line.startswith("unified_score"):
                unified = float(line.split("=")[1].strip())
            elif line.startswith("unified_noMJE"):
                noMJE = float(line.split("=")[1].strip())
    return unified, noMJE


def parse_comparison_summary(eval_dir, subdir="compare_human"):
    """Parse comparison_summary.txt for per-metric scores."""
    p = os.path.join(eval_dir, subdir, "comparison_summary.txt")
    metrics = {}
    if not os.path.isfile(p):
        return metrics
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or line.startswith("-") or line.startswith("="):
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0] in ("HJL", "MJE", "SOAq", "SOAx", "EEA", "UNIFIED", "noMJE"):
                metrics[parts[0]] = parts
    return metrics


def check_original_demo_success(hdf5, suite, demo_idx, control_freq=20,
                                retries=3, save_video=None):
    """Replay the original demo in sim and return whether it succeeds.

    Retries up to `retries` times (sim replay is nondeterministic).
    If save_video is a path and the replay succeeds, the video is copied there.

    Returns:
        (success: bool, step: int or None)
    """
    import tempfile
    for attempt in range(1, retries + 1):
        tmp_dir = tempfile.mkdtemp(prefix="orig_check_")
        try:
            video_path = os.path.join(tmp_dir, "orig_check.mp4")
            cmd = [
                sys.executable, "A_libero_joint_replay.py",
                "--hdf5", hdf5,
                "--suite", suite,
                "--demo_idx", str(demo_idx),
                "--control_freq", str(control_freq),
                "--out_video", video_path,
                "--out_success_dir", tmp_dir,
                "--no_save_views",
                "--no_collect_obs",
            ]
            ret = subprocess.run(cmd, cwd=SCRIPTS_DIR,
                                 capture_output=True, text=True, timeout=600)
            success_file = os.path.join(tmp_dir, f"success_demo_{demo_idx}.txt")
            info = parse_success_file(success_file)
            ok = info.get("task_success", False) is True
            step = info.get("task_success_step", None)
            if ok:
                # Copy video if requested
                if save_video and os.path.isfile(video_path):
                    os.makedirs(os.path.dirname(save_video), exist_ok=True)
                    shutil.copy2(video_path, save_video)
                return ok, step
            if attempt < retries:
                print(f"    attempt {attempt}/{retries} ✗ — retrying ...")
        except Exception as e:
            print(f"  [WARN] Original demo check failed (attempt {attempt}): {e}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return False, None


# ─────────── main ───────────

def main():
    ap = argparse.ArgumentParser(
        description="Per-task pipeline check for approach-aware humanisation")
    ap.add_argument("--suite", default="libero_10",
                    help="Task suite name (default: libero_10)")
    ap.add_argument("--projector", type=int, default=17,
                    help="Projector version (default: 17)")
    ap.add_argument("--demo_idx", type=int, default=0,
                    help="Demo index to test (default: 0)")
    ap.add_argument("--preprocessor", type=int, default=2, choices=[1, 2],
                    help="Preprocessor version: 1=original, 2=approach-aware (default: 2)")
    ap.add_argument("--task", default=None,
                    help="Optional: glob pattern to select specific task(s)")
    ap.add_argument("--root_dir", default=None,
                    help="Override root output directory. Default: scripts/result/check_v{projector}")
    ap.add_argument("--steps", nargs="+",
                    default=["preprocess", "replay", "eval"],
                    choices=["preprocess", "replay", "eval"],
                    help="Pipeline steps to run (default: preprocess replay eval)")
    ap.add_argument("--replay_mode", default="both",
                    choices=["humanized", "original", "both"],
                    help="Replay mode (default: both)")
    ap.add_argument("--speed_thresh_frac", type=float, default=0.25,
                    help="Approach speed threshold fraction (preprocessor v2)")
    ap.add_argument("--gripper_lead", type=int, default=10,
                    help="Gripper lead frames (preprocessor v2)")
    ap.add_argument("--gripper_lag", type=int, default=5,
                    help="Gripper lag frames (preprocessor v2)")
    ap.add_argument("--blend_sigma", type=float, default=5.0,
                    help="Blend smoothing sigma (preprocessor v2)")
    ap.add_argument("--blend_deadzone", type=float, default=0.3,
                    help="Blend values below this snap to 0.0 (preprocessor v2)")
    ap.add_argument("--max_demo_search", type=int, default=5,
                    help="Max demo indices to try when original demo fails (default: 5)")
    # Tuning parameters (forwarded to preprocessor v2)
    ap.add_argument("--tail_fraction", type=float, default=0.05,
                    help="Tail blend: last fraction of trajectory")
    ap.add_argument("--tail_blend_max", type=float, default=0.7,
                    help="Tail blend: max blend value")
    ap.add_argument("--w_ori", type=float, default=None,
                    help="Projector w_ori override")
    ap.add_argument("--approach_ori_boost", type=float, default=None,
                    help="Projector approach_ori_boost override")
    ap.add_argument("--approach_elbow_damp", type=float, default=None,
                    help="Projector approach_elbow_damp override")
    ap.add_argument("--ori_weight", type=float, default=0.5,
                    help="Postprocess orientation IK weight")
    ap.add_argument("--ori_weight_antijerk", type=float, default=0.3,
                    help="Anti-jerk orientation IK weight")
    ap.add_argument("--tag", default=None,
                    help="Tag for cumulative log entries")
    args = ap.parse_args()

    # ── Find tasks ──
    hdf5_files = find_hdf5_files(args.suite)
    if not hdf5_files:
        print(f"[ERROR] No HDF5 files found in {os.path.join(DATASETS_ROOT, args.suite)}")
        sys.exit(1)

    if args.task:
        hdf5_files = [f for f in hdf5_files
                      if fnmatch.fnmatch(infer_task_name(f), args.task)]
        if not hdf5_files:
            print(f"[ERROR] No tasks match pattern: {args.task}")
            sys.exit(1)

    task_names = [infer_task_name(f) for f in hdf5_files]
    print(f"[Check] Suite:  {args.suite}")
    print(f"[Check] Tasks:  {len(task_names)}")
    print(f"[Check] Proj:   v{args.projector}")
    print(f"[Check] Pre:    v{args.preprocessor}")
    print(f"[Check] Steps:  {args.steps}")
    print(f"[Check] Demo:   {args.demo_idx}")
    print()

    # ── Output root ──
    if args.root_dir:
        check_root = os.path.abspath(args.root_dir)
    else:
        check_root = os.path.join(SCRIPTS_DIR, "result",
                                  f"check_v{args.projector}")
    os.makedirs(check_root, exist_ok=True)

    # ── Cumulative log file ──
    cumlog_path = os.path.join(check_root, args.suite, "tuning_log.txt")
    os.makedirs(os.path.dirname(cumlog_path), exist_ok=True)

    # ── Run pipeline per task ──
    results = []  # list of dicts
    total_t0 = time.time()

    for i, (hdf5, tname) in enumerate(zip(hdf5_files, task_names)):
        hdf5 = os.path.abspath(hdf5)

        import datetime
        ts_now = datetime.datetime.now().strftime("%H:%M:%S")
        elapsed_total = time.time() - total_t0
        print(f"\n{'═'*70}")
        print(f"  TASK {i+1}/{len(task_names)}: {tname}")
        print(f"  [{ts_now}]  total elapsed: {elapsed_total:.0f}s")
        print(f"{'═'*70}", flush=True)

        task_t0 = time.time()
        task_failed = False

        # ── Step 0: Find a demo where the original replay succeeds ──
        #    Each demo is retried 3× (sim replay is nondeterministic).
        #    If ALL demos fail, save a video for the first demo and continue.
        demo_idx = args.demo_idx
        orig_success = False
        orig_step = None

        # Prepare video_original dir for saving even on failure
        _task_root_pre = os.path.join(check_root, args.suite,
                                      f"{tname}_demo_v{args.projector}")
        _video_orig_dir = os.path.join(_task_root_pre, "video_original")
        os.makedirs(_video_orig_dir, exist_ok=True)

        for try_idx in range(demo_idx, demo_idx + args.max_demo_search):
            print(f"  [PreCheck] Replaying original demo_{try_idx} (3 attempts) ...")
            # Save video for whichever demo finally passes (or first demo on total fail)
            _save_vid = os.path.join(_video_orig_dir,
                                     f"demo_{try_idx:02d}_replay_joint.mp4")
            ok, step = check_original_demo_success(
                hdf5, args.suite, try_idx,
                retries=3, save_video=_save_vid)
            if ok:
                print(f"  [PreCheck] demo_{try_idx} ✓ (success at step {step})")
                demo_idx = try_idx
                orig_success = True
                orig_step = step
                break
            else:
                print(f"  [PreCheck] demo_{try_idx} ✗ (3/3 attempts failed)")

        if not orig_success:
            # Use the last demo tried — still run humanisation so we can
            # compare even when original demo fails in sim.
            demo_idx = demo_idx + args.max_demo_search - 1  # last tried
            print(f"  [PreCheck] No successful original demo in range "
                  f"[{args.demo_idx}, {args.demo_idx + args.max_demo_search})")
            print(f"  [PreCheck] Proceeding with demo_{demo_idx} anyway (humanise-only)")
            print(f"  [PreCheck] Original demo video saved to {_video_orig_dir}/")

        demo_tag = f"demo_{demo_idx:02d}"
        task_root = os.path.join(check_root, args.suite,
                                 f"{tname}_demo_v{args.projector}")
        humanized_demo_dir = os.path.join(task_root, "humanized_demo", demo_tag)
        eval_dir = os.path.join(task_root, "eval", demo_tag)
        os.makedirs(humanized_demo_dir, exist_ok=True)

        # ── Step 1: Preprocess ──
        if not task_failed and "preprocess" in args.steps:
            if args.preprocessor == 2:
                preproc_script = "A_preprocess_human_demo_2.py"
                cmd = [
                    sys.executable, preproc_script,
                    "--hdf5", hdf5,
                    "--suite", args.suite,
                    "--demo_idx", str(demo_idx),
                    "--projector", str(args.projector),
                    "--out_dir", humanized_demo_dir,
                    "--out_name", "humanized",
                    "--speed_thresh_frac", str(args.speed_thresh_frac),
                    "--gripper_lead", str(args.gripper_lead),
                    "--gripper_lag", str(args.gripper_lag),
                    "--blend_sigma", str(args.blend_sigma),
                    "--blend_deadzone", str(args.blend_deadzone),
                    "--tail_fraction", str(args.tail_fraction),
                    "--tail_blend_max", str(args.tail_blend_max),
                    "--ori_weight", str(args.ori_weight),
                    "--ori_weight_antijerk", str(args.ori_weight_antijerk),
                ]
                # Forward optional projector overrides
                if args.w_ori is not None:
                    cmd += ["--w_ori", str(args.w_ori)]
                if args.approach_ori_boost is not None:
                    cmd += ["--approach_ori_boost", str(args.approach_ori_boost)]
                if args.approach_elbow_damp is not None:
                    cmd += ["--approach_elbow_damp", str(args.approach_elbow_damp)]
            else:
                preproc_script = "A_preprocess_human_demo.py"
                cmd = [
                    sys.executable, preproc_script,
                    "--hdf5", hdf5,
                    "--suite", args.suite,
                    "--demo_idx", str(demo_idx),
                    "--projector", str(args.projector),
                    "--out_dir", humanized_demo_dir,
                    "--out_name", "humanized",
                ]
            rc = run(cmd, f"PREPROCESS v{args.preprocessor}")
            if rc != 0:
                task_failed = True
                print(f"  [SKIP] Preprocess failed for {tname}")

        # ── Step 2 & 3: Replay + Eval via A_run_pipeline.py ──
        if not task_failed:
            remaining_steps = [s for s in args.steps if s != "preprocess"]
            if remaining_steps:
                cmd = [
                    sys.executable, "A_run_pipeline.py",
                    "--hdf5", hdf5,
                    "--suite", args.suite,
                    "--demo_idx", str(demo_idx),
                    "--projector", str(args.projector),
                    "--root_dir", task_root,
                    "--steps"
                ] + remaining_steps + [
                    "--replay_mode", args.replay_mode,
                    "--no_save_views",
                ]
                rc = run(cmd, "REPLAY+EVAL")
                if rc != 0:
                    task_failed = True

        task_dt = time.time() - task_t0

        # ── Collect results ──
        success_file = os.path.join(humanized_demo_dir,
                                    f"success_demo_{demo_idx}.txt")
        sinfo = parse_success_file(success_file)

        unified, noMJE = parse_unified_score(eval_dir, "eval_human")
        unified_sim, noMJE_sim = parse_unified_score(eval_dir, "eval_sim")
        # Original demo scores (eval_demo computed by evaluation script)
        unified_demo, noMJE_demo = parse_unified_score(eval_dir, "eval_demo")

        res = {
            "task": tname,
            "demo_idx": demo_idx,
            "orig_success": orig_success,
            "success": sinfo.get("task_success", "?"),
            "success_step": sinfo.get("task_success_step", "?"),
            "demo_success": sinfo.get("demo_replay_success", "?"),
            "demo_success_step": sinfo.get("demo_replay_success_step", "?"),
            "unified": unified,
            "noMJE": noMJE,
            "unified_sim": unified_sim,
            "noMJE_sim": noMJE_sim,
            "unified_demo": unified_demo,
            "noMJE_demo": noMJE_demo,
            "failed": task_failed,
            "time": task_dt,
        }
        results.append(res)

        # Quick status
        succ = "✓" if res["success"] is True else ("✗" if res["success"] is False else "?")
        demo_succ = "✓" if res["demo_success"] is True else ("✗" if res["demo_success"] is False else "?")
        u_str = f"{res['unified']:.4f}" if res['unified'] is not None else "N/A"
        ud_str = f"{res['unified_demo']:.4f}" if res['unified_demo'] is not None else "N/A"
        nm_str = f"{res['noMJE']:.4f}" if res['noMJE'] is not None else "N/A"
        nmd_str = f"{res['noMJE_demo']:.4f}" if res['noMJE_demo'] is not None else "N/A"
        # Show delta vs original
        delta_u = ""
        if res['unified'] is not None and res['unified_demo'] is not None:
            d = res['unified'] - res['unified_demo']
            delta_u = f" ({'+'if d>=0 else ''}{d:.4f})"
        delta_nm = ""
        if res['noMJE'] is not None and res['noMJE_demo'] is not None:
            d = res['noMJE'] - res['noMJE_demo']
            delta_nm = f" ({'+'if d>=0 else ''}{d:.4f})"
        print(f"  Result: human={succ}  demo={demo_succ}  "
              f"unified={u_str}{delta_u}  noMJE={nm_str}{delta_nm}  "
              f"(orig: {ud_str}/{nmd_str})  ({task_dt:.0f}s)")

        # ── Append to cumulative log ──
        import datetime
        tag_str = args.tag or "default"
        with open(cumlog_path, "a") as logf:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            params = (f"w_ori={args.w_ori} ori_boost={args.approach_ori_boost} "
                      f"elbow_damp={args.approach_elbow_damp} "
                      f"ori_w={args.ori_weight} ori_aj={args.ori_weight_antijerk} "
                      f"tail={args.tail_fraction}/{args.tail_blend_max}")
            logf.write(f"{ts} | {tag_str} | {tname[:45]:45s} | "
                       f"{'OK' if res['success'] is True else 'FAIL':4s} | "
                       f"unified={u_str:>7s} (demo={ud_str:>7s}) | "
                       f"noMJE={nm_str:>7s} (demo={nmd_str:>7s}) | "
                       f"{params}\n")

    total_dt = time.time() - total_t0

    # ═══════════════════════════════════════════════════════════
    #  Summary Table
    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'═'*90}")
    print(f"  SUMMARY — {args.suite}  projector=v{args.projector}  preprocessor=v{args.preprocessor}  demo_idx={args.demo_idx}")
    print(f"{'═'*90}")

    # Header
    hdr = f"{'#':>3} {'Task':<45} {'DI':>2} {'Hum':>3} {'Uni_H':>7} {'Uni_D':>7} {'Δ':>7} {'nMJ_H':>7} {'nMJ_D':>7} {'Δ':>7} {'Time':>5}"
    print(hdr)
    print("─" * len(hdr))

    n_success = 0
    n_demo_success = 0
    unified_scores = []
    noMJE_scores = []

    for i, r in enumerate(results):
        succ_str = "✓" if r["success"] is True else ("✗" if r["success"] is False else "?")
        u_str = f"{r['unified']:.4f}" if r['unified'] is not None else "  N/A "
        nm_str = f"{r['noMJE']:.4f}" if r['noMJE'] is not None else "  N/A "
        ud_str = f"{r['unified_demo']:.4f}" if r.get('unified_demo') is not None else "  N/A "
        nmd_str = f"{r['noMJE_demo']:.4f}" if r.get('noMJE_demo') is not None else "  N/A "
        du = f"{r['unified'] - r['unified_demo']:+.4f}" if r['unified'] is not None and r.get('unified_demo') is not None else "   -  "
        dnm = f"{r['noMJE'] - r['noMJE_demo']:+.4f}" if r['noMJE'] is not None and r.get('noMJE_demo') is not None else "   -  "
        t_str = f"{r['time']:.0f}s"

        tname = r["task"][:44]
        di = r.get("demo_idx", args.demo_idx)
        print(f"{i+1:>3} {tname:<45} {di:>2} {succ_str:>3} {u_str:>7} {ud_str:>7} {du:>7} {nm_str:>7} {nmd_str:>7} {dnm:>7} {t_str:>5}")

        if r["success"] is True:
            n_success += 1
        if r["demo_success"] is True:
            n_demo_success += 1
        if r["unified"] is not None:
            unified_scores.append(r["unified"])
        if r["noMJE"] is not None:
            noMJE_scores.append(r["noMJE"])

    print("─" * len(hdr))
    N = len(results)
    avg_u = sum(unified_scores) / len(unified_scores) if unified_scores else 0
    avg_nm = sum(noMJE_scores) / len(noMJE_scores) if noMJE_scores else 0
    print(f"    {'Success:':>10} {n_success}/{N} humanized, {n_demo_success}/{N} demo")
    print(f"    {'Avg Unified:':>10} {avg_u:.4f}  (noMJE: {avg_nm:.4f})")
    print(f"    {'Total time:':>10} {total_dt:.0f}s")
    print(f"{'═'*90}\n")

    # Save summary to file
    summary_path = os.path.join(check_root, args.suite,
                                f"check_summary_v{args.projector}_demo{args.demo_idx}.txt")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        f.write(f"# Check Summary: {args.suite}  projector=v{args.projector}  "
                f"preprocessor=v{args.preprocessor}  demo_idx={args.demo_idx}\n\n")
        f.write(f"success_rate = {n_success}/{N}\n")
        f.write(f"demo_success_rate = {n_demo_success}/{N}\n")
        f.write(f"avg_unified = {avg_u:.6f}\n")
        f.write(f"avg_noMJE = {avg_nm:.6f}\n")
        f.write(f"total_time = {total_dt:.1f}s\n\n")

        f.write(f"{'#':>3} {'Task':<50} {'DI':>3} {'Hum':>5} {'Demo':>5} {'Unified':>8} {'noMJE':>7}\n")
        f.write("─" * 90 + "\n")
        for i, r in enumerate(results):
            succ_str = "T" if r["success"] is True else ("F" if r["success"] is False else "?")
            demo_str = "T" if r["demo_success"] is True else ("F" if r["demo_success"] is False else "?")
            u_str = f"{r['unified']:.4f}" if r['unified'] is not None else "N/A"
            nm_str = f"{r['noMJE']:.4f}" if r['noMJE'] is not None else "N/A"
            di = r.get("demo_idx", args.demo_idx)
            f.write(f"{i+1:>3} {r['task']:<50} {di:>3} {succ_str:>5} {demo_str:>5} {u_str:>8} {nm_str:>7}\n")

    print(f"[OK] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
