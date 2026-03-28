#!/usr/bin/env python3
# A_run_pipeline.py
"""
Unified pipeline: preprocess → replay → (snapshot) → evaluate

Directory structure created:
  {task_name}/
  ├── humanized_demo/
  │   └── demo_{idx:02d}/
  │       ├── humanized.npz
  │       ├── humanized_debug.txt
  │       ├── humanized_joint_angle.txt
  │       ├── humanized_sim.npz     (after replay)
  │       ├── success_demo_{idx}.txt (humanized + original demo replay success)
  │       └── obs/                   (agentview/, eye_in_hand/, [front_view/])
  ├── eval/
  │   └── demo_{idx:02d}/
  │       ├── eval_demo/
  │       ├── eval_human/
  │       ├── eval_sim/              (if replay was run)
  │       ├── compare_human/
  │       ├── compare_sim/           (if replay was run)
  │       └── compare_all/           (if replay was run)
  ├── video/
  │   └── demo_{idx:02d}_replay_joint.mp4
  ├── video_original/
  │   └── demo_{idx:02d}_replay_joint.mp4
  └── video_sim/
      └── demo_{idx:02d}_replay_sim.mp4   (sim_view step)

Usage:
  # Full pipeline (preprocess + replay + eval)
  python A_run_pipeline.py --hdf5 /path/to/task_demo.hdf5 --demo_idx 1 --steps preprocess replay eval

  # Replay only original demo
  python A_run_pipeline.py --hdf5 /path/to/task_demo.hdf5 --demo_idx 0 --steps replay --replay_mode original

  # Preprocess only
  python A_run_pipeline.py --hdf5 /path/to/task_demo.hdf5 --demo_idx 0 --steps preprocess

  # Only eval (npz already exists)
  python A_run_pipeline.py --hdf5 /path/to/task_demo.hdf5 --demo_idx 1 --steps eval
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile


def infer_task_name(hdf5_path):
    """Extract task name from HDF5 filename (strip '_demo.hdf5' suffix)."""
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[: -len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[: -len(".hdf5")]
    return base


def run_cmd(cmd, description, allow_fail=False):
    """Run a subprocess command, streaming output in real-time.
    If allow_fail=True, returns True/False instead of calling sys.exit."""
    print(f"\n{'='*70}")
    print(f"  [{description}]")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'='*70}\n")
    ret = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    if ret.returncode != 0:
        if allow_fail:
            print(f"\n[FAIL] {description} failed with exit code {ret.returncode}")
            return False
        print(f"\n[ERROR] {description} failed with exit code {ret.returncode}")
        sys.exit(ret.returncode)
    print(f"\n[OK] {description} completed.\n")
    return True


def _check_success_file(filepath, key="task_success"):
    """Read a success file and return True/False/None."""
    if not os.path.isfile(filepath):
        return None
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith(f"{key}="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return None


def _append_attempt_info(filepath, section, attempts, success):
    """Append attempt tracking info to a success file."""
    with open(filepath, "a") as f:
        f.write(f"# {section}\n")
        f.write(f"{section}_attempts={attempts}\n")
        f.write(f"{section}_final_success={success}\n")


def _merge_demo_replay_success(src_path, target_path):
    """Read original-demo replay success from *src_path* and append
    `demo_replay_*` lines into *target_path* (the humanized success file).

    If target_path doesn't exist yet (humanized replay was skipped),
    create it with just the demo_replay section.

    Target file format after merge:
        demo_idx=0
        task_success=True          # humanized
        task_success_step=123
        total_steps=279
        humanized=yes
        # original demo replay
        demo_replay_success=True
        demo_replay_success_step=150
        demo_replay_total_steps=279
    """
    # Parse the temp success file written by the original demo replay
    demo_success = None
    demo_step = None
    demo_total = None
    demo_idx_val = None
    if os.path.isfile(src_path):
        with open(src_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("task_success="):
                    demo_success = line.split("=", 1)[1].strip()
                elif line.startswith("task_success_step="):
                    demo_step = line.split("=", 1)[1].strip()
                elif line.startswith("total_steps="):
                    demo_total = line.split("=", 1)[1].strip()
                elif line.startswith("demo_idx="):
                    demo_idx_val = line.split("=", 1)[1].strip()

    if demo_success is None:
        print(f"[WARN] Could not read original demo replay success from {src_path}")
        return

    # Build the lines to append
    demo_lines = (
        f"# original demo replay\n"
        f"demo_replay_success={demo_success}\n"
        f"demo_replay_success_step={demo_step}\n"
        f"demo_replay_total_steps={demo_total}\n"
    )

    if os.path.isfile(target_path):
        # Remove any previous demo_replay section, then append
        with open(target_path) as f:
            existing = f.read()
        # Strip old demo_replay block if present
        clean_lines = []
        skip = False
        for line in existing.splitlines(True):
            if line.strip() == "# original demo replay":
                skip = True
                continue
            if skip and line.strip().startswith("demo_replay_"):
                continue
            skip = False
            clean_lines.append(line)
        with open(target_path, "w") as f:
            f.writelines(clean_lines)
            f.write(demo_lines)
    else:
        # Humanized replay was skipped — create file with just demo replay info
        with open(target_path, "w") as f:
            if demo_idx_val is not None:
                f.write(f"demo_idx={demo_idx_val}\n")
            f.write(demo_lines)

    print(f"[OK] Merged original demo replay success into {target_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Unified pipeline: preprocess → replay → snapshot → evaluate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--hdf5", required=True, help="Path to the HDF5 demo file.")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--projector", type=int, default=None,
                    help="Projector version (default: 18). If explicitly set, appended to root dir as _v{N}.")
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument(
        "--save_views",
        nargs="*",
        default=["agentview", "eye_in_hand"],
        choices=["agentview", "eye_in_hand", "front_view"],
        help="Camera views to save as PNG frames in obs/{view}/. "
             "Default: agentview eye_in_hand. Pass --save_views with no args to disable."
    )
    ap.add_argument("--no_save_views", action="store_true",
                    help="Disable saving any view frames (overrides --save_views).")
    ap.add_argument("--collect_obs", action="store_true", default=True,
                    help="Collect full 256x256 observations + EEF delta actions during replay "
                         "and save to humanized_sim.npz (required for npz_to_hdf5.py). Default: True.")
    ap.add_argument("--no_collect_obs", dest="collect_obs", action="store_false",
                    help="Disable observation collection during replay.")
    ap.add_argument("--root_dir", default=None,
                    help="Override root output directory. Default: {task_name}_demo[_v{projector}]")
    ap.add_argument(
        "--steps",
        nargs="+",
        default=["preprocess", "replay", "eval"],
        choices=["preprocess", "replay", "sim_view", "snapshot", "eval"],
        help="Which pipeline steps to run (default: preprocess replay eval).",
    )
    ap.add_argument(
        "--replay_mode",
        default="both",
        choices=["humanized", "original", "both"],
        help="Which replay to run: 'humanized' only, 'original' demo only, "
             "or 'both' (default: both).",
    )
    ap.add_argument("--no_noMJE", action="store_true",
                    help="Pass --no_noMJE to A_human_likeness_evaluate.py "
                         "(suppress unified_noMJE plots/rows).")
    ap.add_argument("--kp_overshoot", type=float, default=None,
                    help="Override Kp overshoot factor for humanized replay controller (default: use replay default)")
    ap.add_argument("--clip_margin", type=float, default=None,
                    help="Override clip margin for dq_lim in replay. Higher = less clipping. "
                         "Default 50, set 1000+ to effectively disable clipping.")
    ap.add_argument("--inner_kp", type=float, default=None,
                    help="Override inner PD proportional gain (default: 120). Higher = stiffer.")
    ap.add_argument("--inner_kd", type=float, default=None,
                    help="Override inner PD derivative gain. Default: 2*sqrt(inner_kp) (critical damping).")
    ap.add_argument("--output_max_scale", type=float, default=None,
                    help="Scale output_max for ALL joints. Replaces the default joint-4-only 2x boost.")
    ap.add_argument("--use_feedforward", action="store_true", default=False,
                    help="Enable feedforward control in replay: u=(Kp*error+dq_target)/dq_max. "
                         "Anticipates target movement to reduce tracking lag.")
    ap.add_argument("--max_replay_retries", type=int, default=3,
                    help="Max replay retries for original and humanized replay (default: 3).")
    ap.add_argument("--max_reprocess_cycles", type=int, default=3,
                    help="Max reprocess cycles: if humanized replay fails all retries, "
                         "re-run preprocess+replay. Total cycles (default: 3).")
    ap.add_argument("--preprocessor_version", type=int, default=6,
                    help="Preprocessor version (5 or 6). Default: 6 (tiered approach).")
    ap.add_argument("--preprocess_args", type=str, default="",
                    help="Extra CLI args forwarded to the preprocessor, "
                         "e.g. '--no_skip_ema --no_smooth_jerk'.")
    args = ap.parse_args()

    # If --projector not explicitly provided, use default 20 (SC_notail+smooth)
    projector_explicit = args.projector is not None
    if args.projector is None:
        args.projector = 20

    # ── Resolve paths ──
    hdf5 = os.path.abspath(args.hdf5)
    task_name = infer_task_name(hdf5)
    scripts_dir = os.path.dirname(os.path.abspath(__file__))

    # Root directory: always use {task_name}_demo — no version suffix
    if args.root_dir:
        root = os.path.abspath(args.root_dir)
    else:
        root = os.path.join(scripts_dir, f"{task_name}_demo")

    demo_tag = f"demo_{args.demo_idx:02d}"

    humanized_demo_dir = os.path.join(root, "humanized_demo", demo_tag)
    eval_dir           = os.path.join(root, "eval", demo_tag)
    video_dir          = os.path.join(root, "video")
    video_original_dir = os.path.join(root, "video_original")
    video_sim_dir      = os.path.join(root, "video_sim")

    # Create directories
    for d in [humanized_demo_dir, eval_dir, video_dir, video_original_dir, video_sim_dir]:
        os.makedirs(d, exist_ok=True)

    # Derived file paths
    humanized_npz      = os.path.join(humanized_demo_dir, "humanized.npz")
    humanized_sim_npz  = os.path.join(humanized_demo_dir, "humanized_sim.npz")
    video_path         = os.path.join(video_dir, f"{demo_tag}_replay_joint.mp4")
    video_original_path = os.path.join(video_original_dir, f"{demo_tag}_replay_joint.mp4")
    video_sim_path     = os.path.join(video_sim_dir, f"{demo_tag}_replay_sim.mp4")

    print(f"[Pipeline] task_name   = {task_name}")
    print(f"[Pipeline] hdf5        = {hdf5}")
    print(f"[Pipeline] root        = {root}")
    print(f"[Pipeline] demo_tag    = {demo_tag}")
    print(f"[Pipeline] steps       = {args.steps}")
    print(f"[Pipeline] replay_mode = {args.replay_mode}")
    print(f"[Pipeline] projector   = v{args.projector}")
    print()

    # ══════════════════════════════════════════════════════════════
    #  Step 1: Preprocess  (may be re-run during reprocess cycles)
    # ══════════════════════════════════════════════════════════════
    def _do_preprocess():
        pp_script = {5: "A_preprocess_human_demo_5.py",
                     6: "A_preprocess_human_demo_6.py",
                     }.get(args.preprocessor_version,
                           f"A_preprocess_human_demo_{args.preprocessor_version}.py")
        cmd = [
            sys.executable, pp_script,
            "--hdf5", hdf5,
            "--suite", args.suite,
            "--demo_idx", str(args.demo_idx),
            "--projector", str(args.projector),
            "--out_dir", humanized_demo_dir,
            "--out_name", "humanized",
        ]
        # Append extra preprocess args (e.g. --no_skip_ema --no_smooth_jerk)
        if args.preprocess_args:
            import shlex
            cmd += shlex.split(args.preprocess_args)
        run_cmd(cmd, f"PREPROCESS (humanize demo — preprocessor v{args.preprocessor_version})")

    if "preprocess" in args.steps:
        _do_preprocess()

    # ══════════════════════════════════════════════════════════════
    #  Step 2: Replay  (with retry logic)
    # ══════════════════════════════════════════════════════════════
    hum_replay_attempts = 0
    hum_reprocess_cycles = 0
    hum_replay_success = False
    orig_replay_attempts = 0
    orig_replay_success = False

    if "replay" in args.steps:
        do_humanized = args.replay_mode in ("humanized", "both")
        do_original  = args.replay_mode in ("original", "both")

        max_retries = args.max_replay_retries
        max_cycles = args.max_reprocess_cycles

        # ── Humanized replay with retry + reprocess cycles ──
        if do_humanized:
            if not os.path.isfile(humanized_npz):
                print(f"[WARN] {humanized_npz} not found — skipping humanized replay.")
                print(f"       Run with --steps preprocess first.")
            else:
                success_file = os.path.join(humanized_demo_dir,
                                            f"success_demo_{args.demo_idx}.txt")

                for cycle in range(1, max_cycles + 1):
                    hum_reprocess_cycles = cycle

                    # Replay up to max_retries times
                    for attempt in range(1, max_retries + 1):
                        hum_replay_attempts += 1
                        print(f"\n  [Humanized replay] cycle {cycle}/{max_cycles}, "
                              f"attempt {attempt}/{max_retries} "
                              f"(total attempts: {hum_replay_attempts})")

                        cmd = [
                            sys.executable, "A_libero_joint_replay.py",
                            "--hdf5", hdf5,
                            "--suite", args.suite,
                            "--demo_idx", str(args.demo_idx),
                            "--control_freq", str(args.control_freq),
                            "--speed", str(args.speed),
                            "--humanized_npz", humanized_npz,
                            "--out_video", video_path,
                            "--out_success_dir", humanized_demo_dir,
                        ]
                        if args.no_save_views:
                            cmd.append("--no_save_views")
                        elif args.save_views:
                            cmd += ["--save_views"] + args.save_views
                        if args.collect_obs:
                            cmd.append("--collect_obs")
                        else:
                            cmd.append("--no_collect_obs")
                        if args.kp_overshoot is not None:
                            cmd += ["--kp_overshoot", str(args.kp_overshoot)]
                        if args.clip_margin is not None:
                            cmd += ["--clip_margin", str(args.clip_margin)]
                        if args.inner_kp is not None:
                            cmd += ["--inner_kp", str(args.inner_kp)]
                        if args.inner_kd is not None:
                            cmd += ["--inner_kd", str(args.inner_kd)]
                        if args.output_max_scale is not None:
                            cmd += ["--output_max_scale", str(args.output_max_scale)]
                        if args.use_feedforward:
                            cmd.append("--use_feedforward")

                        ok = run_cmd(cmd, f"REPLAY humanized (cycle {cycle}, attempt {attempt})",
                                     allow_fail=True)
                        if not ok:
                            continue

                        # Check success file
                        if _check_success_file(success_file, "task_success"):
                            hum_replay_success = True
                            print(f"  [Humanized replay] SUCCESS on cycle {cycle}, attempt {attempt}")
                            break
                        else:
                            print(f"  [Humanized replay] FAIL on cycle {cycle}, attempt {attempt}")

                    if hum_replay_success:
                        break

                    # If all retries failed and more cycles remain, reprocess
                    if cycle < max_cycles:
                        print(f"\n  [Reprocess] Cycle {cycle} exhausted, "
                              f"re-running preprocess for cycle {cycle+1}...")
                        _do_preprocess()

                # Record attempt info
                _append_attempt_info(
                    os.path.join(humanized_demo_dir,
                                 f"success_demo_{args.demo_idx}.txt"),
                    "hum_replay",
                    hum_replay_attempts,
                    hum_replay_success,
                )

                if not hum_replay_success:
                    print(f"\n  [Humanized replay] GAVE UP after {hum_replay_attempts} "
                          f"total attempts ({max_cycles} cycles × {max_retries} retries)")

        # ── Original demo replay with retries ──
        if do_original:
            tmp_orig_dir = os.path.join(humanized_demo_dir, "_tmp_orig_replay")
            os.makedirs(tmp_orig_dir, exist_ok=True)

            for attempt in range(1, max_retries + 1):
                orig_replay_attempts = attempt
                print(f"\n  [Original replay] attempt {attempt}/{max_retries}")

                cmd_orig = [
                    sys.executable, "A_libero_joint_replay.py",
                    "--hdf5", hdf5,
                    "--suite", args.suite,
                    "--demo_idx", str(args.demo_idx),
                    "--control_freq", str(args.control_freq),
                    "--speed", str(args.speed),
                    "--out_video", video_original_path,
                    "--out_success_dir", tmp_orig_dir,
                    "--no_save_views",
                    "--no_collect_obs",
                ]
                ok = run_cmd(cmd_orig,
                             f"REPLAY original (attempt {attempt})",
                             allow_fail=True)

                if ok:
                    tmp_success = os.path.join(tmp_orig_dir,
                                               f"success_demo_{args.demo_idx}.txt")
                    if _check_success_file(tmp_success, "task_success"):
                        orig_replay_success = True
                        print(f"  [Original replay] SUCCESS on attempt {attempt}")
                        break
                    else:
                        print(f"  [Original replay] FAIL on attempt {attempt}")

            # Merge original demo success into the humanized success file
            tmp_success = os.path.join(tmp_orig_dir,
                                       f"success_demo_{args.demo_idx}.txt")
            target_success = os.path.join(humanized_demo_dir,
                                          f"success_demo_{args.demo_idx}.txt")
            _merge_demo_replay_success(tmp_success, target_success)

            # Record original attempt info
            _append_attempt_info(target_success, "orig_replay",
                                 orig_replay_attempts, orig_replay_success)

            # Clean up temp dir
            shutil.rmtree(tmp_orig_dir, ignore_errors=True)

            if not orig_replay_success:
                print(f"\n  [Original replay] GAVE UP after {orig_replay_attempts} attempts")

    # ══════════════════════════════════════════════════════════════
    #  Step 3: Sim View (replay smooth joint_states_sim)
    # ══════════════════════════════════════════════════════════════
    if "sim_view" in args.steps:
        if not os.path.isfile(humanized_sim_npz):
            print(f"[WARN] {humanized_sim_npz} not found — skipping sim_view.")
            print(f"       Run with --steps replay first.")
        else:
            cmd = [
                sys.executable, "A_libero_sim_view.py",
                "--sim_npz", humanized_sim_npz,
                "--hdf5", hdf5,
                "--suite", args.suite,
                "--demo_idx", str(args.demo_idx),
                "--control_freq", str(args.control_freq),
                "--speed", str(args.speed),
                "--out_video", video_sim_path,
            ]
            run_cmd(cmd, "SIM_VIEW (replay smooth joint_states_sim)")

    # ══════════════════════════════════════════════════════════════
    #  Step 4: Snapshot (optional, default off)
    # ══════════════════════════════════════════════════════════════
    if "snapshot" in args.steps:
        if not os.path.isfile(humanized_npz):
            print(f"[WARN] {humanized_npz} not found — skipping snapshot.")
        else:
            snapshot_dir = os.path.join(humanized_demo_dir, "snapshot")
            os.makedirs(snapshot_dir, exist_ok=True)
            cmd = [
                sys.executable, "A_human_joint_snapshot.py",
                "--npz", humanized_npz,
                "--hdf5", hdf5,
                "--demo_idx", str(args.demo_idx),
                "--suite", args.suite,
                "--out_dir", snapshot_dir,
            ]
            run_cmd(cmd, "SNAPSHOT (joint visualisation)")

    # ══════════════════════════════════════════════════════════════
    #  Step 5: Evaluate
    # ══════════════════════════════════════════════════════════════
    if "eval" in args.steps:
        if not os.path.isfile(humanized_npz):
            print(f"[WARN] {humanized_npz} not found — skipping eval.")
            print(f"       Run with --steps preprocess first.")
        else:
            cmd = [
                sys.executable, "A_human_likeness_evaluate.py",
                "--npz", humanized_npz,
                "--suite", args.suite,
                "--control_freq", str(args.control_freq),
                "--out_dir", eval_dir,
            ]
            if args.no_noMJE:
                cmd.append("--no_noMJE")
            # Add sim_npz if replay was done
            if os.path.isfile(humanized_sim_npz):
                cmd += ["--sim_npz", humanized_sim_npz]
            run_cmd(cmd, "EVALUATE (human-likeness metrics)")

    # ══════════════════════════════════════════════════════════════
    #  Done
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*70}")
    print(f"  Root: {root}/")
    print(f"    +-- humanized_demo/{demo_tag}/")
    if os.path.isfile(humanized_npz):
        print(f"    |     humanized.npz")
    if os.path.isfile(humanized_sim_npz):
        print(f"    |     humanized_sim.npz")
    success_file = os.path.join(humanized_demo_dir, f"success_demo_{args.demo_idx}.txt")
    if os.path.isfile(success_file):
        print(f"    |     {os.path.basename(success_file)}")
    if os.path.isdir(os.path.join(humanized_demo_dir, "obs")):
        print(f"    |     obs/")
    print(f"    +-- eval/{demo_tag}/")
    for sub in ["eval_demo", "eval_human", "eval_sim", "compare_human", "compare_sim", "compare_all"]:
        if os.path.isdir(os.path.join(eval_dir, sub)):
            print(f"    |     {sub}/")
    print(f"    +-- video/")
    if os.path.isfile(video_path):
        print(f"    |     {os.path.basename(video_path)}")
    print(f"    +-- video_original/")
    if os.path.isfile(video_original_path):
        print(f"    |     {os.path.basename(video_original_path)}")
    print(f"    +-- video_sim/")
    if os.path.isfile(video_sim_path):
        print(f"          {os.path.basename(video_sim_path)}")
    print()


if __name__ == "__main__":
    main()
