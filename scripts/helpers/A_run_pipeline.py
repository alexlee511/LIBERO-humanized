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
  └── video/
      ├── video_humanized/
      │   └── demo_{idx:02d}_replay_joint.mp4
      ├── video_original/
      │   └── demo_{idx:02d}_replay_joint.mp4
      ├── video_sim/
      │   └── demo_{idx:02d}_replay_sim.mp4   (sim_view step)
      └── video_compare/
          └── demo_{idx:02d}_compare.mp4       (side-by-side hum vs orig)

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
import shlex
import shutil
import subprocess
import sys
import tempfile

PHASE_DETECT_CHOICES = ("gripper", "object", "articulation")
CONTROL_SMOOTH_CHOICES = ("cap", "smooth")


def infer_task_name(hdf5_path):
    """Extract task name from HDF5 filename (strip '_demo.hdf5' suffix)."""
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[: -len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[: -len(".hdf5")]
    return base


def _normalize_multi_choice_args(values, valid_choices, arg_name):
    if values is None:
        return None

    if values == []:
        return []

    normalized = []
    seen = set()
    for raw in values:
        for part in str(raw).split(","):
            item = part.strip().lower()
            if not item:
                continue
            if item not in valid_choices:
                raise ValueError(
                    f"{arg_name}: invalid choice '{item}'. Valid choices: {', '.join(valid_choices)}"
                )
            if item not in seen:
                normalized.append(item)
                seen.add(item)

    if not normalized:
        raise ValueError(f"{arg_name}: at least one choice is required")
    return normalized


def _build_preprocess_cmd_args(preprocess_args, phase_detect, control_smooth):
    cmd_args = shlex.split(preprocess_args) if preprocess_args else []
    if phase_detect:
        cmd_args += ["--phase_detect"] + phase_detect
    if control_smooth == []:
        cmd_args += ["--no_control_smooth"]
    elif control_smooth:
        cmd_args += ["--control_smooth"] + control_smooth
    return cmd_args


def _build_output_name_suffix(phase_detect, control_smooth):
    parts = []
    if phase_detect:
        parts.append(f"pd-{'-'.join(phase_detect)}")
    if control_smooth == []:
        parts.append("cs-none")
    elif control_smooth:
        parts.append(f"cs-{'-'.join(control_smooth)}")
    return f"_{'_'.join(parts)}" if parts else ""


def run_cmd(cmd, description, allow_fail=False):
    """Run a subprocess command, streaming output in real-time.
    If allow_fail=True, returns True/False instead of calling sys.exit."""
    print(f"\n{'='*70}")
    print(f"  [{description}]")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'='*70}\n")
    ret = subprocess.run(cmd, cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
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
    ap.add_argument("--orig_root_dir", default=None,
                    help="Root directory for original (un-humanized) replay data. "
                         "Used by video_compare step to find orig humanized_sim.npz.")
    ap.add_argument(
        "--steps",
        nargs="+",
        default=["preprocess", "replay", "sim_view", "eval"],
        choices=["preprocess", "replay", "sim_view", "snapshot", "eval", "video_compare"],
        help="Which pipeline steps to run (default: preprocess replay sim_view eval).",
    )
    ap.add_argument("--method", default="preprocessor",
                    choices=["preprocessor"],
                    help="Humanization method (only 'preprocessor' is supported).")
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
    ap.add_argument("--lead_compensation", type=float, default=None,
                    help="Lead compensation gain K_lead >= 0. Target is shifted forward by "
                         "K_lead * (q[t+1]-q[t]) to compensate for tracking lag. Default: 0 (off).")
    ap.add_argument("--per_joint_lead", action="store_true", default=False,
                    help="Enable per-joint lead compensation with empirically measured gains.")
    ap.add_argument("--adaptive_kp", action="store_true", default=False,
                    help="Enable adaptive Kp: higher during transit, lower during approach.")
    ap.add_argument("--kp_transit", type=float, default=None,
                    help="Kp during transit phase for adaptive Kp. Default: 4.5.")
    ap.add_argument("--kp_approach", type=float, default=None,
                    help="Kp during approach phase for adaptive Kp. Default: 2.0.")
    ap.add_argument("--max_replay_retries", type=int, default=3,
                    help="Legacy: max replay retries (default: 3). "
                         "Prefer --max_hum_retries / --max_orig_retries.")
    ap.add_argument("--max_hum_retries", type=int, default=10,
                    help="Max replay retries for humanized replay (default: 10).")
    ap.add_argument("--max_orig_retries", type=int, default=3,
                    help="Max replay retries for original demo replay (default: 3).")
    ap.add_argument("--max_reprocess_cycles", type=int, default=3,
                    help="Max reprocess cycles: if humanized replay fails all retries, "
                         "re-run preprocess+replay. Total cycles (default: 3).")
    ap.add_argument("--preprocessor_version", type=int, default=6,
                    help="Preprocessor version (5 or 6). Default: 6 (tiered approach).")
    ap.add_argument("--preprocess_args", type=str, default="",
                    help="Extra CLI args forwarded to the preprocessor, "
                         "e.g. '--no_skip_ema --no_smooth_jerk'.")
    ap.add_argument("--phase_detect", nargs="+", default=None,
                    help="Preprocessor phase detectors to enable: gripper, object, articulation. "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--control_smooth", nargs="+", default=None,
                    help="Preprocessor control stages to enable: cap (Phase 2), smooth (Phase 3). "
                         "Accepts space-separated and/or comma-separated values.")
    ap.add_argument("--no_control_smooth", dest="control_smooth",
                    action="store_const", const=[],
                    help="Disable both preprocessor control stages and label outputs with cs-none.")
    ap.add_argument("--init_humanized_pose", action="store_true", default=False,
                    help="Replace arm joints in states[0] with q_human[0] from humanized_npz "
                         "before calling env.set_init_state(). Avoids initial erratic movement.")
    ap.add_argument("--per_joint_kp", action="store_true", default=False,
                    help="Enable per-joint kp/kd tuning (J6 overdamped).")
    ap.add_argument("--j6_kp", type=float, default=None,
                    help="Override inner_kp for J6 wrist_flex.")
    ap.add_argument("--j6_kd_ratio", type=float, default=None,
                    help="Damping ratio for J6 (1.0=critical, 1.5=overdamped).")
    ap.add_argument("--substep_interp", type=int, default=None,
                    help="Sub-step interpolation per demo frame (0=off, 5=100Hz).")
    args = ap.parse_args()
    try:
        args.phase_detect = _normalize_multi_choice_args(
            args.phase_detect, PHASE_DETECT_CHOICES, "--phase_detect"
        )
        args.control_smooth = _normalize_multi_choice_args(
            args.control_smooth, CONTROL_SMOOTH_CHOICES, "--control_smooth"
        )
    except ValueError as exc:
        ap.error(str(exc))

    # If --projector not explicitly provided, use default 20 (SC_notail+smooth)
    projector_explicit = args.projector is not None
    if args.projector is None:
        args.projector = 20

    # ── Resolve paths ──
    hdf5 = os.path.abspath(args.hdf5)
    task_name = infer_task_name(hdf5)
    scripts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    output_name_suffix = _build_output_name_suffix(
        args.phase_detect,
        args.control_smooth,
    )

    # Root directory: always use {task_name}_demo by default, with an optional
    # suffix when explicit phase/control selectors are provided.
    if args.root_dir:
        root = os.path.abspath(args.root_dir)
    else:
        root = os.path.join(scripts_dir, f"{task_name}_demo{output_name_suffix}")

    demo_tag = f"demo_{args.demo_idx:02d}"

    humanized_demo_dir = os.path.join(root, "humanized_demo", demo_tag)
    eval_dir           = os.path.join(root, "eval", demo_tag)
    # Video directory structure:
    #   {root}/video/
    #   ├── video_humanized/   ← humanized replay videos
    #   ├── video_original/    ← original demo replay videos
    #   ├── video_sim/         ← sim_view replay videos
    #   └── video_compare/     ← side-by-side comparison videos
    video_parent_dir   = os.path.join(root, "video")
    video_dir          = os.path.join(video_parent_dir, "video_humanized")
    video_original_dir = os.path.join(video_parent_dir, "video_original")
    video_sim_dir      = os.path.join(video_parent_dir, "video_sim")
    video_compare_dir  = os.path.join(video_parent_dir, "video_compare")

    # Create directories
    for d in [humanized_demo_dir, eval_dir, video_dir, video_original_dir, video_sim_dir, video_compare_dir]:
        os.makedirs(d, exist_ok=True)

    # Derived file paths
    humanized_npz      = os.path.join(humanized_demo_dir, "humanized.npz")
    humanized_sim_npz  = os.path.join(humanized_demo_dir, "humanized_sim.npz")
    video_path         = os.path.join(video_dir, f"{demo_tag}_replay_joint.mp4")
    video_original_path = os.path.join(video_original_dir, f"{demo_tag}_replay_joint.mp4")
    video_sim_path     = os.path.join(video_sim_dir, f"{demo_tag}_replay_sim.mp4")
    video_compare_path = os.path.join(video_compare_dir, f"{demo_tag}_compare.mp4")

    print(f"[Pipeline] task_name   = {task_name}")
    print(f"[Pipeline] hdf5        = {hdf5}")
    print(f"[Pipeline] root        = {root}")
    print(f"[Pipeline] demo_tag    = {demo_tag}")
    print(f"[Pipeline] steps       = {args.steps}")
    print(f"[Pipeline] method      = {args.method}")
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
        cmd += _build_preprocess_cmd_args(
            args.preprocess_args,
            args.phase_detect,
            args.control_smooth,
        )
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

        max_hum_retries = args.max_hum_retries
        max_orig_retries = args.max_orig_retries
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

                    # Replay up to max_hum_retries times
                    for attempt in range(1, max_hum_retries + 1):
                        hum_replay_attempts += 1
                        print(f"\n  [Humanized replay] cycle {cycle}/{max_cycles}, "
                              f"attempt {attempt}/{max_hum_retries} "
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
                        if args.lead_compensation is not None:
                            cmd += ["--lead_compensation", str(args.lead_compensation)]
                        if args.per_joint_lead:
                            cmd.append("--per_joint_lead")
                        if args.adaptive_kp:
                            cmd.append("--adaptive_kp")
                        if args.kp_transit is not None:
                            cmd += ["--kp_transit", str(args.kp_transit)]
                        if args.kp_approach is not None:
                            cmd += ["--kp_approach", str(args.kp_approach)]
                        if args.init_humanized_pose:
                            cmd.append("--init_humanized_pose")
                        if args.per_joint_kp:
                            cmd.append("--per_joint_kp")
                        if args.j6_kp is not None:
                            cmd += ["--j6_kp", str(args.j6_kp)]
                        if args.j6_kd_ratio is not None:
                            cmd += ["--j6_kd_ratio", str(args.j6_kd_ratio)]
                        if args.substep_interp is not None:
                            cmd += ["--substep_interp", str(args.substep_interp)]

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
                          f"total attempts ({max_cycles} cycles × {max_hum_retries} retries)")

        # ── Original demo replay with retries ──
        if do_original:
            tmp_orig_dir = os.path.join(humanized_demo_dir, "_tmp_orig_replay")
            os.makedirs(tmp_orig_dir, exist_ok=True)

            for attempt in range(1, max_orig_retries + 1):
                orig_replay_attempts = attempt
                print(f"\n  [Original replay] attempt {attempt}/{max_orig_retries}")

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
                sys.executable, os.path.join("analysis", "A_libero_sim_view.py"),
                "--sim_npz", humanized_sim_npz,
                "--hdf5", hdf5,
                "--suite", args.suite,
                "--demo_idx", str(args.demo_idx),
                "--control_freq", str(args.control_freq),
                "--speed", str(args.speed),
                "--out_video", video_sim_path,
            ]
            if args.init_humanized_pose:
                cmd += ["--init_humanized_pose", "--humanized_npz", humanized_npz]
            if args.inner_kp is not None:
                cmd += ["--inner_kp", str(args.inner_kp)]
            if args.inner_kd is not None:
                cmd += ["--inner_kd", str(args.inner_kd)]
            if args.clip_margin is not None:
                cmd += ["--clip_margin", str(args.clip_margin)]
            if args.output_max_scale is not None:
                cmd += ["--output_max_scale", str(args.output_max_scale)]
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
                sys.executable, os.path.join("analysis", "A_human_joint_snapshot.py"),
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
    #  Step 6: Video Compare (side-by-side humanized vs original)
    # ══════════════════════════════════════════════════════════════
    if "video_compare" in args.steps:
        import cv2
        import numpy as np

        # Use humanized_sim.npz which has agentview_rgb from sim replay
        compare_npz = humanized_sim_npz
        if not os.path.isfile(compare_npz):
            print(f"[WARN] {compare_npz} not found — skipping video_compare.")
            print(f"       Run with --steps replay first.")
        else:
            # Locate original sim NPZ (uses original_demo/original_sim.npz naming)
            orig_sim_npz_path = None
            if args.orig_root_dir:
                # Try new naming first (original_demo/original_sim.npz)
                orig_sim_npz_path = os.path.join(
                    args.orig_root_dir, "original_demo", demo_tag,
                    "original_sim.npz")
                if not os.path.isfile(orig_sim_npz_path):
                    # Fallback to legacy naming (humanized_demo/humanized_sim.npz)
                    orig_sim_npz_path = os.path.join(
                        args.orig_root_dir, "humanized_demo", demo_tag,
                        "humanized_sim.npz")
            if orig_sim_npz_path is None or not os.path.isfile(orig_sim_npz_path):
                print(f"[WARN] Original sim NPZ not found — skipping video_compare.")
                print(f"       Use --orig_root_dir to specify the original replay root.")
            else:
                print(f"[VIDEO_COMPARE] humanized: {compare_npz}")
                print(f"[VIDEO_COMPARE] original:  {orig_sim_npz_path}")

                hum_data = np.load(compare_npz, allow_pickle=True)
                orig_data = np.load(orig_sim_npz_path, allow_pickle=True)

                hum_rgb = hum_data["agentview_rgb"]    # (T, H, W, 3)
                orig_rgb = orig_data["agentview_rgb"]

                # Read success status
                success_file = os.path.join(humanized_demo_dir,
                                            f"success_demo_{args.demo_idx}.txt")
                hum_ok = _check_success_file(success_file, "task_success")

                orig_success_file = os.path.join(
                    os.path.dirname(orig_sim_npz_path),
                    f"success_demo_{args.demo_idx}.txt")
                orig_ok = _check_success_file(orig_success_file, "task_success")

                T = min(len(hum_rgb), len(orig_rgb))
                H, W = hum_rgb.shape[1], hum_rgb.shape[2]
                out_W = W * 2 + 10
                out_H = H + 30

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(video_compare_path, fourcc, 20,
                                         (out_W, out_H))

                hum_label = f"HUMANIZED ({'PASS' if hum_ok else 'FAIL'})"
                orig_label = f"ORIGINAL ({'PASS' if orig_ok else 'FAIL'})"

                for t in range(T):
                    frame = np.zeros((out_H, out_W, 3), dtype=np.uint8)
                    cv2.putText(frame, hum_label, (10, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0) if hum_ok else (0, 0, 255), 1)
                    cv2.putText(frame, orig_label, (W + 20, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0) if orig_ok else (0, 0, 255), 1)

                    h_bgr = cv2.cvtColor(hum_rgb[t], cv2.COLOR_RGB2BGR)
                    o_bgr = cv2.cvtColor(orig_rgb[t], cv2.COLOR_RGB2BGR)
                    # Flip vertically to correct camera orientation
                    h_bgr = cv2.flip(h_bgr, 0)
                    o_bgr = cv2.flip(o_bgr, 0)

                    frame[30:30+H, 0:W] = h_bgr
                    frame[30:30+H, W+10:W+10+W] = o_bgr

                    cv2.putText(frame, f"t={t}/{T}", (out_W//2-30, out_H-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                (200, 200, 200), 1)
                    writer.write(frame)

                writer.release()
                print(f"[VIDEO_COMPARE] {T} frames -> {video_compare_path}")

                # human_fail: copy to subfolder if hum=FAIL & orig=PASS
                if not hum_ok and orig_ok:
                    import shutil
                    human_fail_dir = os.path.join(video_compare_dir, "human_fail")
                    os.makedirs(human_fail_dir, exist_ok=True)
                    hf_path = os.path.join(human_fail_dir,
                                           os.path.basename(video_compare_path))
                    shutil.copy2(video_compare_path, hf_path)
                    print(f"[HUMAN_FAIL] Copied to {hf_path}")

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
    print(f"    |   +-- video_humanized/")
    if os.path.isfile(video_path):
        print(f"    |   |     {os.path.basename(video_path)}")
    print(f"    |   +-- video_original/")
    if os.path.isfile(video_original_path):
        print(f"    |   |     {os.path.basename(video_original_path)}")
    print(f"    |   +-- video_sim/")
    if os.path.isfile(video_sim_path):
        print(f"    |   |     {os.path.basename(video_sim_path)}")
    print(f"    |   +-- video_compare/")
    if os.path.isfile(video_compare_path):
        print(f"    |         {os.path.basename(video_compare_path)}")
    print()


if __name__ == "__main__":
    main()
