#!/usr/bin/env python3
# A_projector_check_suite.py
"""
Suite-level test orchestrator.

Runs A_projector_check_task.py across multiple LIBERO suites and produces
a combined summary table.

Usage:
  # Test v17 projector on all standard suites (excluding libero_90)
  python A_projector_check_suite.py --projector 17

  # Test specific suites
  python A_projector_check_suite.py --projector 17 --suites libero_10 libero_goal

  # Compare v16 (original preprocessor) vs v17 (approach-aware)
  python A_projector_check_suite.py --projector 16 --preprocessor 1
  python A_projector_check_suite.py --projector 17 --preprocessor 2
"""

import argparse
import os
import subprocess
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SUITES = ["libero_10", "libero_goal", "libero_object", "libero_spatial"]


def run(cmd, tag="CMD"):
    print(f"\n{'━'*70}")
    print(f"  [{tag}]")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'━'*70}")
    t0 = time.time()
    ret = subprocess.run(cmd, cwd=SCRIPTS_DIR)
    dt = time.time() - t0
    status = "OK" if ret.returncode == 0 else f"FAIL(rc={ret.returncode})"
    print(f"  [{tag}] {status} ({dt:.1f}s)")
    return ret.returncode


def parse_check_summary(path):
    """Parse check_summary_v*.txt from A_projector_check_task.py."""
    info = {}
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" not in line or line.startswith("#"):
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            info[key] = val
    return info


def main():
    ap = argparse.ArgumentParser(
        description="Suite-level orchestrator for humanisation check")
    ap.add_argument("--suites", nargs="+", default=DEFAULT_SUITES,
                    help=f"Suites to test (default: {DEFAULT_SUITES})")
    ap.add_argument("--projector", type=int, default=17,
                    help="Projector version (default: 17)")
    ap.add_argument("--preprocessor", type=int, default=2, choices=[1, 2],
                    help="Preprocessor version (default: 2)")
    ap.add_argument("--demo_idx", type=int, default=0,
                    help="Demo index (default: 0)")
    ap.add_argument("--root_dir", default=None,
                    help="Override root directory for all suites")
    ap.add_argument("--steps", nargs="+",
                    default=["preprocess", "replay", "eval"],
                    choices=["preprocess", "replay", "eval"],
                    help="Pipeline steps (default: preprocess replay eval)")
    ap.add_argument("--replay_mode", default="both",
                    choices=["humanized", "original", "both"],
                    help="Replay mode (default: both)")
    # Approach params pass-through
    ap.add_argument("--speed_thresh_frac", type=float, default=0.15)
    ap.add_argument("--gripper_lead", type=int, default=20)
    ap.add_argument("--gripper_lag", type=int, default=10)
    ap.add_argument("--blend_sigma", type=float, default=5.0)
    args = ap.parse_args()

    if args.root_dir:
        check_root = os.path.abspath(args.root_dir)
    else:
        check_root = os.path.join(SCRIPTS_DIR, "result",
                                  f"check_v{args.projector}")

    print(f"{'━'*70}")
    print(f"  SUITE CHECK — projector=v{args.projector}  preprocessor=v{args.preprocessor}")
    print(f"  Suites: {args.suites}")
    print(f"  Root:   {check_root}")
    print(f"{'━'*70}\n")

    suite_results = {}
    total_t0 = time.time()

    for suite in args.suites:
        print(f"\n{'█'*70}")
        print(f"  SUITE: {suite}")
        print(f"{'█'*70}")

        cmd = [
            sys.executable, "A_projector_check_task.py",
            "--suite", suite,
            "--projector", str(args.projector),
            "--preprocessor", str(args.preprocessor),
            "--demo_idx", str(args.demo_idx),
            "--root_dir", check_root,
            "--replay_mode", args.replay_mode,
            "--speed_thresh_frac", str(args.speed_thresh_frac),
            "--gripper_lead", str(args.gripper_lead),
            "--gripper_lag", str(args.gripper_lag),
            "--blend_sigma", str(args.blend_sigma),
            "--steps",
        ] + args.steps

        rc = run(cmd, f"CHECK {suite}")

        # Parse the summary
        summary_path = os.path.join(check_root, suite,
                                    f"check_summary_v{args.projector}_demo{args.demo_idx}.txt")
        info = parse_check_summary(summary_path)
        suite_results[suite] = {
            "rc": rc,
            "info": info,
        }

    total_dt = time.time() - total_t0

    # ═══════════════════════════════════════════════════════════
    #  Combined Summary
    # ═══════════════════════════════════════════════════════════
    print(f"\n\n{'═'*80}")
    print(f"  COMBINED SUMMARY — projector=v{args.projector}  "
          f"preprocessor=v{args.preprocessor}  demo_idx={args.demo_idx}")
    print(f"{'═'*80}")

    hdr = f"{'Suite':<20} {'Success':>12} {'Demo Success':>14} {'Unified':>9} {'noMJE':>8} {'Time':>8}"
    print(hdr)
    print("─" * len(hdr))

    total_success = 0
    total_tasks = 0
    total_demo_success = 0
    all_unified = []
    all_noMJE = []

    for suite in args.suites:
        sr = suite_results[suite]
        if sr["info"] is None:
            print(f"{suite:<20} {'ERROR':>12}")
            continue

        info = sr["info"]
        succ_rate = info.get("success_rate", "?")
        demo_rate = info.get("demo_success_rate", "?")
        unified = info.get("avg_unified", "?")
        noMJE = info.get("avg_noMJE", "?")
        t = info.get("total_time", "?")

        # Parse success rates for totals
        if "/" in str(succ_rate):
            s, n = succ_rate.split("/")
            total_success += int(s)
            total_tasks += int(n)
        if "/" in str(demo_rate):
            s, n = demo_rate.split("/")
            total_demo_success += int(s)
        try:
            all_unified.append(float(unified))
        except (ValueError, TypeError):
            pass
        try:
            all_noMJE.append(float(noMJE))
        except (ValueError, TypeError):
            pass

        # Format unified/noMJE
        try:
            u_str = f"{float(unified):.4f}"
        except (ValueError, TypeError):
            u_str = str(unified)
        try:
            nm_str = f"{float(noMJE):.4f}"
        except (ValueError, TypeError):
            nm_str = str(noMJE)

        print(f"{suite:<20} {succ_rate:>12} {demo_rate:>14} {u_str:>9} {nm_str:>8} {t:>8}")

    print("─" * len(hdr))
    avg_u = sum(all_unified) / len(all_unified) if all_unified else 0
    avg_nm = sum(all_noMJE) / len(all_noMJE) if all_noMJE else 0
    print(f"{'TOTAL':<20} {total_success}/{total_tasks:>9} "
          f"{total_demo_success}/{total_tasks:>11} {avg_u:>9.4f} {avg_nm:>8.4f} {total_dt:>7.0f}s")
    print(f"{'═'*80}\n")

    # Save combined summary
    combined_path = os.path.join(check_root,
                                 f"combined_summary_v{args.projector}_demo{args.demo_idx}.txt")
    with open(combined_path, "w") as f:
        f.write(f"# Combined Summary: projector=v{args.projector}  "
                f"preprocessor=v{args.preprocessor}  demo_idx={args.demo_idx}\n\n")
        f.write(f"total_success = {total_success}/{total_tasks}\n")
        f.write(f"total_demo_success = {total_demo_success}/{total_tasks}\n")
        f.write(f"avg_unified = {avg_u:.6f}\n")
        f.write(f"avg_noMJE = {avg_nm:.6f}\n")
        f.write(f"total_time = {total_dt:.1f}s\n\n")

        for suite in args.suites:
            sr = suite_results[suite]
            if sr["info"]:
                f.write(f"[{suite}]\n")
                for k, v in sr["info"].items():
                    f.write(f"  {k} = {v}\n")
                f.write("\n")

    print(f"[OK] Combined summary saved to {combined_path}")


if __name__ == "__main__":
    main()
