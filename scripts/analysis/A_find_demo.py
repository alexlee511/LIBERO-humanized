#!/usr/bin/env python3
"""
A_find_demo.py
═══════════════════════════════════════════════════════════════
Find demos matching success/fail criteria and HL-score gap constraints
across multiple humanization result directories.

Each result directory has a human-readable label:
  orig     → Original           result/original_npz/libero_10
  pure_ik  → Pure-IK            result/humanized_npz/libero_10_humanized_vbasep23
  liu_ik   → Liu-IK             result/humanized_npz/libero_10_humanized_vbasep21
  hrr_ik   → HRR-IK             result/humanized_npz/libero_10_humanized_vbasep22
  ours     → Ours (TH-IK)       result/humanized_npz/libero_10_humanized

Usage examples:

  # Find demos where Original succeeds, HRR-IK fails, and Ours > Original HL gap is biggest
  python A_find_demo.py \
    --success orig pure_ik liu_ik ours \
    --fail hrr_ik \
    --gap1 ours orig \
    --gap2 orig pure_ik

  # Find demos where all succeed and Ours has biggest gap over Pure-IK
  python A_find_demo.py \
    --success orig pure_ik liu_ik hrr_ik ours \
    --gap1 ours pure_ik

  # Exclude a specific task
  python A_find_demo.py \
    --success orig pure_ik liu_ik ours --fail hrr_ik \
    --gap1 ours orig \
    --exclude_task KS6

  # Use for libero_90
  python A_find_demo.py --suite libero_90 \
    --success orig ours --gap1 ours orig

Output: prints ranked candidates and the BEST demo info (task, demo index,
        NPZ paths for each version, labels).

Can be used programmatically: A_find_demo.find_demos(args) -> list of candidates.
"""

import argparse
import json
import os
import sys

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# ═══════════════════════════════════════════════════════════════
#  Directory registry — maps version keys to (label, default path)
# ═══════════════════════════════════════════════════════════════

VERSION_REGISTRY = {
    "orig":    {"label": "Original",      "path": "result/original_npz/libero_10"},
    "pure_ik": {"label": "Pure-IK",       "path": "result/humanized_npz/libero_10_humanized_vbasep23"},
    "liu_ik":  {"label": "Liu-IK",        "path": "result/humanized_npz/libero_10_humanized_vbasep21"},
    "hrr_ik":  {"label": "HRR-IK",        "path": "result/humanized_npz/libero_10_humanized_vbasep22"},
    "th_ik":   {"label": "Ours (TH-IK)",  "path": "result/humanized_npz/libero_10_humanized"},
    "scae":    {"label": "Ours (SCAE)",   "path": "result/humanized_npz/libero_10_humanized_scae"},
}

# Valid version keys (for argparse choices)
VERSION_KEYS = list(VERSION_REGISTRY.keys())

# ═══════════════════════════════════════════════════════════════
#  Task maps (libero_10 and libero_90)
# ═══════════════════════════════════════════════════════════════

TASK_MAP_10 = {
    'KS3':  'KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it',
    'KS4':  'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it',
    'KS6':  'KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it',
    'KS8':  'KITCHEN_SCENE8_put_both_moka_pots_on_the_stove',
    'LR1':  'LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket',
    'LR2a': 'LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket',
    'LR2b': 'LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket',
    'LR5':  'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate',
    'LR6':  'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate',
    'SS1':  'STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy',
}

# Import libero_90 task map if available
try:
    from A_humanized_libero_90 import TASK_MAP as TASK_MAP_90
except ImportError:
    TASK_MAP_90 = {}


def get_task_map(suite):
    if suite == "libero_10":
        return TASK_MAP_10
    elif suite == "libero_90":
        return TASK_MAP_90
    else:
        return {}


# ═══════════════════════════════════════════════════════════════
#  Result directory helpers
# ═══════════════════════════════════════════════════════════════

def resolve_dirs(versions, overrides, suite):
    """Build {version_key: absolute_path} from defaults + overrides."""
    dirs = {}
    for vk in versions:
        if overrides and vk in overrides:
            dirs[vk] = os.path.join(SCRIPTS_DIR, overrides[vk])
        else:
            default = VERSION_REGISTRY[vk]["path"]
            if suite != "libero_10":
                default = default.replace("libero_10", suite)
            dirs[vk] = os.path.join(SCRIPTS_DIR, default)
    return dirs


def get_label(vk):
    return VERSION_REGISTRY[vk]["label"]


# ═══════════════════════════════════════════════════════════════
#  Success / HL-score reading
# ═══════════════════════════════════════════════════════════════

def parse_unified(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        for line in f:
            if line.strip().startswith("unified_score"):
                return float(line.split("=")[1].strip())
    return None


def check_success_file(task_dir, demo_idx):
    for subdir in ["humanized_demo", "original_demo"]:
        sf = os.path.join(task_dir, subdir, f"demo_{demo_idx:02d}",
                          f"success_demo_{demo_idx}.txt")
        if os.path.isfile(sf):
            with open(sf) as f:
                for line in f:
                    if "task_success=" in line:
                        return "True" in line
    return None


def get_eval_unified(root, task_full, demo_idx):
    task_dir = os.path.join(root, task_full + "_demo")
    eval_base = os.path.join(task_dir, "eval", f"demo_{demo_idx:02d}")
    for sub in ["eval_sim/eval_sim", "eval_rollout", "eval_sim", "eval_human/eval_human"]:
        u = parse_unified(os.path.join(eval_base, sub, "average_unified.txt"))
        if u is not None:
            return u
    return None


def get_success(root, task_full, demo_idx):
    task_dir = os.path.join(root, task_full + "_demo")
    s = check_success_file(task_dir, demo_idx)
    if s is not None:
        return s
    eval_base = os.path.join(task_dir, "eval", f"demo_{demo_idx:02d}")
    for sub in ["eval_sim/eval_sim", "eval_rollout", "eval_sim"]:
        if os.path.isfile(os.path.join(eval_base, sub, "average_unified.txt")):
            return True
    return False


def get_npz_path(root, task_full, demo_idx):
    """Find the sim NPZ for a given demo."""
    task_dir = os.path.join(root, task_full + "_demo")
    for subdir, fname in [
        ("humanized_demo", "humanized_sim.npz"),
        ("original_demo", "original_sim.npz"),
        ("humanized_demo", "humanized.npz"),
    ]:
        p = os.path.join(task_dir, subdir, f"demo_{demo_idx:02d}", fname)
        if os.path.isfile(p):
            return p
    return None


# ═══════════════════════════════════════════════════════════════
#  Core search
# ═══════════════════════════════════════════════════════════════

def find_demos(args):
    """Search for demos matching criteria. Returns sorted candidates list.

    Each candidate is a dict with:
      task_short, task_full, demo_idx, scores (dict), gaps (dict),
      npz_paths (dict), success (dict)
    """
    task_map = get_task_map(args.suite)
    if not task_map:
        print(f"[ERROR] No task map for suite {args.suite}")
        return []

    all_versions = set()
    if getattr(args, "versions", None):
        all_versions.update(args.versions)
    if args.success:
        all_versions.update(args.success)
    if args.fail:
        all_versions.update(args.fail)
    if args.gap1:
        all_versions.update(args.gap1)
    if args.gap2:
        all_versions.update(args.gap2)
    if args.gap3:
        all_versions.update(args.gap3)
    if args.gap4:
        all_versions.update(args.gap4)
    if not all_versions:
        all_versions = set(VERSION_KEYS)

    dirs = resolve_dirs(all_versions, getattr(args, "dir_overrides", None), args.suite)

    # Verify directories exist
    for vk, d in dirs.items():
        if not os.path.isdir(d):
            print(f"[WARN] Directory not found for {vk}: {d}")

    num_demos = args.num_demos
    exclude_tasks = set(args.exclude_task or [])
    include_tasks_raw = args.include_task or []
    include_tasks_lower = {item.lower() for item in include_tasks_raw}

    candidates = []

    for task_short, task_full in sorted(task_map.items()):
        if include_tasks_lower:
            if task_short.lower() not in include_tasks_lower and task_full.lower() not in include_tasks_lower:
                continue
        if task_short in exclude_tasks:
            continue

        for di in range(num_demos):
            # Check success/fail constraints
            success_map = {}
            skip = False
            for vk in all_versions:
                s = get_success(dirs[vk], task_full, di)
                success_map[vk] = s

            if args.success:
                for vk in args.success:
                    if not success_map.get(vk, False):
                        skip = True
                        break
            if skip:
                continue

            if args.fail:
                for vk in args.fail:
                    if success_map.get(vk, False):
                        skip = True
                        break
            if skip:
                continue

            # Read HL scores
            scores = {}
            for vk in all_versions:
                scores[vk] = get_eval_unified(dirs[vk], task_full, di)

            # Compute primary gap
            gaps = {}
            if args.gap1 and len(args.gap1) == 2:
                a, b = args.gap1
                sa, sb = scores.get(a), scores.get(b)
                if sa is not None and sb is not None:
                    gaps["gap1"] = sa - sb
                    gaps["gap1_pair"] = (a, b)
                else:
                    continue  # skip if missing scores for gap computation
                # Enforce gap1 > 0 (first arg should be bigger)
                if gaps["gap1"] <= 0:
                    continue
            else:
                gaps["gap1"] = 0.0

            # Compute secondary gap
            if args.gap2 and len(args.gap2) == 2:
                a, b = args.gap2
                sa, sb = scores.get(a), scores.get(b)
                if sa is not None and sb is not None:
                    gaps["gap2"] = sa - sb
                    gaps["gap2_pair"] = (a, b)
                else:
                    gaps["gap2"] = 0.0
            else:
                gaps["gap2"] = 0.0

            # Compute tertiary gap
            if args.gap3 and len(args.gap3) == 2:
                a, b = args.gap3
                sa, sb = scores.get(a), scores.get(b)
                if sa is not None and sb is not None:
                    gaps["gap3"] = sa - sb
                    gaps["gap3_pair"] = (a, b)
                else:
                    gaps["gap3"] = 0.0
            else:
                gaps["gap3"] = 0.0

            # Compute quaternary gap
            if args.gap4 and len(args.gap4) == 2:
                a, b = args.gap4
                sa, sb = scores.get(a), scores.get(b)
                if sa is not None and sb is not None:
                    gaps["gap4"] = sa - sb
                    gaps["gap4_pair"] = (a, b)
                else:
                    gaps["gap4"] = 0.0
            else:
                gaps["gap4"] = 0.0

            # Get NPZ paths
            npz_paths = {}
            for vk in all_versions:
                npz_paths[vk] = get_npz_path(dirs[vk], task_full, di)

            candidates.append({
                "task_short": task_short,
                "task_full": task_full,
                "demo_idx": di,
                "scores": scores,
                "gaps": gaps,
                "npz_paths": npz_paths,
                "success": success_map,
            })

    # Sort: primary gap descending, then secondary gap descending
    candidates.sort(key=lambda x: (x["gaps"].get("gap1", 0),
                                    x["gaps"].get("gap2", 0),
                                    x["gaps"].get("gap3", 0),
                                    x["gaps"].get("gap4", 0)),
                    reverse=True)
    return candidates


# ═══════════════════════════════════════════════════════════════
#  Output formatting
# ═══════════════════════════════════════════════════════════════

def print_results(candidates, args, top_n=20):
    all_versions = set()
    if getattr(args, "versions", None):
        all_versions.update(args.versions)
    if args.success:
        all_versions.update(args.success)
    if args.fail:
        all_versions.update(args.fail)
    if args.gap1:
        all_versions.update(args.gap1)
    if args.gap2:
        all_versions.update(args.gap2)
    version_list = sorted(all_versions)

    print(f"\nFound {len(candidates)} candidates")
    if not candidates:
        return

    # Header
    cols = [f"{'Task':<7}", f"{'Demo':>4}"]
    for vk in version_list:
        cols.append(f"{get_label(vk):>12}")
    if args.gap1:
        cols.append(f"{'gap1':>8}")
    if args.gap2:
        cols.append(f"{'gap2':>8}")
    hdr = " ".join(cols)
    print(hdr)
    print("-" * len(hdr))

    for c in candidates[:top_n]:
        parts = [f"{c['task_short']:<7}", f"{c['demo_idx']:>4}"]
        for vk in version_list:
            s = c["scores"].get(vk)
            succ = c["success"].get(vk, False)
            mark = "✓" if succ else "✗"
            if s is not None:
                parts.append(f"{s:>10.4f}{mark}")
            else:
                parts.append(f"{'N/A':>10}{mark}")
        if args.gap1:
            parts.append(f"{c['gaps'].get('gap1', 0):>8.4f}")
        if args.gap2:
            parts.append(f"{c['gaps'].get('gap2', 0):>8.4f}")
        print(" ".join(parts))

    best = candidates[0]
    print(f"\nBEST: {best['task_short']} demo_{best['demo_idx']:02d}")
    print(f"  task_full: {best['task_full']}")
    for vk in version_list:
        npz = best["npz_paths"].get(vk, "N/A")
        succ = best["success"].get(vk, False)
        score = best["scores"].get(vk)
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"  {get_label(vk):15s}: {'OK' if succ else 'FAIL'}  HL={score_str}  {npz}")


def output_json(candidates, args, top_n=5):
    """Output JSON for programmatic use (e.g. by A_soechting_arm_video.py)."""
    all_versions = set()
    if getattr(args, "versions", None):
        all_versions.update(args.versions)
    if args.success:
        all_versions.update(args.success)
    if args.fail:
        all_versions.update(args.fail)
    if args.gap1:
        all_versions.update(args.gap1)
    if args.gap2:
        all_versions.update(args.gap2)
    version_list = sorted(all_versions)

    results = []
    for c in candidates[:top_n]:
        entry = {
            "task_short": c["task_short"],
            "task_full": c["task_full"],
            "demo_idx": c["demo_idx"],
            "versions": {},
        }
        for vk in version_list:
            entry["versions"][vk] = {
                "label": get_label(vk),
                "npz": c["npz_paths"].get(vk),
                "score": c["scores"].get(vk),
                "success": c["success"].get(vk, False),
            }
        entry["gap1"] = c["gaps"].get("gap1", 0)
        entry["gap2"] = c["gaps"].get("gap2", 0)
        results.append(entry)
    return results


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def build_parser():
    ap = argparse.ArgumentParser(
        description="Find demos matching success/fail + HL score gap criteria.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument("--suite", default="libero_10",
                    help="Suite name (default: libero_10)")
    ap.add_argument("--num_demos", type=int, default=50,
                    help="Number of demos per task to scan (default: 50)")

    # Success / fail constraints
    ap.add_argument("--success", nargs="+", choices=VERSION_KEYS, default=None,
                    help=f"Versions that MUST succeed. Choices: {VERSION_KEYS}")
    ap.add_argument("--fail", nargs="+", choices=VERSION_KEYS, default=None,
                    help=f"Versions that MUST fail. Choices: {VERSION_KEYS}")

    # Gap constraints (each takes exactly 2 version keys: A B → maximize A - B, require A > B)
    ap.add_argument("--gap1", nargs=2, metavar=("HIGHER", "LOWER"),
                    help="Primary HL gap: maximize HIGHER - LOWER (require HIGHER > LOWER). "
                         f"Choices: {VERSION_KEYS}")
    ap.add_argument("--gap2", nargs=2, metavar=("HIGHER", "LOWER"),
                    help="Secondary HL gap (tiebreaker). Same format as --gap1.")
    ap.add_argument("--gap3", nargs=2, metavar=("HIGHER", "LOWER"),
                    help="Tertiary HL gap (tiebreaker). Same format as --gap1.")
    ap.add_argument("--gap4", nargs=2, metavar=("HIGHER", "LOWER"),
                    help="Quaternary HL gap (tiebreaker). Same format as --gap1.")

    # Task filtering
    ap.add_argument("--include_task", nargs="+", default=None,
                    help="Only search these tasks. Accepts task short names (e.g. KS6) or full task names.")
    ap.add_argument("--exclude_task", nargs="+", default=None,
                    help="Task short names to exclude (e.g. KS6)")

    # Output
    ap.add_argument("--json", action="store_true",
                    help="Output results as JSON (for programmatic use)")
    ap.add_argument("--top", type=int, default=20,
                    help="Number of top candidates to show (default: 20)")

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    args.dir_overrides = None

    # Validate gap args are valid version keys
    for gap_arg in [args.gap1, args.gap2]:
        if gap_arg:
            for vk in gap_arg:
                if vk not in VERSION_KEYS:
                    print(f"[ERROR] Invalid version key in gap arg: {vk}. "
                          f"Choices: {VERSION_KEYS}")
                    sys.exit(1)

    candidates = find_demos(args)

    if args.json:
        results = output_json(candidates, args, args.top)
        print(json.dumps(results, indent=2))
    else:
        print_results(candidates, args, args.top)


if __name__ == "__main__":
    main()
