#!/usr/bin/env python3
"""Collect and compare eval scores for all 10 libero_10 tasks."""
import os, re, sys

RESULT_DIR = os.path.join(os.path.dirname(__file__), "result/check_p3_v18/all10")

ALL_TASKS = {
    "KS3":  "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KS4":  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KS6":  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KS8":  "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LR1":  "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LR2A": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LR2B": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LR5":  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LR6":  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "SS1":  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
}

METRICS = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "unified", "unified_noMJE"]


def parse_eval_scores(eval_dir, sub):
    """Parse average_metrics.txt and average_unified.txt from eval_dir/sub/."""
    scores = {}
    metrics_file = os.path.join(eval_dir, sub, "average_metrics.txt")
    if os.path.isfile(metrics_file):
        with open(metrics_file) as f:
            for line in f:
                m = re.match(r"m_(\w+)\s*=\s*([0-9.eE+-]+)", line.strip())
                if m:
                    scores[m.group(1)] = float(m.group(2))
    unified_file = os.path.join(eval_dir, sub, "average_unified.txt")
    if os.path.isfile(unified_file):
        with open(unified_file) as f:
            for line in f:
                m = re.match(r"unified_score\s*=\s*([0-9.eE+-]+)", line.strip())
                if m:
                    scores["unified"] = float(m.group(1))
                m2 = re.match(r"unified_noMJE\s*=\s*([0-9.eE+-]+)", line.strip())
                if m2:
                    scores["unified_noMJE"] = float(m2.group(1))
    return scores


def find_demo_idx(task_name):
    """Find which demo idx has eval data."""
    task_root = os.path.join(RESULT_DIR, "libero_10", task_name + "_demo_v18")
    for d in range(5):
        p = os.path.join(task_root, "eval", "demo_{:02d}".format(d), "eval_human", "average_metrics.txt")
        if os.path.isfile(p):
            return d
    return 0


def check_success(task_name, demo_idx):
    """Check success from success file."""
    task_root = os.path.join(RESULT_DIR, "libero_10", task_name + "_demo_v18")
    success_file = os.path.join(
        task_root, "humanized_demo", "demo_{:02d}".format(demo_idx),
        "success_demo_{}.txt".format(demo_idx)
    )
    hum = False
    demo = False
    if os.path.isfile(success_file):
        with open(success_file) as f:
            for line in f:
                if line.startswith("task_success=") and "True" in line:
                    hum = True
                elif line.startswith("demo_replay_success=") and "True" in line:
                    demo = True
    return hum, demo


def fmt(v, w=8):
    if v is None:
        return "-".center(w)
    return "{:.4f}".format(v).rjust(w)


def main():
    out_lines = []
    def prt(s=""):
        print(s)
        out_lines.append(s)

    prt("=" * 160)
    prt("  LIBERO-10 ALL TASKS — Preprocessor v3 + Projector v18 — UNIFIED PARAMS")
    prt("  w_ori=5.0, boost=5.0, w_temporal=12.0, Kp=2.5")
    prt("=" * 160)
    prt()

    # ── Table 1: Humanized vs Original Demo ──
    prt("TABLE 1: Humanized trajectory vs Original demo (human-likeness)")
    prt("  (h) = humanized trajectory scored against human reference")
    prt("  (d) = original demo scored against human reference")
    prt("  Δ   = h - d  (positive means humanized scored higher)")
    prt()

    header = "{:5s} {:4s} {:4s} {:4s}".format("Task", "Demo", "Hum", "Orig")
    for m in METRICS:
        header += "  {:>10s} {:>10s} {:>7s}".format(m + "(h)", m + "(d)", "Δ")
    prt(header)
    prt("-" * len(header))

    all_data = {}  # label -> {demo_idx, hum_ok, demo_ok, scores_h, scores_d, scores_s}

    for label in sorted(ALL_TASKS.keys()):
        task_name = ALL_TASKS[label]
        demo_idx = find_demo_idx(task_name)
        hum_ok, demo_ok = check_success(task_name, demo_idx)

        task_root = os.path.join(RESULT_DIR, "libero_10", task_name + "_demo_v18")
        eval_dir = os.path.join(task_root, "eval", "demo_{:02d}".format(demo_idx))

        sh = parse_eval_scores(eval_dir, "eval_human")
        sd = parse_eval_scores(eval_dir, "eval_demo")
        ss = parse_eval_scores(eval_dir, "eval_sim")

        all_data[label] = dict(demo_idx=demo_idx, hum_ok=hum_ok, demo_ok=demo_ok,
                                scores_h=sh, scores_d=sd, scores_s=ss)

        hum_str = "PASS" if hum_ok else "FAIL"
        demo_str = "PASS" if demo_ok else "FAIL"

        row = "{:5s} {:>4d} {:4s} {:4s}".format(label, demo_idx, hum_str, demo_str)
        for m in METRICS:
            vh = sh.get(m)
            vd = sd.get(m)
            delta = vh - vd if vh is not None and vd is not None else None
            row += "  {:>10s} {:>10s} {:>7s}".format(fmt(vh, 10), fmt(vd, 10), fmt(delta, 7))
        prt(row)

    prt()

    # ── Table 2: Sim replay vs Original Demo ──
    prt("TABLE 2: Sim replay of humanized trajectory vs Original demo")
    prt("  (s) = sim replay scored against human reference")
    prt("  (d) = original demo scored against human reference")
    prt()

    header2 = "{:5s} {:4s}".format("Task", "Demo")
    for m in METRICS:
        header2 += "  {:>10s} {:>10s} {:>7s}".format(m + "(s)", m + "(d)", "Δ")
    prt(header2)
    prt("-" * len(header2))

    for label in sorted(ALL_TASKS.keys()):
        d = all_data[label]
        row = "{:5s} {:>4d}".format(label, d["demo_idx"])
        for m in METRICS:
            vs = d["scores_s"].get(m)
            vd = d["scores_d"].get(m)
            delta = vs - vd if vs is not None and vd is not None else None
            row += "  {:>10s} {:>10s} {:>7s}".format(fmt(vs, 10), fmt(vd, 10), fmt(delta, 7))
        prt(row)

    prt()

    # ── Table 3: Humanized traj vs Sim replay ──
    prt("TABLE 3: Humanized trajectory vs Sim replay (score preservation)")
    prt("  (h) = humanized trajectory")
    prt("  (s) = sim replay of humanized trajectory")
    prt("  Δ   = h - s  (positive means trajectory scored higher than replay)")
    prt()

    header3 = "{:5s} {:4s}".format("Task", "Demo")
    for m in METRICS:
        header3 += "  {:>10s} {:>10s} {:>7s}".format(m + "(h)", m + "(s)", "Δ")
    prt(header3)
    prt("-" * len(header3))

    for label in sorted(ALL_TASKS.keys()):
        d = all_data[label]
        row = "{:5s} {:>4d}".format(label, d["demo_idx"])
        for m in METRICS:
            vh = d["scores_h"].get(m)
            vs = d["scores_s"].get(m)
            delta = vh - vs if vh is not None and vs is not None else None
            row += "  {:>10s} {:>10s} {:>7s}".format(fmt(vh, 10), fmt(vs, 10), fmt(delta, 7))
        prt(row)

    prt()

    # ── Summary stats ──
    prt("=" * 80)
    prt("SUMMARY STATISTICS")
    prt("=" * 80)
    prt()

    n_hum_pass = sum(1 for d in all_data.values() if d["hum_ok"])
    n_orig_pass = sum(1 for d in all_data.values() if d["demo_ok"])
    prt("Humanized replay pass: {}/10".format(n_hum_pass))
    prt("Original  replay pass: {}/10".format(n_orig_pass))
    prt()

    # Average scores for each eval type
    for eval_key, eval_name in [("scores_h", "Humanized traj"), ("scores_s", "Sim replay"), ("scores_d", "Original demo")]:
        prt("  {} — average scores across tasks:".format(eval_name))
        for m in METRICS:
            vals = [d[eval_key].get(m) for d in all_data.values() if d[eval_key].get(m) is not None]
            if vals:
                avg = sum(vals) / len(vals)
                prt("    {:12s}: {:.4f}  (n={})".format(m, avg, len(vals)))
            else:
                prt("    {:12s}: -".format(m))
        prt()

    # Improvement stats
    prt("  Average Δ (humanized - original demo):")
    for m in METRICS:
        deltas = []
        for d in all_data.values():
            vh = d["scores_h"].get(m)
            vd = d["scores_d"].get(m)
            if vh is not None and vd is not None:
                deltas.append(vh - vd)
        if deltas:
            avg_d = sum(deltas) / len(deltas)
            prt("    {:12s}: {:+.4f}  (n={})".format(m, avg_d, len(deltas)))
    prt()

    prt("  Average Δ (sim replay - original demo):")
    for m in METRICS:
        deltas = []
        for d in all_data.values():
            vs = d["scores_s"].get(m)
            vd = d["scores_d"].get(m)
            if vs is not None and vd is not None:
                deltas.append(vs - vd)
        if deltas:
            avg_d = sum(deltas) / len(deltas)
            prt("    {:12s}: {:+.4f}  (n={})".format(m, avg_d, len(deltas)))
    prt()

    # Save
    out_path = os.path.join(RESULT_DIR, "SCORE_COMPARISON.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    prt("Saved to: " + out_path)


if __name__ == "__main__":
    main()
