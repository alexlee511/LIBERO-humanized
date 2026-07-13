#!/usr/bin/env python3
"""
Generic suite-specific pipeline for LIBERO goal/spatial/object humanized demos.

This mirrors the per-demo pipeline behavior of A_humanized_libero_10.py while
discovering tasks dynamically from the dataset directory. It is intended to be
used by thin entrypoint scripts such as A_humanized_libero_goal.py,
A_humanized_libero_spatial.py, and A_humanized_libero_object.py.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# Human-readable method name for a (preprocessor_version, projector) pair,
# used to build output directory names (e.g. "..._th-ik" instead of
# "..._v19p27"). Returns None for combinations with no named method
# (falls back to the old "v{pv}p{proj}" naming at the call site).
_BASE_PROJECTOR_METHODS = {23: "pure-ik", 21: "liu-ik", 22: "hrr-ik"}
_TH_IK_PROJECTOR_METHODS = {27: "th-ik", 28: "th-ik-jacobian"}


def method_label(pv, proj):
    pv = str(pv)
    if pv == "base":
        return _BASE_PROJECTOR_METHODS.get(proj)
    if pv in ("19", "20"):
        return _TH_IK_PROJECTOR_METHODS.get(proj)
    return None

METRIC_KEYS = ["HJL", "MJE", "SOAq", "SOAx", "EEA"]

REPLAY_ARGS_DEFAULT = [
    "--kp_overshoot", "3.5",
    "--clip_margin", "200",
    "--inner_kp", "120",
    "--use_feedforward",
    "--per_joint_lead",
    "--init_humanized_pose",
    "--per_joint_kp",
    "--substep_interp", "5",
]

DEFAULT_SAVE_VIEWS = []


def infer_task_name(hdf5_path):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[:-len("_demo.hdf5")]
    if base.endswith(".hdf5"):
        return base[:-len(".hdf5")]
    return base


def discover_task_map(datasets_dir):
    hdf5_paths = sorted(glob.glob(os.path.join(datasets_dir, "*_demo.hdf5")))
    if not hdf5_paths:
        raise FileNotFoundError(f"No *_demo.hdf5 files found in {datasets_dir}")
    return {infer_task_name(path): path for path in hdf5_paths}


def sanitize_task_label(task_name, max_len=64):
    label = re.sub(r"[^A-Za-z0-9]+", "_", task_name).strip("_")
    if not label:
        label = "task"
    if len(label) > max_len:
        label = label[:max_len]
    return label


def check_success(filepath):
    if not os.path.isfile(filepath):
        return None
    with open(filepath) as f:
        for line in f:
            if line.strip().startswith("task_success="):
                return line.strip().split("=", 1)[1].strip() == "True"
    return None


def read_metrics(eval_dir):
    metrics = {}
    candidate_subdirs = [
        os.path.join(eval_dir, "eval_sim"),
        os.path.join(eval_dir, "eval_human"),
        eval_dir,
    ]
    for subdir in candidate_subdirs:
        p1 = os.path.join(subdir, "average_metrics.txt")
        p2 = os.path.join(subdir, "average_unified.txt")
        if os.path.isfile(p2):
            if os.path.isfile(p1):
                with open(p1) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("m_"):
                            key = line.split("=")[0].strip()
                            val = float(line.split("=")[1].split("(")[0].strip())
                            metrics[key] = val
            with open(p2) as f:
                for line in f:
                    line = line.strip()
                    if "=" in line and not line.startswith("#"):
                        parts = line.split(",")
                        for part in parts:
                            if "=" in part:
                                key, val = part.strip().split("=", 1)
                                try:
                                    metrics[key.strip()] = float(val.strip())
                                except ValueError:
                                    pass
            break
    return metrics


def _fmt_duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}h"


def _sort_results(results):
    return sorted(results, key=lambda row: (row.get("task", ""), row.get("demo", -1)))


def _merge_results(existing_results, updated_results):
    merged = {
        f"{row.get('task')}_d{row.get('demo')}": row
        for row in existing_results
    }
    for row in updated_results:
        merged[f"{row.get('task')}_d{row.get('demo')}"] = row
    return _sort_results(list(merged.values()))


def _read_success_metadata(success_path):
    info = {
        "success": None,
        "orig_success": None,
    }
    if not os.path.isfile(success_path):
        return info
    with open(success_path, errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("task_success="):
                info["success"] = line.split("=", 1)[1].strip() == "True"
            elif line.startswith("demo_replay_success="):
                info["orig_success"] = line.split("=", 1)[1].strip() == "True"
    return info


def _merge_orig_success(src_path, target_path):
    demo_success = None
    demo_step = None
    demo_total = None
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

    if demo_success is None:
        return

    demo_lines = (
        "# original demo replay\n"
        f"demo_replay_success={demo_success}\n"
        f"demo_replay_success_step={demo_step}\n"
        f"demo_replay_total_steps={demo_total}\n"
    )

    if os.path.isfile(target_path):
        with open(target_path) as f:
            existing = f.read()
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
        with open(target_path, "w") as f:
            f.write(demo_lines)


def run_single_demo(task_name, demo_idx, suite_root, datasets_dir, args_dict, existing_result=None):
    full_task = task_name
    hdf5 = os.path.join(datasets_dir, f"{task_name}_demo.hdf5")
    suite_name = args_dict["suite_name"]

    demo_tag = f"demo_{demo_idx:02d}"
    tag = f"{task_name}_d{demo_idx}"

    task_dir = os.path.join(suite_root, f"{full_task}_demo")
    hum_dir = os.path.join(task_dir, "humanized_demo", demo_tag)
    eval_dir = os.path.join(task_dir, "eval", demo_tag)
    video_dir = os.path.join(task_dir, "video", "video_humanized")
    os.makedirs(hum_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    humanized_npz = os.path.join(hum_dir, "humanized.npz")
    sim_npz = os.path.join(hum_dir, "humanized_sim.npz")
    success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
    video_path = os.path.join(video_dir, f"{demo_tag}_replay_joint.mp4")

    max_retries = args_dict.get("max_replay_retries", 10)
    max_cycles = args_dict.get("max_reprocess_cycles", 3)
    pp_version = args_dict.get("preprocessor_version", 17)
    projector = args_dict.get("projector", 20)
    preprocess_args_str = args_dict.get("preprocess_args", "")
    replay_mode = args_dict.get("replay_mode", "both")
    collect_obs = args_dict.get("collect_obs", False)
    humanized_frontview_obs = args_dict.get("humanized_frontview_obs", False)
    save_views = args_dict.get("save_views", DEFAULT_SAVE_VIEWS)
    no_save_views = args_dict.get("no_save_views", False)
    no_original_sim_npz = args_dict.get("no_original_sim_npz", True)
    no_humanized_sim_npz = args_dict.get("no_humanized_sim_npz", False)
    replay_args = args_dict.get("replay_args", REPLAY_ARGS_DEFAULT)
    stage_preprocess = args_dict.get("stage_preprocess", True)
    stage_replay = args_dict.get("stage_replay", True)
    stage_eval = args_dict.get("stage_eval", True)

    log_dir = args_dict.get("log_dir", os.path.join(suite_root, "logs"))
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{sanitize_task_label(task_name)}_d{demo_idx:02d}.log")

    result = dict(existing_result or {})
    result.update({"task": task_name, "demo": demo_idx, "tag": tag, "task_full": full_task})

    do_humanized = replay_mode in ("humanized", "both")
    do_original = replay_mode in ("original", "both")
    success_meta = _read_success_metadata(success_file)

    with open(log_file_path, "w") as lf:
        if not stage_preprocess:
            result["preprocess_ok"] = os.path.isfile(humanized_npz) or not do_humanized
            if (stage_replay or stage_eval) and do_humanized and not os.path.isfile(humanized_npz):
                lf.write("PREPROCESS SKIPPED but existing humanized.npz is missing\n")
                result["success"] = False
                result["retries"] = int(result.get("retries", 0) or 0)
                return result
        else:
            pp_script = f"A_preprocess_human_demo_{pp_version}.py"
            cmd_pp = [
                PYTHON, pp_script,
                "--hdf5", hdf5,
                "--suite", suite_name,
                "--demo_idx", str(demo_idx),
                "--projector", str(projector),
                "--out_dir", hum_dir,
                "--out_name", "humanized",
            ]
            if preprocess_args_str:
                import shlex
                cmd_pp += shlex.split(preprocess_args_str)

            lf.write(f"=== PREPROCESS (v{pp_version}) ===\n$ {' '.join(cmd_pp)}\n\n")
            lf.flush()
            try:
                ret = subprocess.run(
                    cmd_pp,
                    cwd=SCRIPTS_DIR,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=2700,
                )
            except subprocess.TimeoutExpired:
                lf.write("PREPROCESS TIMEOUT\n")
                result["preprocess_ok"] = False
                result["success"] = False
                result["retries"] = 0
                return result

            if ret.returncode != 0:
                result["preprocess_ok"] = False
                result["success"] = False
                result["retries"] = 0
                return result
            result["preprocess_ok"] = True

        hum_success = result.get("success", False)
        if success_meta["success"] is not None:
            hum_success = success_meta["success"]
        total_attempts = int(result.get("retries", 0) or 0)

        if stage_replay and do_humanized and os.path.isfile(humanized_npz):
            hum_success = False
            total_attempts = 0
            for cycle in range(1, max_cycles + 1):
                for attempt in range(1, max_retries + 1):
                    total_attempts += 1
                    lf.write(
                        f"\n=== REPLAY humanized cycle {cycle}/{max_cycles}, "
                        f"attempt {attempt}/{max_retries} ===\n"
                    )
                    lf.flush()

                    cmd_replay = [
                        PYTHON, "A_libero_joint_replay.py",
                        "--hdf5", hdf5,
                        "--suite", suite_name,
                        "--demo_idx", str(demo_idx),
                        "--control_freq", "20",
                        "--humanized_npz", humanized_npz,
                        "--out_video", video_path,
                        "--out_success_dir", hum_dir,
                    ]
                    if collect_obs:
                        cmd_replay.append("--collect_obs")
                    else:
                        cmd_replay.append("--no_collect_obs")
                    if not humanized_frontview_obs:
                        cmd_replay.append("--no_frontview_obs")
                    if no_save_views or not save_views:
                        cmd_replay.append("--no_save_views")
                    elif save_views:
                        cmd_replay += ["--save_views"] + save_views
                    if no_humanized_sim_npz:
                        cmd_replay.append("--no_save_sim_npz")
                    cmd_replay += replay_args

                    lf.write(f"$ {' '.join(cmd_replay)}\n\n")
                    lf.flush()
                    try:
                        ret = subprocess.run(
                            cmd_replay,
                            cwd=SCRIPTS_DIR,
                            stdout=lf,
                            stderr=subprocess.STDOUT,
                            timeout=600,
                        )
                    except subprocess.TimeoutExpired:
                        lf.write(f"  REPLAY TIMEOUT attempt {attempt}\n")
                        continue
                    if ret.returncode != 0:
                        lf.write(f"  Replay failed (rc={ret.returncode})\n")
                        continue
                    hum_success = check_success(success_file) or False
                    success_meta = _read_success_metadata(success_file)
                    lf.write(f"  attempt {attempt}: success={hum_success}\n")
                    if hum_success:
                        break

                if hum_success:
                    break

                if cycle < max_cycles:
                    lf.write(f"\n=== REPROCESS cycle {cycle + 1} ===\n")
                    lf.flush()
                    try:
                        ret = subprocess.run(
                            cmd_pp,
                            cwd=SCRIPTS_DIR,
                            stdout=lf,
                            stderr=subprocess.STDOUT,
                            timeout=900,
                        )
                    except subprocess.TimeoutExpired:
                        lf.write("REPROCESS TIMEOUT\n")
                        break
                    if ret.returncode != 0:
                        lf.write("REPROCESS FAILED\n")
                        break
        elif not stage_replay:
            lf.write("=== REPLAY skipped ===\n")

        result["success"] = hum_success
        result["retries"] = total_attempts

        orig_success = result.get("orig_success", False)
        if success_meta["orig_success"] is not None:
            orig_success = success_meta["orig_success"]
        orig_attempts = int(result.get("orig_retries", 0) or 0)

        if stage_replay and do_original:
            orig_max_retries = args_dict.get("max_orig_retries", 3)
            video_original_dir = os.path.join(task_dir, "video", "video_original")
            os.makedirs(video_original_dir, exist_ok=True)
            video_orig_path = os.path.join(video_original_dir, f"{demo_tag}_replay_joint.mp4")
            original_sim_npz = os.path.join(hum_dir, "original_sim.npz")
            tmp_orig_dir = os.path.join(hum_dir, "_tmp_orig_replay")
            os.makedirs(tmp_orig_dir, exist_ok=True)

            for attempt in range(1, orig_max_retries + 1):
                orig_attempts = attempt
                lf.write(f"\n=== REPLAY original attempt {attempt}/{orig_max_retries} ===\n")
                lf.flush()
                cmd_orig = [
                    PYTHON, "A_libero_joint_replay.py",
                    "--hdf5", hdf5,
                    "--suite", suite_name,
                    "--demo_idx", str(demo_idx),
                    "--control_freq", "20",
                    "--out_video", video_orig_path,
                    "--out_success_dir", tmp_orig_dir,
                    "--no_save_views",
                ]
                if (not no_original_sim_npz) and collect_obs:
                    cmd_orig.append("--collect_obs")
                else:
                    cmd_orig.append("--no_collect_obs")
                if no_original_sim_npz:
                    cmd_orig.append("--no_save_sim_npz")
                else:
                    cmd_orig += ["--sim_npz_path", original_sim_npz]
                lf.write(f"$ {' '.join(cmd_orig)}\n\n")
                lf.flush()
                try:
                    ret = subprocess.run(
                        cmd_orig,
                        cwd=SCRIPTS_DIR,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        timeout=600,
                    )
                except subprocess.TimeoutExpired:
                    lf.write(f"  ORIG REPLAY TIMEOUT attempt {attempt}\n")
                    continue
                if ret.returncode != 0:
                    continue
                tmp_success_file = os.path.join(tmp_orig_dir, f"success_demo_{demo_idx}.txt")
                if check_success(tmp_success_file):
                    orig_success = True
                    lf.write(f"  Original replay SUCCESS on attempt {attempt}\n")
                    break

            tmp_success_file = os.path.join(tmp_orig_dir, f"success_demo_{demo_idx}.txt")
            _merge_orig_success(tmp_success_file, success_file)

            import shutil
            shutil.rmtree(tmp_orig_dir, ignore_errors=True)
        elif not stage_replay:
            lf.write("=== ORIGINAL REPLAY skipped ===\n")

        result["orig_success"] = orig_success
        result["orig_retries"] = orig_attempts

        if stage_eval and os.path.isfile(humanized_npz):
            eval_human_dir = os.path.join(eval_dir, "eval_human")
            cmd_eval_h = [
                PYTHON, "A_human_likeness_evaluate.py",
                "--npz", humanized_npz,
                "--suite", suite_name,
                "--out_dir", eval_human_dir,
            ]
            lf.write(f"\n=== EVAL (human) ===\n$ {' '.join(cmd_eval_h)}\n\n")
            lf.flush()
            try:
                subprocess.run(
                    cmd_eval_h,
                    cwd=SCRIPTS_DIR,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                )
            except subprocess.TimeoutExpired:
                lf.write("EVAL HUMAN TIMEOUT\n")
            result["metrics_human"] = read_metrics(eval_human_dir)

            if os.path.isfile(sim_npz):
                eval_sim_dir = os.path.join(eval_dir, "eval_sim")
                cmd_eval_s = [
                    PYTHON, "A_human_likeness_evaluate.py",
                    "--npz", humanized_npz,
                    "--sim_npz", sim_npz,
                    "--suite", suite_name,
                    "--out_dir", eval_sim_dir,
                ]
                lf.write(f"\n=== EVAL (sim) ===\n$ {' '.join(cmd_eval_s)}\n\n")
                lf.flush()
                try:
                    subprocess.run(
                        cmd_eval_s,
                        cwd=SCRIPTS_DIR,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        timeout=300,
                    )
                except subprocess.TimeoutExpired:
                    lf.write("EVAL SIM TIMEOUT\n")
                result["metrics_sim"] = read_metrics(eval_sim_dir)
        elif not stage_eval:
            lf.write("=== EVAL skipped ===\n")

    return result


def load_existing_results(tasks, suite_root, indices):
    results = []
    for task_name in tasks:
        task_dir = os.path.join(suite_root, f"{task_name}_demo")
        for demo_idx in indices:
            demo_tag = f"demo_{demo_idx:02d}"
            hum_dir = os.path.join(task_dir, "humanized_demo", demo_tag)
            eval_dir = os.path.join(task_dir, "eval", demo_tag)
            success_file = os.path.join(hum_dir, f"success_demo_{demo_idx}.txt")
            row = {
                "task": task_name,
                "demo": demo_idx,
                "tag": f"{task_name}_d{demo_idx}",
                "task_full": task_name,
                "success": _read_success_metadata(success_file).get("success"),
                "orig_success": _read_success_metadata(success_file).get("orig_success"),
                "metrics_human": read_metrics(os.path.join(eval_dir, "eval_human")),
                "metrics_sim": read_metrics(os.path.join(eval_dir, "eval_sim")),
            }
            results.append(row)
    return results


def generate_comparison_videos(all_results, suite_root, orig_root, all_demos=False):
    orig_json = os.path.join(orig_root, "orig_eval_results.json") if orig_root else None
    orig_results_map = {}
    if orig_json and os.path.isfile(orig_json):
        with open(orig_json) as f:
            for row in json.load(f):
                orig_results_map[row.get("tag", f"{row['task']}_d{row['demo']}")] = row

    generated = []
    task_counters = {}
    for row in _sort_results(all_results):
        tag = row["tag"]
        task_name = row["task"]
        full_task = row.get("task_full", task_name)
        demo_idx = row["demo"]

        task_counters.setdefault(task_name, 0)
        task_counters[task_name] += 1
        task_index = task_counters[task_name]

        orig_ok = orig_results_map.get(tag, {}).get("success", False)
        hum_ok = row.get("success", False)
        if not all_demos and not (orig_ok and not hum_ok):
            continue

        demo_str = f"demo_{demo_idx:02d}"
        task_suffix = f"{full_task}_demo"
        task_vid_dir = os.path.join(suite_root, "video_compare")
        os.makedirs(task_vid_dir, exist_ok=True)

        hum_sim = os.path.join(suite_root, task_suffix, "humanized_demo", demo_str, "humanized_sim.npz")
        hum_vid = os.path.join(suite_root, task_suffix, "video", "video_humanized", f"{demo_str}_replay_joint.mp4")
        hum_npz = os.path.join(suite_root, task_suffix, "humanized_demo", demo_str, "humanized.npz")
        orig_sim = os.path.join(orig_root, task_suffix, "original_demo", demo_str, "original_sim.npz")
        orig_vid = os.path.join(orig_root, task_suffix, "video", f"{demo_str}_replay_joint.mp4")

        if not os.path.isfile(hum_sim) or not os.path.isfile(orig_sim):
            continue

        safe_task = sanitize_task_label(task_name)
        out_path = os.path.join(task_vid_dir, f"{safe_task}_d{demo_idx:02d}_compare.mp4")
        cmd = [
            PYTHON, "A_compare_video.py",
            "--orig_sim", orig_sim,
            "--orig_vid", orig_vid,
            "--hum_sim", hum_sim,
            "--hum_vid", hum_vid,
            "--hum_npz", hum_npz,
            "--hum_label", "humanized",
            "--task", f"{safe_task}_{task_index:02d}",
            "--demo_idx", str(demo_idx),
            "--out_video", out_path,
        ]
        try:
            subprocess.run(cmd, cwd=SCRIPTS_DIR, timeout=120, capture_output=True)
        except Exception:
            pass
        generated.append({
            "task": task_name,
            "demo": demo_idx,
            "hum_ok": hum_ok,
            "orig_ok": orig_ok,
        })

    if generated:
        with open(os.path.join(suite_root, "compare_demos.json"), "w") as f:
            json.dump(generated, f, indent=2)
    n_fail = sum(1 for row in generated if not row["hum_ok"] and row["orig_ok"])
    print(
        f"  Generated {len(generated)} comparison videos "
        f"({n_fail} broken demos)"
    )
    return generated


def build_parser(suite_name):
    default_datasets_dir = os.path.join(
        os.path.dirname(SCRIPTS_DIR),
        "libero",
        "datasets",
        suite_name,
    )
    ap = argparse.ArgumentParser(
        description=(
            f"{suite_name} humanized suite pipeline "
            "(parallel per demo, dynamic task discovery)"
        )
    )
    ap.add_argument("--suite_root", default=None,
                    help="Output root directory for the suite.")
    ap.add_argument("--datasets_dir", default=default_datasets_dir,
                    help="Path to the suite dataset directory with HDF5 files.")
    ap.add_argument("--num_demos", type=int, default=50,
                    help="Number of demos per task (default: 50)")
    ap.add_argument("--parallel", type=int, default=30,
                    help="Number of parallel demo workers (default: 30)")
    ap.add_argument("--parallel_lr2", type=int, default=None,
                    help="Accepted for compatibility with libero_10; ignored here.")
    ap.add_argument("--max_replay_retries", type=int, default=10,
                    help="Max humanized replay retries per reprocess cycle (default: 10)")
    ap.add_argument("--max_orig_retries", type=int, default=3,
                    help="Max original demo replay retries (default: 3)")
    ap.add_argument("--max_reprocess_cycles", type=int, default=3,
                    help="Max reprocess cycles for humanized replay (default: 3)")
    ap.add_argument("--preprocessor_version", type=str, default="19",
                    help="Preprocessor version (default: 19, also supports 'base')")
    ap.add_argument("--projector", type=int, default=27,
                    help="Elbow projector version (default: 27)")
    ap.add_argument("--replay_mode", default="both",
                    choices=["humanized", "original", "both"],
                    help="Which replay(s) to run (default: both)")
    ap.add_argument("--save_views", nargs="*",
                    default=DEFAULT_SAVE_VIEWS,
                    choices=["agentview", "eye_in_hand", "front_view"],
                    help="Camera views to save as PNG frames. Default: none.")
    ap.add_argument("--no_save_views", action="store_true")
    ap.add_argument("--collect_obs", action="store_true", default=False,
                    help="Collect full observations during replay. Default: False.")
    ap.add_argument("--no_collect_obs", dest="collect_obs", action="store_false")
    ap.add_argument("--humanized_frontview_obs", action="store_true", default=False,
                    help="Include frontview_rgb in humanized_sim.npz. Default: False.")
    ap.set_defaults(no_original_sim_npz=True)
    ap.add_argument("--no_original_sim_npz", dest="no_original_sim_npz", action="store_true",
                    help="Skip writing original_sim.npz during original replay. Default: True.")
    ap.add_argument("--write_original_sim_npz", dest="no_original_sim_npz", action="store_false",
                    help="Write original_sim.npz during original replay.")
    ap.add_argument("--no_humanized_sim_npz", action="store_true",
                    help="Run humanized replay normally but skip writing humanized_sim.npz.")
    ap.add_argument("--preprocess_args", type=str, default="",
                    help="Extra args forwarded to the preprocessor.")
    ap.add_argument("--orig_root", default=None,
                    help="Root for original demo data, used for comparison videos.")
    ap.add_argument("--task", nargs="+", default=None,
                    help="Task names to process. Default: all tasks in the dataset directory.")
    ap.add_argument("--demo", nargs="+", type=int, default=None,
                    help="Specific demo indices to process.")
    ap.add_argument("--start", type=int, default=None,
                    help="Start demo index (inclusive).")
    ap.add_argument("--end", type=int, default=None,
                    help="End demo index (exclusive).")
    ap.add_argument("--skip_pipeline", action="store_true",
                    help="Skip the pipeline phase.")
    ap.add_argument("--skip_preprocess", action="store_true",
                    help="Skip preprocess and use existing humanized.npz.")
    ap.add_argument("--skip_replay", action="store_true",
                    help="Skip replay and reuse existing success / sim artifacts.")
    ap.add_argument("--skip_eval", action="store_true",
                    help="Skip evaluation and preserve existing metrics.")
    ap.add_argument("--skip_report", action="store_true",
                    help="Accepted for compatibility; suite aggregation happens upstream.")
    ap.add_argument("--skip_compare_videos", action="store_true",
                    help="Skip comparison video generation.")
    ap.add_argument("--all_compare_videos", action="store_true",
                    help="Generate comparison videos for all demos, not just failures.")
    ap.add_argument("--only_video_compare", action="store_true",
                    help="Only generate comparison videos using existing artifacts.")
    ap.add_argument("--method", default="preprocessor",
                    choices=["preprocessor"],
                    help="Humanization method (only 'preprocessor' is supported).")
    return ap


def main_for_suite(suite_name):
    ap = build_parser(suite_name)
    args = ap.parse_args()

    datasets_dir = os.path.abspath(args.datasets_dir)
    if not os.path.isdir(datasets_dir):
        nested = os.path.join(datasets_dir, suite_name)
        if os.path.isdir(nested):
            datasets_dir = nested
        else:
            print(f"[ERROR] Dataset directory does not exist: {args.datasets_dir}")
            sys.exit(1)

    try:
        task_map = discover_task_map(datasets_dir)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    if args.suite_root is None:
        if str(args.preprocessor_version) == "14" and args.projector == 20:
            suite_dir_name = f"{suite_name}_humanized"
        else:
            method = method_label(args.preprocessor_version, args.projector)
            suite_dir_name = (f"{suite_name}_humanized_{method}" if method
                               else f"{suite_name}_humanized_v{args.preprocessor_version}p{args.projector}")
        args.suite_root = os.path.join(SCRIPTS_DIR, "result", "humanized_npz", suite_dir_name)

    suite_root = os.path.abspath(args.suite_root)
    os.makedirs(suite_root, exist_ok=True)
    log_dir = os.path.join(suite_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    if args.orig_root is None:
        default_orig = os.path.join(SCRIPTS_DIR, "result", "orig", suite_name)
        if not os.path.isdir(default_orig):
            default_orig = os.path.join(SCRIPTS_DIR, "result", "original_npz", suite_name)
        if os.path.isdir(default_orig):
            args.orig_root = default_orig

    if args.task:
        if len(args.task) == 1 and args.task[0].lower() == "all":
            tasks = sorted(task_map.keys())
        else:
            tasks = []
            for task_name in args.task:
                if task_name in task_map:
                    tasks.append(task_name)
                else:
                    print(f"[WARN] Unknown task: {task_name}")
            if not tasks:
                print("[ERROR] No valid tasks specified")
                sys.exit(1)
    else:
        tasks = sorted(task_map.keys())

    if args.only_video_compare:
        args.skip_pipeline = True
        args.skip_report = True

    args_dict = {
        "suite_name": suite_name,
        "num_demos": args.num_demos,
        "max_replay_retries": args.max_replay_retries,
        "max_orig_retries": args.max_orig_retries,
        "max_reprocess_cycles": args.max_reprocess_cycles,
        "preprocessor_version": args.preprocessor_version,
        "projector": args.projector,
        "replay_mode": args.replay_mode,
        "stage_preprocess": not args.skip_preprocess,
        "stage_replay": not args.skip_replay,
        "stage_eval": not args.skip_eval,
        "collect_obs": args.collect_obs,
        "humanized_frontview_obs": args.humanized_frontview_obs,
        "no_original_sim_npz": args.no_original_sim_npz,
        "no_humanized_sim_npz": args.no_humanized_sim_npz,
        "save_views": args.save_views,
        "no_save_views": args.no_save_views,
        "preprocess_args": args.preprocess_args,
        "replay_args": REPLAY_ARGS_DEFAULT,
        "log_dir": log_dir,
        "method": args.method,
    }

    if args.start is not None:
        args_dict["start"] = args.start
    if args.end is not None:
        args_dict["end"] = args.end
    if args.demo is not None:
        args_dict["demo_list"] = args.demo

    n_demos = args.num_demos
    if args.demo:
        n_demos = len(args.demo)
    elif args.start is not None or args.end is not None:
        start = args.start if args.start is not None else 0
        end = args.end if args.end is not None else args.num_demos
        n_demos = end - start

    print(f"{'=' * 80}")
    print(f"  {suite_name} Humanized Suite Pipeline")
    print(f"  Suite root      : {suite_root}")
    print(f"  Datasets dir    : {datasets_dir}")
    print(f"  Tasks           : {len(tasks)}")
    print(f"  Demos/task      : {n_demos}")
    print(f"  Parallel        : {args.parallel}")
    print(f"  Method          : {args.method}")
    print(f"  Preprocessor    : v{args.preprocessor_version}")
    print(f"  Projector       : {args.projector}")
    print(f"  Replay mode     : {args.replay_mode}")
    print(f"  Stage preprocess: {not args.skip_preprocess}")
    print(f"  Stage replay    : {not args.skip_replay}")
    print(f"  Stage eval      : {not args.skip_eval}")
    print(f"  Hum retries     : {args.max_replay_retries}")
    print(f"  Orig retries    : {args.max_orig_retries}")
    print(f"  Reprocess cycles: {args.max_reprocess_cycles}")
    if args.parallel_lr2 is not None:
        print(f"  parallel_lr2    : ignored for {suite_name}")
    if args.orig_root:
        print(f"  Orig root       : {args.orig_root}")
    print(f"{'=' * 80}")
    sys.stdout.flush()

    if args.demo is not None:
        indices = sorted(set(args.demo))
    else:
        start = args.start if args.start is not None else 0
        end = args.end if args.end is not None else args.num_demos
        indices = list(range(start, end))

    results_path = os.path.join(suite_root, "results.json")
    existing_results = []
    existing_results_map = {}
    if os.path.isfile(results_path):
        with open(results_path) as f:
            existing_results = json.load(f)
        existing_results_map = {
            f"{row.get('task')}_d{row.get('demo')}": row
            for row in existing_results
        }

    all_results = []
    if not args.skip_pipeline:
        demo_jobs = [(task_name, demo_idx) for task_name in tasks for demo_idx in indices]

        print(f"\n{'=' * 80}")
        print(f"  PHASE 1: Pipeline ({len(demo_jobs)} demos, {args.parallel} workers)")
        print(f"{'=' * 80}")
        sys.stdout.flush()

        done_count = 0
        t0_all = time.time()
        with ProcessPoolExecutor(max_workers=args.parallel) as executor:
            futures = {}
            for task_name, demo_idx in demo_jobs:
                key = f"{task_name}_d{demo_idx}"
                futures[executor.submit(
                    run_single_demo,
                    task_name,
                    demo_idx,
                    suite_root,
                    datasets_dir,
                    args_dict,
                    existing_results_map.get(key),
                )] = (task_name, demo_idx)

            for future in as_completed(futures):
                task_name, demo_idx = futures[future]
                done_count += 1
                try:
                    row = future.result()
                    row["elapsed"] = row.get("elapsed", 0)
                    all_results.append(row)
                    status = "OK" if row.get("success") else "FAIL"
                    retries = row.get("retries", 0)
                    unified = row.get("metrics_sim", {}).get("unified_score", 0)
                    print(
                        f"  [{done_count}/{len(demo_jobs)}] "
                        f"{sanitize_task_label(task_name)}_d{demo_idx:02d}: {status} "
                        f"(retries={retries}, UNI={unified:.4f})",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"  [{done_count}/{len(demo_jobs)}] "
                        f"{sanitize_task_label(task_name)}_d{demo_idx:02d}: ERROR: {exc}",
                        flush=True,
                    )
                    traceback.print_exc()

        elapsed_all = time.time() - t0_all
        n_ok = sum(1 for row in all_results if row.get("success"))
        print(f"\n  TOTAL: {n_ok}/{len(all_results)} success ({_fmt_duration(elapsed_all)})")

        partial_update = any([
            args.task is not None,
            args.demo is not None,
            args.start is not None,
            args.end is not None,
            args.skip_preprocess,
            args.skip_replay,
            args.skip_eval,
        ])
        if partial_update:
            all_results = _merge_results(existing_results, all_results)
        else:
            all_results = _sort_results(all_results)
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"[OK] {results_path}")
    else:
        if os.path.isfile(results_path):
            with open(results_path) as f:
                all_results = json.load(f)
            print(f"[Loaded] {results_path}: {len(all_results)} results")
        else:
            all_results = load_existing_results(tasks, suite_root, indices)
            print(f"[Loaded] Existing artifacts: {len(all_results)} result rows")

    if args.skip_compare_videos or not args.orig_root:
        print(f"\n[Pipeline] {suite_name} complete")
        return

    gen_all = args.all_compare_videos or args.only_video_compare
    label = "ALL demos" if gen_all else "broken demos"
    print(f"\n{'=' * 80}")
    print(f"  PHASE 2: Comparison videos for {label}")
    print(f"{'=' * 80}")
    sys.stdout.flush()
    generate_comparison_videos(all_results, suite_root, args.orig_root, all_demos=gen_all)

    print(f"\n[Pipeline] {suite_name} complete")
    print(f"  Suite root: {suite_root}")
    print(f"  Results: {results_path}")
