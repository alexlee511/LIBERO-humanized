#!/usr/bin/env python3

import argparse
import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1]
SUITE_SCRIPT = SCRIPTS_DIR / "A_humanized_libero_90.py"


def load_task_map() -> dict[str, str]:
    source = SUITE_SCRIPT.read_text()
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TASK_MAP":
                    return ast.literal_eval(node.value)
    raise RuntimeError("Could not load TASK_MAP from A_humanized_libero_90.py")


def find_missing_humanized_npz(suite_root: Path) -> dict[str, list[int]]:
    task_map = load_task_map()
    missing = defaultdict(list)
    for task_short, full_task in task_map.items():
        for demo_idx in range(50):
            npz_path = suite_root / f"{full_task}_demo" / "humanized_demo" / f"demo_{demo_idx:02d}" / "humanized.npz"
            if not npz_path.exists():
                missing[task_short].append(demo_idx)
    return dict(sorted(missing.items()))


def build_base_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(SUITE_SCRIPT),
        "--suite_root",
        str(args.suite_root),
        "--preprocessor_version",
        str(args.preprocessor_version),
        "--projector",
        str(args.projector),
        "--max_replay_retries",
        str(args.max_replay_retries),
        "--max_orig_retries",
        str(args.max_orig_retries),
        "--max_reprocess_cycles",
        str(args.max_reprocess_cycles),
        "--replay_mode",
        args.replay_mode,
        "--parallel",
        str(args.parallel),
        "--skip_compare_videos",
        "--skip_report",
    ]
    if args.preprocess_timeout is not None:
        cmd += ["--preprocess_timeout", str(args.preprocess_timeout)]
    if args.reprocess_timeout is not None:
        cmd += ["--reprocess_timeout", str(args.reprocess_timeout)]
    if args.replay_timeout is not None:
        cmd += ["--replay_timeout", str(args.replay_timeout)]
    if args.orig_replay_timeout is not None:
        cmd += ["--orig_replay_timeout", str(args.orig_replay_timeout)]
    if args.eval_human_timeout is not None:
        cmd += ["--eval_human_timeout", str(args.eval_human_timeout)]
    if args.eval_sim_timeout is not None:
        cmd += ["--eval_sim_timeout", str(args.eval_sim_timeout)]
    if args.no_collect_obs:
        cmd.append("--no_collect_obs")
    if args.no_save_views:
        cmd.append("--no_save_views")
    elif args.save_views:
        cmd += ["--save_views", *args.save_views]
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rerun only demos missing humanized.npz, grouped by task, then aggregate once."
    )
    parser.add_argument(
        "--suite_root",
        default="result/humanized_npz/libero_90_humanized_v17p25",
    )
    parser.add_argument("--preprocessor_version", default="17")
    parser.add_argument("--projector", type=int, default=25)
    parser.add_argument("--max_replay_retries", type=int, default=3)
    parser.add_argument("--max_orig_retries", type=int, default=3)
    parser.add_argument("--max_reprocess_cycles", type=int, default=1)
    parser.add_argument("--replay_mode", choices=["humanized", "original", "both"], default="both")
    parser.add_argument("--parallel", type=int, default=10)
    parser.add_argument("--preprocess_timeout", type=int, default=None)
    parser.add_argument("--reprocess_timeout", type=int, default=None)
    parser.add_argument("--replay_timeout", type=int, default=None)
    parser.add_argument("--orig_replay_timeout", type=int, default=None)
    parser.add_argument("--eval_human_timeout", type=int, default=None)
    parser.add_argument("--eval_sim_timeout", type=int, default=None)
    parser.add_argument("--save_views", nargs="*", default=None)
    parser.add_argument("--no_save_views", action="store_true")
    parser.add_argument("--no_collect_obs", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite_root = Path(args.suite_root).resolve()
    missing = find_missing_humanized_npz(suite_root)

    total_missing = sum(len(v) for v in missing.values())
    print(f"missing_humanized_npz_count={total_missing}")
    for task_short, demos in missing.items():
        print(f"{task_short}: {len(demos)} demos -> {demos}")

    if total_missing == 0:
        print("No missing humanized.npz demos found.")
        return

    base_cmd = build_base_command(args)
    for task_short, demos in missing.items():
        cmd = base_cmd + ["--task", task_short, "--demo", *[str(d) for d in demos]]
        print("\n$ " + " ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, cwd=SCRIPTS_DIR, check=True)

    agg_cmd = [
        sys.executable,
        str(SUITE_SCRIPT),
        "--suite_root",
        str(suite_root),
        "--skip_pipeline",
        "--skip_compare_videos",
    ]
    print("\n$ " + " ".join(agg_cmd))
    if not args.dry_run:
        subprocess.run(agg_cmd, cwd=SCRIPTS_DIR, check=True)


if __name__ == "__main__":
    main()