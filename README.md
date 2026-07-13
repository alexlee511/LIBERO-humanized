# LIBERO with Humanized Demonstrations

This project extends [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) with a **humanization pipeline** that transforms successful LIBERO demonstrations into more human-like arm trajectories while preserving task success. Starting from the original teleoperated demonstrations, it re-solves the arm motion with a task-aware inverse-kinematics method (**TH-IK**), replays the result in simulation to verify the task still succeeds and to collect observations, and scores both task success and human-likeness. The output is a humanized joint-control dataset that is consumed downstream by `openvla-oft_human` to fine-tune and evaluate a joint-control VLA policy.

## Overview

- **Base project:** LIBERO (Benchmarking Knowledge Transfer for Lifelong Robot Learning)
- **Key addition:** A humanization front-end that converts original LIBERO demos into human-like **absolute joint-position** trajectories (7 DOF + gripper) without sacrificing task validity
- **Supported task suites:** LIBERO-10, LIBERO-90, LIBERO-Goal, LIBERO-Object, LIBERO-Spatial
- **Core method — TH-IK:** a per-frame SLSQP solve that preserves TCP position exactly, bounds orientation error by a **task-phase-dependent tolerance** (large during free motion, near-zero near contact), and minimizes a human-likeness objective (Soechting elbow target, human joint-limit penalty, temporal continuity, posture prior)
- **Baselines & ablations:** Pure-IK, Liu-IK, HRR-IK baselines, plus critical-signal / controller-tracking / SLSQP-vs-Jacobian ablations, all selectable from a single launcher
- **Human-likeness metrics:** `HJL`, `MJE`, `SOAq`, `SOAx`, `EEA`, and a `UNIFIED` score

See [`HUMANIZATION_PIPELINE.md`](HUMANIZATION_PIPELINE.md) for the formal, single-source-of-truth description of the pipeline (a Traditional Chinese version is in [`HUMANIZATION_PIPELINE.zh-TW.md`](HUMANIZATION_PIPELINE.zh-TW.md)).

## Repository Structure

```
├── scripts/                          # Humanization pipeline (this project's contribution)
│   ├── A_run_humanized_ik.sh         # Recommended launcher: --method {original,pure-ik,liu-ik,hrr-ik,th-ik,ablation}
│   ├── A_humanized_libero_suite.py   # Suite orchestrator → per-suite drivers
│   ├── A_humanized_libero_{10,90,goal,object,spatial,generic}.py  # Per-suite drivers
│   ├── A_original_libero_suite.py    # Replays original demos (no humanization)
│   ├── A_preprocess_human_demo_19.py # Critical-phase signal (approach_blend) — TH-IK front half
│   ├── A_preprocess_human_demo_base.py # Simplified backbone for the baselines
│   ├── A_elbow_projector_27.py       # Per-frame SLSQP IK solve — TH-IK back half
│   ├── A_elbow_projector_{21,22,23,28}.py # Baseline / ablation projectors
│   ├── A_libero_joint_replay.py      # Replays joint trajectories in LIBERO/robosuite, collects obs
│   ├── A_human_likeness_evaluate.py  # Computes HJL / MJE / SOAq / SOAx / EEA / UNIFIED
│   ├── A_compare_video.py            # Side-by-side original-vs-humanized videos
│   ├── analysis/                     # Comparison / report / ablation-analysis tools (run manually)
│   ├── helpers/                      # Retry / monitor / reporting utilities + parameter notes
│   └── backup/                       # Superseded preprocessor/projector versions (kept for reproducibility)
├── libero/                           # LIBERO benchmark package (tasks, envs, assets)
├── benchmark_scripts/                # LIBERO dataset download / benchmarking scripts
├── make humanized dataset command.md # Command + argument cheat-sheet for the launcher
├── HUMANIZATION_PIPELINE.md          # Formal pipeline description (single source of truth)
├── LIBERO_README.md                  # Original upstream LIBERO README
├── requirements.txt                  # LIBERO dependencies
└── setup.py                          # Installs the `libero` package
```

## System Requirements

- **1 GPU** for LIBERO/robosuite simulation replay and observation collection.
- The humanization solve itself (TH-IK / SLSQP) is CPU-bound and parallelizable — the launcher supports multiple workers via `--parallel`.

## Installation

Follow the upstream LIBERO setup (see [`LIBERO_README.md`](LIBERO_README.md)):

```bash
conda create -n libero python=3.8.13
conda activate libero
pip install -r requirements.txt
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 \
    --extra-index-url https://download.pytorch.org/whl/cu113
pip install -e .
```

Download the original LIBERO demonstrations (the input to the humanization pipeline):

```bash
python benchmark_scripts/download_libero_datasets.py
```

## Quick Start

The recommended entry point is `A_run_humanized_ik.sh`, which auto-selects the correct `--preprocessor_version` / `--projector` (and ablation flags) from `--method`:

```bash
# TH-IK (ours), default settings
bash scripts/A_run_humanized_ik.sh --method th-ik --suite libero_10

# A baseline, with 20 parallel workers
bash scripts/A_run_humanized_ik.sh --method pure-ik --suite libero_object -- --parallel 20

# Original demos, replayed with no humanization
bash scripts/A_run_humanized_ik.sh --method original --suite libero_10
```

| `--method` | preprocessor | projector | notes |
|---|---|---|---|
| `original` | — | — | no humanization (`A_original_libero_suite.py`) |
| `pure-ik`  | `base` | `23` | baseline: hard position+orientation IK, no humanization term |
| `liu-ik`   | `base` | `21` | baseline: 1-DOF elbow-swivel search (Soechting regression) |
| `hrr-ik`   | `base` | `22` | baseline: Jacobian null-space projected descent |
| `th-ik`    | `19`   | `27` | **ours**: single joint SLSQP solve with dynamic orientation hardening |
| `ablation` | `20`   | `27`/`28` | requires `--ablation {critical-signal,controller-tracking,slsqp}` |

See [`make humanized dataset command.md`](make%20humanized%20dataset%20command.md) for the full command + argument cheat-sheet (ablations, pass-through flags, and direct invocation).

## Data Pipeline

```
original LIBERO demo
    │
    ▼
TH-IK humanization        (preprocess_19 + projector_27)
    │
    ▼
replay + collect_obs      (A_libero_joint_replay.py)
    │
    ▼
evaluate success + human-likeness   (A_human_likeness_evaluate.py)
    │
    ▼
humanized joint-control dataset  →  consumed by openvla-oft_human
```

1. **Humanize** the arm trajectory of each successful demo with the chosen method.
2. **Replay** the resulting joint trajectory in LIBERO/robosuite to confirm task success and render images/states.
3. **Evaluate** task success and human-likeness (`HJL`, `MJE`, `SOAq`, `SOAx`, `EEA`, `UNIFIED`).
4. The per-task `humanized.npz` / `humanized_sim.npz` outputs (joint trajectories, gripper commands, replay observations, scores) are the **input** to `openvla-oft_human`, which converts them to RLDS and fine-tunes/evaluates a joint-control OpenVLA-OFT policy.

## Analysis

After generation, the tools in [`scripts/analysis/`](scripts/analysis/) produce the comparison tables, ablation plots, and reports (e.g. `A_compare_human_likeness.py`, `A_critical_phase_comparison.py`, `A_controller_track_analyze.py`). See [`HUMANIZATION_PIPELINE.md`](HUMANIZATION_PIPELINE.md) §4–§6 for which script backs each study.

## Relationship to `openvla-oft_human`

This repository produces the **humanized demonstration dataset**. The companion project `openvla-oft_human` consumes it: it converts the `humanized.npz` outputs to RLDS and fine-tunes/evaluates a joint-control VLA policy. Output directories are named `result/humanized_npz/{suite}_humanized_{method}` (e.g. `libero_10_humanized_th-ik`), which is exactly the `[method]` naming that `openvla-oft_human`'s RLDS rebuild step expects.

## Acknowledgments

This project is built on top of [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) by Liu et al. The human-likeness objective draws on Soechting's model of human arm posture.

## Citation

If you use this code, please cite the original LIBERO paper:

```bibtex
@article{liu2023libero,
  title={LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author={Liu, Bo and Zhu, Yifeng and Gao, Chongkai and Feng, Yihao and Liu, Qiang and Zhu, Yuke and Stone, Peter},
  journal={arXiv preprint arXiv:2306.03310},
  year={2023}
}
```
