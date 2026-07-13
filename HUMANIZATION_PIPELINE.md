# HUMANIZATION PIPELINE

This is the formal, single-source-of-truth description of the LIBERO-humanized humanization pipeline. It supersedes `humanization_methods_formulation.md`, `humanization_pipeline_explanation.txt`, and `scripts/HUMANIZATION_PIPELINE_OLD.md` (all removed).

## 1. Overview

We aim to construct a humanized demonstration pipeline for downstream policy learning. Starting from successful LIBERO demonstrations, we humanize the arm trajectory with TH-IK, replay the resulting motion to verify task execution and collect observations, and evaluate both task success and human-likeness. The central design goal is to improve arm human-likeness without sacrificing task validity — humanization is the front-end of a data-generation pipeline for imitation learning, not an isolated IK module.

```text
original LIBERO demo
    |
    v
TH-IK humanization  (preprocess_19 + projector_27)
    |
    v
replay + collect_obs
    |
    v
evaluate success + human-likeness
    |
    v
humanized joint-control dataset  →  consumed by openvla-oft_human (see §7)
```

## 2. TH-IK Formulation

$$
\text{TH-IK} = \texttt{preprocess\_19} + \texttt{projector\_27}.
$$

**`preprocess_19`** builds a scalar critical-phase signal $b_t \in [0,1]$ (`approach_blend`) from physics-grounded cues — gripper transitions, articulation changes, object-motion segments — via constrained temporal smoothing that preserves critical peaks. $b_t \approx 0$ = free motion, $b_t \approx 1$ = contact-rich/task-critical motion.

**`projector_27`** solves one SLSQP problem per frame:

$$
q_t^{\mathrm{TH}} = \arg\min_q H_t^{\mathrm{TH}}(q) \quad\text{s.t.}\quad x(q)=x_t^\star,\ \ \|\varepsilon_R(q)\| \le \delta_t.
$$

$H_t^{\mathrm{TH}}$ combines Soechting elbow-target matching, human joint-limit penalty, temporal continuity, and a posture prior toward the original demo. TCP position is preserved exactly (equality constraint); orientation is bounded by a time-varying tolerance $\delta_t$.

**Dynamic orientation hardening**: `projector_27` maps `approach_blend` to $\delta_t$ through a Hill function, $\alpha_t = b_t^p/(b_t^p+\beta_0^p)$, $\delta_t = \delta_{\max}(1-\alpha_t)$. During free motion $\delta_t$ is large (room to humanize); near contact $\delta_t \to 0$ (near-hard orientation preservation). This is the core contribution: a dynamically scheduled orientation constraint driven by a task-phase estimate, rather than a fixed-strength constraint or an on/off switch.

**Why not a two-step Jacobian/null-space IK solver** (the older baseline structure: satisfy TCP position first, then use null-space freedom for humanization): because TH-IK's orientation tolerance is time-varying, the feasible set changes every frame, so task and humanization objectives are no longer cleanly separable. A decomposed null-space update cannot jointly decide, in one step, how to trade off TCP position, time-varying orientation tolerance, human-likeness, joint bounds, and temporal smoothness — this is what the baseline methods below (Liu-IK, HRR-IK) implement, and why TH-IK instead solves everything jointly per frame with SLSQP (objective + equality + inequality constraints handled together).

## 3. Five Compared Methods

`A_humanized_libero_suite.py` selects the method purely via `--preprocessor_version` and `--projector`:

| Method | `--preprocessor_version` | `--projector` | Files |
|---|---|---|---|
| Original demo | — | — | `A_original_libero_suite.py` (no humanization) |
| Pure-IK | `base` | `23` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_23.py` — hard position+orientation IK, **no humanization term**; baseline for "how human-like is the raw IK solve already" |
| Liu-IK | `base` | `21` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_21.py` — hard position+orientation IK, 1-DOF elbow-swivel search via Soechting regression (two-step: satisfy task, then pick human-like solution) |
| HRR-IK | `base` | `22` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_22.py` — hard position-only IK, Jacobian null-space projected descent with soft human-limit gradients |
| **TH-IK (ours)** | `19` | `27` | `A_preprocess_human_demo_19.py` + `A_elbow_projector_27.py` — single joint SLSQP solve, §2 |

`A_preprocess_human_demo_base.py` is the shared, simplified backbone for the three baselines (skips critical-phase detection and deviation clamping; only runs a per-frame projector call + jerk-minimizing smoothing).

**Recommended launcher**: `bash A_run_humanized_ik.sh --method {original,pure-ik,liu-ik,hrr-ik,th-ik} --suite <suite>` auto-selects the correct flags above (see the script's own header for full usage/examples, including `--preprocess-args "..."` to reach preprocessor/projector-internal parameters that this script has no dedicated flag for). For a concise command + argument cheat-sheet, see [`make humanized dataset command.md`](make%20humanized%20dataset%20command.md). Direct invocation is also fine, e.g.:

```bash
python A_humanized_libero_suite.py --suite libero_10 \
  --preprocessor_version 19 --projector 27 \
  --replay_mode both --collect_obs --no_save_views --no_original_sim_npz \
  --max_reprocess_cycles 1 --max_replay_retries 3 --parallel 10
```

**Output naming**: `A_humanized_libero_suite.py` (and the per-suite drivers) auto-name the output directory `result/humanized_npz/{suite}_humanized_{method}` via `method_label(preprocessor_version, projector)` — `pure-ik`, `liu-ik`, `hrr-ik`, `th-ik` (or `th-ik-jacobian` for projector 28), e.g. `libero_10_humanized_th-ik` rather than the old `libero_10_humanized_v19p27`. Ablation suffixes (`_pd-...`/`_cs-...`, §4) are appended after the method name, e.g. `libero_10_humanized_th-ik_cs-cap`. Combinations with no named method (superseded preprocessor/projector versions) fall back to the old `v{pv}p{proj}` naming. This naming is also what `openvla-oft_human/scripts/rebuild_libero_rlds_from_npz.sh` expects for its `[method]` argument — see `openvla-oft_human/Humanized_training_pipeline.md`.

## 4. Ablation Studies

Ablation toggles (`--phase_detect`, `--control_smooth`) exist only on `A_preprocess_human_demo_20.py` — functionally `preprocess_19` plus these CLI switches, not a different algorithm.

| Ablation | Trigger | Analysis file |
|---|---|---|
| Critical-signal-detect (gripper/object/articulation phase cues) | `--preprocessor_version 20 --projector 27 --phase_detect gripper object articulation` (any subset) | no dedicated script; compare via `analysis/A_compare_human_likeness.py` against the `*_pd-*` result dirs |
| Controller-tracking (delta cap / smoothing) | `--preprocessor_version 20 --projector 27 --control_smooth cap smooth` (any subset, `--no_control_smooth` to disable both) | `analysis/A_controller_track_analyze.py` (hard-coded `none`/`cap`/`smooth`/`cap_smooth` comparison) |
| SLSQP-vs-Jacobian solver | `--preprocessor_version 20 --projector 28` (in place of `27`; same objective/tolerance schedule, iterative damped-pseudoinverse Jacobian IK instead of one joint SLSQP solve) | `analysis/A_critical_phase_comparison.py` + `analysis/A_critical_phase_report_table.py`; `analysis/A_slsqp_itermax.py` separately profiles projector 27's solver iteration counts |

**Recommended launcher**: `bash A_run_humanized_ik.sh --method ablation --suite <suite> --ablation {critical-signal,controller-tracking,slsqp} [--phase-detect "..."] [--control-smooth "..."]`.

## 5. Pipeline Files

| Stage | File | Role |
|---|---|---|
| Suite orchestration | `A_humanized_libero_suite.py` | Dispatches to the per-suite script below if one exists for `--suite`; **all five current suites (`libero_10/90/goal/object/spatial`) have one**, so this is always the active path. Falls back to `helpers/A_run_batch_demo.py` → `helpers/A_run_pipeline.py` only for a suite with no dedicated script — not reachable with any currently valid `--suite` value, which is why both now live in `scripts/helpers/` rather than at the top level. |
| Per-suite driver | `A_humanized_libero_10.py`, `A_humanized_libero_90.py`, `A_humanized_libero_generic.py` (+ thin wrappers `A_humanized_libero_{goal,object,spatial}.py`) | Directly subprocess-calls the preprocessor, `A_libero_joint_replay.py`, and `A_human_likeness_evaluate.py` per demo — this is where preprocessing/replay/eval actually happen. |
| Simulation replay | `A_libero_joint_replay.py` | Replays a (humanized or original) joint trajectory in LIBERO/robosuite, writes `humanized_sim.npz`/`original_sim.npz`; with `--collect_obs` also saves the observation-action stream used for training. |
| Human-likeness scoring | `A_human_likeness_evaluate.py` | Computes `HJL`, `MJE`, `SOAq`, `SOAx`, `EEA` and `UNIFIED`/`UNIFIED_noMJE` from `humanized.npz` (+ optional `humanized_sim.npz`). |
| Comparison video | `A_compare_video.py` | Called by the per-suite drivers to render side-by-side original-vs-humanized videos. |

## 6. `scripts/` Layout

- **`scripts/`** (top level) — the files in §3–§5: active generation pipeline, always invoked automatically.
- **`scripts/analysis/`** — comparison/report/ablation-analysis tools, run manually after generation (`A_compare_human_likeness.py`, `A_3line_table.py`, `A_critical_phase_comparison.py`, `A_critical_phase_report_table.py`, `A_controller_track_analyze.py`, `A_slsqp_itermax.py`, `A_projector28_orientation_activation.py`, `A_find_demo.py`, `A_soechting_arm_video.py`, `A_replay_demonstration.py`, `A_libero_sim_view.py`, `A_human_joint_snapshot.py`).
- **`scripts/helpers/`** — retry/monitor/reporting utilities not in the main call chain (`A_task_eval_summary.py`, `A_thesis_gap_plots.py`, `A_rerun_missing_humanized_npz.py`, `A_retry_orig_failed.py`, `A_monitor_libero90_retry.py`, `A_cycle_test_orig.py`, `A_compare_cycle_tests.py`, `A_rollout_human_likeness.py`, the two parallel launcher scripts, `A_run_batch_demo.py`/`A_run_pipeline.py` — the unreachable suite.py fallback, see §5) plus parameter/task notes (`.txt` files).
- **`scripts/backup/`** — superseded preprocessor/projector versions (14–18, 16–20/24–26), kept for reproducibility.
- **`scripts/backup/diagnosis/`** — standalone diagnostic tools not called by anything else in the pipeline.

## 7. Output

The end product of this pipeline is a set of `humanized.npz` / `humanized_sim.npz` files per task (joint trajectories, gripper commands, replay observations, human-likeness scores) for each of the five methods and each ablation configuration. This humanized dataset is the **input** to the `openvla-oft_human` repo, where it is converted to RLDS format and used to fine-tune and evaluate a joint-control OpenVLA-OFT policy — see `openvla-oft_human/Humanized_training_pipeline.md` for that side of the pipeline.
