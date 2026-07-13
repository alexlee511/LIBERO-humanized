# Make Humanized Dataset — Commands

**Recommended launcher: `A_run_humanized_ik.sh`.** It wraps `A_humanized_libero_suite.py`
and auto-selects `--preprocessor_version` / `--projector` (and, for ablations,
`--phase_detect` / `--control_smooth`) from `--method`, so you rarely need to set those by hand.

```bash
bash scripts/A_run_humanized_ik.sh --method <method> --suite <suite> [options...] [-- extra suite args]
```

| `--method` | preprocessor | projector | notes |
|---|---|---|---|
| `original` | — | — | runs `A_original_libero_suite.py`, no humanization |
| `pure-ik`  | `base` | `23` | baseline |
| `liu-ik`   | `base` | `21` | baseline |
| `hrr-ik`   | `base` | `22` | baseline |
| `th-ik`    | `19`   | `27` | **ours** |
| `ablation` | `20`   | `27`/`28` | needs `--ablation` (see below) |

**Ablation** (`--method ablation`, requires `--ablation`):
- `--ablation critical-signal  [--phase-detect "gripper object articulation"]` (subset; default all three)
- `--ablation controller-tracking [--control-smooth "cap smooth"]` (subset; `"none"` disables both)
- `--ablation slsqp` → projector `28` (Jacobian IK instead of SLSQP)

**Pass-through:** any unrecognized flag, or anything after a literal `--`, is forwarded to
`A_humanized_libero_suite.py` (e.g. `--parallel`, `--collect_obs`). To reach preprocessor/projector
internals, use `--preprocess-args "..."` (see the script header + `python A_preprocess_human_demo_19.py --help`).

## Examples

```bash
# ours, default settings
bash scripts/A_run_humanized_ik.sh --method th-ik --suite libero_10

# baseline, 20 parallel workers
bash scripts/A_run_humanized_ik.sh --method pure-ik --suite libero_object -- --parallel 20

# ours, tune preprocessor internals
bash scripts/A_run_humanized_ik.sh --method th-ik --suite libero_10 \
    --preprocess-args "--w_temporal 40 --jerk_sigma 2.0"

# ablation: phase-detection subset
bash scripts/A_run_humanized_ik.sh --method ablation --suite libero_10 \
    --ablation critical-signal --phase-detect "gripper object"

# original (no humanization)
bash scripts/A_run_humanized_ik.sh --method original --suite libero_10
```

## Direct invocation (equivalent, when you need full control)

```bash
python scripts/A_humanized_libero_suite.py --suite libero_10 \
  --preprocessor_version 19 --projector 27 \
  --replay_mode both --collect_obs --no_save_views --no_original_sim_npz \
  --max_reprocess_cycles 1 --max_replay_retries 3 --parallel 10
```

### Common suite args

| Arg | Meaning |
|---|---|
| `--suite` | `libero_10` / `libero_90` / `libero_goal` / `libero_object` / `libero_spatial` |
| `--preprocessor_version` | `base` / `19` / `20` |
| `--projector` | `21` / `22` / `23` / `27` / `28` |
| `--replay_mode` | `both` / `humanized` / `original` — which trajectory to replay |
| `--collect_obs` / `--no_collect_obs` | save (or skip) the obs–action stream used for training |
| `--no_save_views` | don't dump per-view images |
| `--no_original_sim_npz` / `--write_original_sim_npz` | skip / force writing `original_sim.npz` |
| `--parallel N` | number of parallel demo workers |
| `--steps` | top-level stages: `pipeline` and/or `aggregate` |
| `--pipeline_steps` | sub-steps within pipeline: `preprocess replay eval` |
| `--max_replay_retries` / `--max_orig_retries` | replay retry counts (humanized / original) |
| `--max_reprocess_cycles` | max preprocess re-run cycles on failure |
| `--skip_preprocess` / `--skip_eval` / `--skip_report` / `--skip_compare_videos` | skip individual stages |
| `--suite_root DIR` | output dir (e.g. `result/humanized_npz/<suite>_humanized_<method>`) |
| `--datasets_dir DIR` | source LIBERO dataset dir |

### Retry / timeout (failure recovery)

| Arg | Meaning |
|---|---|
| `--retry_timeout_failures_only` | re-run only jobs that failed by timeout |
| `--retry_failed_jobs_only` | re-run only previously failed jobs |
| `--retry_failure_type non-timeout` | restrict retries to non-timeout failures |
| `--preprocess_timeout` / `--reprocess_timeout` | per-job preprocess timeouts (seconds) |
| `--replay_timeout` / `--orig_replay_timeout` | per-job replay timeouts (seconds) |

### Aggregate only (recompute the success-rate / human-likeness report)

```bash
python scripts/A_humanized_libero_suite.py --suite libero_goal \
  --suite_root result/humanized_npz/libero_goal_humanized_v19p27 --steps aggregate
```

## Terminate running jobs

```bash
pkill -f "A_humanized_libero_suite|A_humanized_libero_90|A_libero_joint_replay|A_human_likeness|A_preprocess" \
  && sleep 1 \
  && pkill -9 -f "A_humanized_libero_90|A_preprocess_human_demo|A_libero_joint_replay|A_human_likeness_evaluate" || true
```
