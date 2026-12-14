# depth_as_time: experiments → code → results

Setup, environment variables and the full run commands are in the
[top-level README](../README.md). This page maps each experiment to the scripts that run it
and the archived files in `results/` that hold its outputs.
`python -m depth_as_time.reproduce` rebuilds every figure (`outputs/figures/*.pdf`) and table
(`outputs/tables.md`) from `results/`.

Paths below are relative to `depth_as_time/`. `exp/` stands for `experiments/`.

## Readout trajectories

Native logit-lens readouts of every block, compared with the FLM teacher's solver trajectory
from the same noise.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| Remaining distance to the own endpoint (figure `endpoint_distance`) | `exp/analysis/probe_onestep.py` | `onestep/stats.npz`, `owt/onestep/stats.npz` |
| Entropy and clean-token NLL across depth, full and short queries (figure `readout_trajectories` a-b) | `exp/analysis/probe_multistep.py` | `multistep/stats.npz`, `owt/multistep/stats.npz` |
| Sample decoded at each depth; native vs final-trained vs random head (figure `sample_and_head_controls`) | `exp/analysis/probe_onestep.py` | `onestep/text.json`, `onestep/stats.npz` |
| Affine-lens and attention-free predictor controls | `exp/analysis/probe_controls.py` | `controls/summary.json`, `owt/controls/summary.json` |
| Per-token logit-scale matching (figure `logit_scale_matched_nll`) | `slurm/late_readout_ablation.sbatch scale` (`exp/analysis/probe_logit_scale.py`) | `late_refinement/logit_scale_b200_241327/{LM1B,OWT}/summary.json` |

## Commitment cohorts

The depth after which each position's token stays fixed.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| Newly committed tokens per depth (figure `readout_trajectories` c) | `exp/analysis/collect_fresh_trajectories.py` (seed 61453) | `fresh_trajectories/{LM1B_fresh128_cpu_61453,OWT_fresh128_cpu_assembled}.npz` |
| Commitment statistics (confidence, switches, pre-commit token type) | `exp/analysis/probe_commit.py` | `commit/{lm1b,owt}/summary.json` |

## Solver-time alignment

Whether FMLM depth follows the teacher's solver time once lexical effects are controlled.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| Solver-query retrieval: fixed vs query-specific readout coverage (table) | `exp/analysis/solver_query_votes.py`, `solver_query_table.py` | `usable_prefix/matched_clock.json`, `usable_prefix/*_votes.json` |
| Teacher-time maps and lexical controls | `exp/analysis/teacher_time_maps.py`, `teacher_time_lexical.py` | `fresh_trajectories/*_archive_paths.json`, `*_clock_specificity.json` |
| Teacher-time confirmation on fresh inputs (table) | `exp/analysis/teacher_time_confirm.py` | `fresh_trajectories/*_fresh128_cpu_confirmation.json` |
| Teacher lock-time regression | `exp/analysis/teacher_lock_time.py` | `fresh_trajectories/*_archive_timing.json` |

## Late-update guidance

Amplify the score change after a late reference depth (d = 9, α = 0.2) in one network evaluation.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| Reference-depth sweep (figure `guidance_depth`) | `slurm/guidance_depth.sbatch` (`exp/guidance/guidance_depth.py`) | `guidance_depth/job_241417/{LM1B,OWT}/{paired.json,sweep/summary.json}` |
| Guided vs multistep sampling: GPT-2 / Qwen3 GenPPL, MMD², latency (table) | `slurm/guidance_depth.sbatch`, `owt_distribution.sbatch`, `guidance_followups.sbatch` | `guidance_depth/job_241417/LM1B/confirm_{gpt2,qwen}.json`, `owt_distribution/job_241421/eval_{gpt2,qwen}.json`, `guidance_followups/job_242018/guidance_mmd_se_*.json`, `guidance_depth/job_241417/latency/*.json` |
| Guidance strength (table) | `slurm/late_readout_ablation.sbatch` | `late_refinement/ablation_b200_241129/{LM1B,OWT}_quality.json` |
| Late-update controls: early exit, other windows, shifted/reversed update (table) | `exp/guidance/late_refinement.py` + `score_samples.py` (CPU, seed 62300) | `late_refinement/{pilot,middle,depth9}_62300_quality_*.json` |
| Guidance on compressed students (table) | `slurm/guidance_followups.sbatch` | `guidance_followups/job_242018/sweep_{release,sbs,alt}/` |
| Paired qualitative samples | `exp/guidance/guidance_followups.py qualitative`, `render_qualitative_tex.py` | `qualitative/` |
| LM1B MMD reference (2,048 held-out chunks, GPT-2 Large features) | read by `exp/guidance/score_samples.py` | `lm1b_reference/` |

## Commitment-guided weight sharing

Two-block layouts at matched storage, with one block private at the largest commitment transition.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| Weight sharing at matched storage: parameters, agreement, KL, GenPPL, MMD², entropy, distinct-2 (table) | `slurm/train_full_block.sbatch`, `eval_full_block.sbatch`, `genppl_stage_a.sbatch`, `sharing_distribution.sbatch` | `compress_eval/lm1b_c.json`, `compress/<run>/eval.json`, `genppl_audit/job_241420/rescore_*/summary.json`, `genppl_audit/sharing_distribution/*.json` |
| Legacy vs canonical GenPPL protocol decomposition | `exp/sharing/full_block/genppl_protocol_rescore.py` | `genppl_audit/job_241420/rescore_*/summary.json` |
| Private-block position vs inherited weights (table) | `slurm/placement_factorial.sbatch`, `placement_factorial_eval.sbatch` | `placement_factorial/summary.json` |
| Token stability and own commitments of the shared layouts (figure `commitment_weight_sharing` a-b) | `exp/sharing/full_block/tied_block_depth.py` | `tied_block_depth/summary.json` |
| Width allocation over the 12 blocks (figure `commitment_weight_sharing` c) | `exp/sharing/width_allocation/{select_commitment_slot,commitment_width_sweep}.py` | `commitment_policy/width_sweep/{LM1B,OWT}.json`, `commitment_policy/selector_*_61721.json` |
| Block-selection criteria vs width-allocation utility (table) | `exp/sharing/width_allocation/stage_a_analysis.py` (+ `stage_a_block_stats.py`, `probe_blocks.py`, `probe_donor_damage.py`) | `stage_a/stage_a_summary.json`, `blocks/{lm1b,owt}/summary.json` |

## MLP-only sharing

All attention sublayers stay native; MLPs are tied to a donor except one private MLP.

| Output | Producer | Archived result (`results/`) |
| --- | --- | --- |
| MLP source x position factorial (table) | `slurm/mlp_factorial.sbatch` (`exp/sharing/mlp_only/component_share.py`, `eval_component_share.py`, `summarize_*_factorial.py`) | `mlp_sharing/factorial_10000_summary.json`, `mlp_sharing/owt_identification_summary.json` |
| Own vs successor MLP with native attention (72.12% vs 59.68%) | `slurm/native_attention.sbatch` | `mlp_sharing/native_attention_*seed1_10000_n1024.json` |

## Library (`lib/`)

| Module | Purpose |
| --- | --- |
| `paths.py` | `FLM_CKPT_DIR`, `FLM_DATA_DIR`, `FLM_OUT_DIR` and the repository root on `sys.path` |
| `lens.py` | checkpoint loading, per-block logit-lens readouts, FLM Euler trajectories (GPU) |
| `cpu_model.py` | loads released checkpoints on CPU without flash-attention; hidden states and readouts |
| `genppl.py` | GPT-2 Large generative perplexity with the source-clean text protocol |
| `mmd.py`, `real_reference.py` | RBF-kernel MMD² on GPT-2 Large features against held-out text |
| `stats.py`, `io_utils.py` | sequence-bootstrap summaries; hashed JSON writes |

## Known gaps

- `selector_stability.py` needs archived continuation streams that are not shipped; run
  `stage_a_analysis.py --skip-stability` to reproduce `stage_a/stage_a_summary.json`.
- The early-exit tokens of the late-update controls (`late_refinement/depth9_62300_tokens.npz`)
  came from a one-off command; the token file is shipped so the row can be rescored.
- Trained students (`compress/*/last.pt`, MLP-sharing checkpoints) and raw per-sample arrays are
  not shipped; the launchers regenerate them.
