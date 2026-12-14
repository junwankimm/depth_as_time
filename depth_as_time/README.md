# depth_as_time: paper → code → results

Setup, environment variables and the full run commands are in the
[top-level README](../README.md). This page maps each figure, table and inline number of the
paper to the script that produces it and the archived file it is read from.
`python -m depth_as_time.make_paper` rebuilds all figures and tables from `results/`.

Paths below are relative to `depth_as_time/`. `exp/` stands for `experiments/`.

## Figures

| Figure | Producer | Archived input (`results/`) |
| --- | --- | --- |
| `trajectory_curves` (remaining distance ρ) | `exp/analysis/probe_onestep.py` | `onestep/stats.npz`, `owt/onestep/stats.npz` |
| `readout_strip` (a, b) entropy, clean-token NLL | `exp/analysis/probe_multistep.py` | `multistep/stats.npz`, `owt/multistep/stats.npz` |
| `readout_strip` (c) commitment cohorts | `exp/analysis/collect_fresh_trajectories.py` | `referee_development/{LM1B_fresh128_cpu_61453,OWT_fresh128_cpu_assembled}.npz` |
| `guidance_depth` | `slurm/guidance_depth.sbatch` (`exp/guidance/guidance_depth.py`) | `guidance_depth/job_241417/{LM1B,OWT}/{paired.json,sweep/summary.json}` |
| `sharing_strip` (a, b) | `exp/sharing/full_block/tied_block_depth.py` | `tied_block_depth/summary.json` |
| `sharing_strip` (c) width allocation | `exp/sharing/width_allocation/{select_commitment_slot,commitment_width_sweep}.py` | `commitment_policy/width_sweep/{LM1B,OWT}.json` |
| `sample_and_readout` | `exp/analysis/probe_onestep.py` | `onestep/text.json`, `onestep/stats.npz` |
| `matched_short_nll` (appendix) | `slurm/late_readout_ablation.sbatch scale` (`exp/analysis/probe_logit_scale.py`) | `late_refinement/logit_scale_b200_241327/{LM1B,OWT}/summary.json` |

## Tables

| Table | Producer | Archived input (`results/`) |
| --- | --- | --- |
| clock (solver-query retrieval) | `exp/analysis/solver_query_votes.py`, `solver_query_table.py` | `usable_prefix/matched_clock.json` |
| guide (guided vs multistep sampling) | `slurm/guidance_depth.sbatch`, `owt_distribution.sbatch`, `guidance_followups.sbatch` | `guidance_depth/job_241417/LM1B/confirm_{gpt2,qwen}.json`, `owt_distribution/job_241421/eval_{gpt2,qwen}.json`, `guidance_followups/job_242018/table2_mmd_se_*.json`, `guidance_depth/job_241417/latency/*.json` |
| compress (full-block sharing) | `slurm/train_full_block.sbatch`, `eval_full_block.sbatch`, `genppl_stage_a.sbatch`, `table3_dist.sbatch` | `compress_eval/lm1b_c.json`, `compress/<run>/eval.json`, `genppl_audit/job_241420/rescore_*/summary.json`, `genppl_audit/table3_dist/*.json` |
| placement (position × inherited weights) | `slurm/placement_factorial.sbatch`, `placement_factorial_eval.sbatch` | `placement_factorial/summary.json` |
| factorial (MLP-only sharing, appendix) | `slurm/mlp_factorial.sbatch` (`exp/sharing/mlp_only/component_share.py`, `eval_component_share.py`, `summarize_*_factorial.py`) | `mlp_sharing/factorial_10000_summary.json`, `mlp_sharing/owt_identification_summary.json` |
| strength (guidance strength) | `slurm/late_readout_ablation.sbatch` | `late_refinement/ablation_b200_241129/{LM1B,OWT}_quality.json` |
| controls_app (late-update controls) | `exp/guidance/late_refinement.py` + `score_samples.py` (CPU, seed 62300) | `late_refinement/{pilot,middle,depth9}_62300_quality_*.json` |
| stagea (block-selection criteria) | `exp/sharing/width_allocation/stage_a_analysis.py` (+ `stage_a_block_stats.py`, `probe_blocks.py`, `probe_donor_damage.py`) | `stage_a/stage_a_summary.json` |
| compsweep (guidance on compressed students) | `slurm/guidance_followups.sbatch` | `guidance_followups/job_242018/sweep_{release,sbs,alt}/` |
| timeconfirm (frozen teacher-time confirmation) | `exp/analysis/teacher_time_{maps,lexical,confirm}.py` | `referee_development/*_fresh128_cpu_confirmation.json` |

## Numbers quoted in the text

| Quantity | Archived file (`results/`) |
| --- | --- |
| Lexical-control coverage, archive timing, lock-time regression | `referee_development/*_clock_specificity.json`, `*_archive_timing.json` (`exp/analysis/teacher_lock_time.py`) |
| Fitted-readout controls (affine lens, attention-free predictor) | `controls/summary.json`, `owt/controls/summary.json` (`exp/analysis/probe_controls.py`) |
| Commitment statistics | `commit/{lm1b,owt}/summary.json` (`exp/analysis/probe_commit.py`) |
| Qualitative guided samples | `qualitative/` (`exp/guidance/guidance_followups.py qualitative`, `render_qualitative_tex.py`) |
| Native-attention MLP sharing (72.12% vs 59.68%) | `mlp_sharing/native_attention_*seed1_10000_n1024.json` (`slurm/native_attention.sbatch`) |
| Placement-factorial contrasts and KL | `placement_factorial/summary.json` |
| Width-allocation intervals, selector | `commitment_policy/width_sweep/*.json`, `commitment_policy/selector_*_61721.json` |
| Block diagnostics (update cosines, swap KL) | `blocks/{lm1b,owt}/summary.json` (`exp/sharing/width_allocation/probe_blocks.py`) |
| GenPPL protocol (legacy vs canonical) | `genppl_audit/job_241420/rescore_*/summary.json` (`exp/sharing/full_block/genppl_protocol_rescore.py`) |
| LM1B MMD reference (2,048 held-out chunks, GPT-2 Large features) | `lm1b_reference/` (read by `exp/guidance/score_samples.py`) |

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
- The early-exit tokens of Table controls_app (`late_refinement/depth9_62300_tokens.npz`) came
  from a one-off command; the token file is shipped so the row can be rescored.
- Trained students (`compress/*/last.pt`, MLP-sharing checkpoints) and raw per-sample arrays are
  not shipped; the launchers regenerate them.
