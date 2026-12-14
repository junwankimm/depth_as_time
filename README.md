# Depthwise Refinement in One-Step Language Generation

Code and archived results for an analysis of **depth as time** in one-step language
generators. A Flow Map Language Model (FMLM) produces a whole sequence in one network
evaluation. We read out its intermediate layers with the model's own output head and ask
how the 12 blocks move toward the output, whether they follow the multistep FLM teacher's
solver time, and whether this trajectory is useful for decoding and for weight sharing.

The models, training code and data pipeline come from the upstream
[Flow Map Language Models](https://github.com/david3684/flm) repository
([Lee et al., 2026, arXiv:2602.16813](https://arxiv.org/abs/2602.16813)). All analysis code
for this project lives in [`depth_as_time/`](depth_as_time/).

## Findings

All results use the released FLM-B / FMLM-B checkpoints for LM1B and OpenWebText (OWT).

- **Readouts approach the output, then soften.** Intermediate FMLM predictions move toward the
  model's own endpoint. Entropy falls and rises again near the end of depth, and short
  transport queries temporarily favor the full-query tokens. The pattern survives per-token
  logit-scale matching on LM1B and depends on readout scale on OWT.
- **Tokens settle in cohorts.** The largest share of tokens commits at a checkpoint-specific
  depth (after block 6 on LM1B, block 4 on OWT).
- **Little solver-time structure beyond lexical effects.** Lexical controls explain most of
  the apparent alignment with the teacher's solver time. Choosing a layer per solver query
  changes coverage by −0.02 pp (LM1B) and +0.00 pp (OWT); the same choice gains +28 pp for
  the FLM teacher.
- **Late-update guidance.** Amplifying the score change after a reference depth fixed in
  advance (d = 9, α = 0.2) lowers GPT-2 Large GenPPL by 8.0% on LM1B and 5.1% on OWT and
  reduces MMD to held-out text. On LM1B this one-evaluation sampler is comparable to
  two-step sampling at about half the latency.
- **Commitment-guided weight sharing.** On LM1B, a two-block layout that keeps the block at
  the largest commitment transition private reaches 75.0% same-noise agreement with the
  release, versus 68.6% for alternating blocks at equal storage. With the shared block
  fixed, the private block's inherited weights matter more than its position.

## Repository layout

```
.                          upstream FLM code (unchanged): models/, configs/, algo.py, main.py, ...
depth_as_time/
  make_paper.py            regenerates every paper figure (PDF) and table (Markdown) from results/
  lib/                     shared helpers: paths, logit lens, CPU model loader, GenPPL, MMD
  experiments/
    analysis/              Sec. 3-4: endpoint distance, readout strip, commitment, teacher time
    guidance/              Sec. 4.3: late-update guidance, sample scoring, OWT distribution
    sharing/full_block/    Sec. 5: full-block weight sharing and the placement factorial
    sharing/width_allocation/  Sec. 5: commitment-slot selection, width sweep, Stage-A criteria
    sharing/mlp_only/      App.: MLP-only sharing factorial and native-attention variants
  slurm/                   launchers for every GPU experiment in the paper (see below)
  results/                 archived summaries behind the paper's numbers (33 MB)
```

[`depth_as_time/README.md`](depth_as_time/README.md) maps every paper figure, table and
inline number to its script and result file.

## Setup

The experiments ran on NVIDIA B200/GB200 GPUs with PyTorch 2.x (NGC container) and Python 3.12.

```bash
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation   # match your torch/CUDA version
pip install matplotlib scikit-learn pyarrow safetensors mauve-text
```

`depth_as_time/make_paper.py` and the summary scripts need only NumPy, SciPy and
matplotlib (no GPU, no torch).

### Checkpoints

Download the four released checkpoints from Hugging Face, one directory per model:

```bash
export FLM_CKPT_DIR=$PWD/checkpoints
for m in FLM-B-LM1B FMLM-B-LM1B FLM-B-OWT FMLM-B-OWT; do
    huggingface-cli download david3684/$m --local-dir $FLM_CKPT_DIR/$m
done
```

The scorers are `openai-community/gpt2-large` (revision `32b71b12589c2f8d625668d2335a01cac3249519`)
and `Qwen/Qwen3-0.6B`. Tokenizers are `google-bert/bert-base-uncased` (LM1B) and
`openai-community/gpt2` (OWT). Pre-download them into `HF_HOME`; most GPU scripts run with
`HF_HUB_OFFLINE=1`.

### Data

- **LM1B.** The MMD reference features of 2,048 held-out LM1B test chunks are shipped in
  `depth_as_time/results/lm1b_reference/` (9.7 MB), so no LM1B download is needed.
- **OWT.** The OWT distribution evaluation rebuilds FLM's validation split
  (`openwebtext`, `train[-100000:]`). Put the last two parquet shards of the Hugging Face
  `openwebtext` dataset (`train-00078-of-00080.parquet`, `train-00079-of-00080.parquet`) in
  `$FLM_DATA_DIR/owt_heldout/`.

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `FLM_CKPT_DIR` | `<repo>/checkpoints` | released FLM/FMLM checkpoints, one directory per model |
| `FLM_DATA_DIR` | `<repo>/data` | held-out OWT parquet shards (`owt_heldout/`) |
| `FLM_OUT_DIR` | Python: `depth_as_time/results`; Slurm: `<repo>/outputs/depth_as_time` | where experiments write (and summaries read) results |
| `FLM_LOG_DIR` | `$FLM_OUT_DIR/logs` | per-worker logs of the Slurm launchers |
| `FLM_VENV` | unset | virtualenv activated inside each Slurm job |
| `FLM_CONTAINER_IMAGE` | unset | Pyxis/Enroot image; when set, jobs run inside it (`FLM_CONTAINER_MOUNTS` overrides the mounts) |
| `FLM_QWEN_PATH` | `Qwen/Qwen3-0.6B` | local path or hub ID of the Qwen3 scorer |
| `HF_HOME` | `<repo>/.cache/huggingface` | Hugging Face cache used by the launchers |
| `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_QOS` | from the script header | standard Slurm overrides; the launchers set no account |

When Python scripts run outside Slurm with `FLM_OUT_DIR` unset, they write into
`depth_as_time/results`, next to the archived files. Set `FLM_OUT_DIR` to keep fresh runs
separate.

## Reproducing the paper

Run every command from the repository root.

### Figures and tables from the archived results (CPU, < 1 min)

```bash
python -m depth_as_time.make_paper            # -> outputs/paper/figures/*.pdf, outputs/paper/tables.md
python -m depth_as_time.make_paper --only tables
```

This rebuilds all six figures and the ten tables (clock, guide, compress, placement,
factorial, strength, controls_app, stagea, compsweep, timeconfirm) and prints the tables.

### Re-running the experiments

GPU launchers live in `depth_as_time/slurm/`. They source `slurm/env.sh`, which sets the
variables above. Pass the account on the command line (`sbatch --account=<acct> ...`) or
through `SBATCH_ACCOUNT`. Headers request `beta_test` (`--qos=test`, ≤ 2 h) or `beta`
(`--qos=standard`) partitions; override them with `-p`/`--qos` on other clusters.
`slurm/run.sbatch COMMAND...` runs a single command on one GPU.

**Sec. 3-4, readout analysis** (one GPU each, < 1 h; `run.sbatch`):

```bash
R=depth_as_time/slurm/run.sbatch; A=depth_as_time.experiments.analysis
sbatch $R python -m $A.probe_onestep --student FMLM-B-LM1B --teacher FLM-B-LM1B --n_samples 256 --batch_size 16 --seed 0
sbatch $R python -m $A.probe_onestep --student FMLM-B-OWT --teacher FLM-B-OWT --tokenizer openai-community/gpt2 \
    --n_samples 128 --batch_size 4 --n_text 4 --out $FLM_OUT_DIR/owt/onestep
sbatch $R python -m $A.probe_multistep --n_samples 256 --batch_size 32
sbatch $R python -m $A.probe_multistep --student FMLM-B-OWT --n_samples 64 --batch_size 4 --rollout_steps 2,4 \
    --out $FLM_OUT_DIR/owt/multistep
sbatch $R python -m $A.probe_controls
sbatch $R python -m $A.probe_controls --student FMLM-B-OWT --teacher FLM-B-OWT --fit_batches 8 --eval_batches 8 \
    --batch_size 4 --out $FLM_OUT_DIR/owt/controls
sbatch $R python -m $A.probe_commit --n_samples 256 --batch_size 16
sbatch $R python -m $A.probe_commit --student FMLM-B-OWT --teacher FLM-B-OWT --n_samples 64 --batch_size 4 \
    --out $FLM_OUT_DIR/commit/owt
```

**Teacher time and solver queries** (CPU, uses the checkpoints; Tables clock and timeconfirm):

```bash
A=depth_as_time.experiments.analysis
python -m $A.collect_fresh_trajectories LM1B            # fresh-input trajectories (seed 61453)
python -m $A.collect_fresh_trajectories OWT             # optionally sharded: --first/--last, then --combine-shards
python -m $A.teacher_time_maps && python -m $A.teacher_time_lexical
python -m $A.teacher_time_confirm --backend cpu         # Table timeconfirm
python -m $A.teacher_lock_time                          # needs commit/{lm1b,owt}/stats.npz from probe_commit
python -m $A.solver_query_votes LM1B && python -m $A.solver_query_votes OWT
python -m $A.solver_query_table                         # Table clock
```

**Sec. 4.3, late-update guidance** (4 GPUs each):

```bash
S=depth_as_time/slurm
sbatch $S/guidance_depth.sbatch                                  # Fig. guidance_depth, Table guide (LM1B), latency
sbatch $S/owt_distribution.sbatch $FLM_OUT_DIR/guidance_depth/job_<id>     # Table guide (OWT)
sbatch $S/guidance_followups.sbatch $FLM_OUT_DIR/guidance_depth/job_<id> \
       $FLM_OUT_DIR/owt_distribution/job_<id>                    # Table compsweep, MMD SEs, qualitative samples
sbatch $S/late_readout_ablation.sbatch                           # Table strength
sbatch $S/late_readout_ablation.sbatch scale                     # Fig. matched_short_nll
```

The late-update controls of Table controls_app run on CPU (192 LM1B inputs, seed 62300):

```bash
G=depth_as_time.experiments.guidance
python -m $G.late_refinement --seed 62300 --n 192 --out $FLM_OUT_DIR/late_refinement/pilot_62300_tokens.npz
python -m $G.late_refinement --seed 62300 --n 192 --intervention middle --out $FLM_OUT_DIR/late_refinement/middle_62300_tokens.npz
python -m $G.score_samples --tokens $FLM_OUT_DIR/late_refinement/pilot_62300_tokens.npz \
    --out $FLM_OUT_DIR/late_refinement/pilot_62300_quality_cpu.json
python -m $G.score_samples --precision bfloat16 --tokens $FLM_OUT_DIR/late_refinement/middle_62300_tokens.npz \
    --out $FLM_OUT_DIR/late_refinement/middle_62300_quality_bf16.json
python -m $G.score_samples --tokens depth_as_time/results/late_refinement/depth9_62300_tokens.npz \
    --out $FLM_OUT_DIR/late_refinement/depth9_62300_quality_cpu.json        # early-exit row (archived tokens)
```

**Sec. 5, full-block weight sharing** (Tables compress and placement, Fig. sharing_strip a-b):

```bash
S=depth_as_time/slurm
sbatch $S/train_full_block.sbatch 0 && sbatch $S/train_full_block.sbatch 1   # 8 students, 150k updates, 4 GPUs x <= 6 h each
sbatch $S/eval_full_block.sbatch                    # agreement/KL/entropy -> compress_eval/lm1b_{c,seeds}.json
sbatch $S/late_readout_ablation.sbatch              # (if not run above) its LM1B_tokens.npz feeds the next step
sbatch $S/genppl_stage_a.sbatch $FLM_OUT_DIR/late_refinement/ablation_b200_<id>/LM1B_tokens.npz   # canonical GenPPL + Stage-A stats
sbatch $S/table3_dist.sbatch $FLM_OUT_DIR/genppl_audit/job_<id>   # groups the rescored tokens; MMD, distinct-2
sbatch $S/placement_factorial.sbatch 0 && sbatch $S/placement_factorial.sbatch 1   # resubmit until done
sbatch $S/placement_factorial_eval.sbatch
sbatch $S/run.sbatch python -m depth_as_time.experiments.sharing.full_block.tied_block_depth   # Fig. sharing_strip (a, b)
```

**Sec. 5, width allocation and Stage A** (Fig. sharing_strip c, Table stagea; CPU):

```bash
W=depth_as_time.experiments.sharing.width_allocation
python -m $W.select_commitment_slot --model-dir $FLM_CKPT_DIR/FMLM-B-LM1B --dataset LM1B --sequences 8 --seed 61721 \
    --out $FLM_OUT_DIR/commitment_policy/selector_LM1B_61721.json          # likewise for OWT
python -m $W.commitment_width_sweep LM1B && python -m $W.commitment_width_sweep OWT
sbatch depth_as_time/slurm/run.sbatch python -m $W.probe_blocks --teacher FMLM-B-LM1B --out $FLM_OUT_DIR/blocks/lm1b
sbatch depth_as_time/slurm/run.sbatch python -m $W.probe_blocks --teacher FMLM-B-OWT --n_samples 16 --batch_size 4 \
    --out $FLM_OUT_DIR/blocks/owt
sbatch depth_as_time/slurm/run.sbatch python -m $W.probe_donor_damage --out $FLM_OUT_DIR/stage_a/donor_damage_summary.json
python -m $W.stage_a_analysis --block-stats $FLM_OUT_DIR/genppl_audit/job_<id>/stage_a/stage_a_block_stats.json --skip-stability
```

**Appendix, MLP-only sharing** (Table factorial and the native-attention comparison):

```bash
sbatch depth_as_time/slurm/mlp_factorial.sbatch lm1b      # 4 GPUs, <= 12 h; resumable
sbatch depth_as_time/slurm/mlp_factorial.sbatch owt
sbatch depth_as_time/slurm/native_attention.sbatch        # 2 GPUs, 72.12% vs 59.68% agreement
```

### Compute

The analysis probes and evaluations fit in 1-4 GPUs for under two hours each. The largest
jobs are the full-block students (two 4-GPU jobs, ≤ 6 h each), the placement factorial (two
4-GPU jobs, resubmitted until 150k updates) and the MLP-only factorial (two 4-GPU jobs,
≤ 12 h each). The wall-time limits in the script headers are upper bounds.

## Upstream FLM code

Everything outside `depth_as_time/` is the upstream FLM/FMLM implementation, unchanged
except for this README. For training FLM and FMLM from scratch, the original evaluation
scripts (`scripts/`) and baseline checkpoints, see the
[upstream repository](https://github.com/david3684/flm) and the
[project page](https://one-step-lm.github.io/).

## Citation and license

This project builds on Flow Map Language Models. Please cite the original work:

```bibtex
@article{lee2026flow,
    title={Flow Map Language Models: One-step Language Modeling via Continuous Denoising},
    author={Chanhyuk Lee and Jaehoon Yoo and Manan Agarwal
            and Sheel Shah and Jerry Huang
            and Aditi Raghunathan and Seunghoon Hong
            and Nicholas M. Boffi and Jinwoo Kim},
    journal={arXiv preprint arXiv:2602.16813},
    year={2026},
}
```

The upstream code builds on [Duo](https://github.com/s-sahoo/duo) and
[ReDi](https://github.com/Ugness/ReDi). The repository is released under the Apache License
2.0 ([LICENSE](LICENSE)), the license of the upstream FLM code.
