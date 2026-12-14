# Fixed native-attention training-seed replication — awaiting root review

Replicate only native MLP exceptions6 and7 with training-noise seed0. Both retain all12 native-initialized attention sets and donor5 at the other11 MLP applications. Use the unchanged standalone primary/neighbor modules, 85,040,186 total and37,830,144 trainable parameters, B8, Adam1e-4, raw hidden hints1 plus endpointKL1, gradient clipping1, dropout disabled. Do not repeat anchor0, select another slot, or change the recipe.

Primary comparison: native6−native7 at10k, reporting original-token fidelity, endpointKL, and transition-commit depth7 versus neighbors6/8 using the existing within-sequence confidence5×independent generated-frequency4 overlap procedure. The3k checkpoint is secondary. Use fixed evaluation noise20261117, n256, B8, existing native commitment labels, and exact teacher-token equality. Keep the existing3/10-bin sensitivity and all13 groups; no reselection. Compare training seeds0/1 separately, with sequence intervals conditional on each fitted pair, not a population confidence interval across two seeds.

The smallest execution is one one-GPU training allocation, followed by one short paired evaluation allocation. The existing drivers save atomic resumable state and immutable checkpoints every1k, including3k and10k. Training proceeds continuously to10k; no optimizer reset occurs at3k. Validate identical final generator states between exceptions at both budgets, and distinct states from seed1. Preserve the default backward kernel. Existing real-model initialization/frozen-boundary gates run automatically. No further architectural smoke allocation is needed: the two identical classes already passed their actual8 versus3+5 restore tests, and only the dedicated noise seed changes.

Measured seed1 training time: primary6 required161.4s to3k plus297.6s to10k; neighbor7 required635.9s for10k. Thus two10k runs should require about18–21minutes including loading and checkpoint writes. Proposed training cap25minutes on one beta_test GPU, plus5minutes for evaluation (expected1–2minutes). Expected total≈0.33–0.38GPU-hours; maximum allocated caps0.50GPU-hours. Every submission must specify account ny_sainingxie_advancing and qos=test. No job is submitted by this plan.

Existing files are about455MB per full Adam checkpoint; the unchanged driver retains12 .pt files per run, totaling approximately5.15GB per arm. Reserve10.5GB Scratch for both arms and small token/metric outputs. No model download or GPT2 feature extraction is required for this replication.

## Exact training commands inside the reviewed Slurm allocation

These use the already frozen executable source archive. Validate its source manifest first. They refuse existing fresh output directories; an interrupted run must explicitly resume from its saved last.pt after inspecting its step, rather than restart or overwrite it.

```bash
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
cd /ddn/scratch/nyu/awg4562/flm
replication_archive=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/native_attention_importance_sources_v1
replication_root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
export PYTHONPATH="$replication_archive:$replication_archive/depth_as_time"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$replication_archive/depth_as_time/native_attention_share.py" train --teacher FMLM-B-LM1B --seed 0 --steps 10000 --checkpoint-every 1000 --log-every 1000 --out "$replication_root/native_attention_seed0"
python "$replication_archive/depth_as_time/native_attention_neighbor.py" train --teacher FMLM-B-LM1B --seed 0 --steps 10000 --checkpoint-every 1000 --log-every 1000 --out "$replication_root/native_attention_neighbor_seed0"
```

Evaluate both budgets using the same existing original-token reference:

```bash
for replication_step in 3000 10000; do
 python "$replication_archive/depth_as_time/native_attention_share.py" evaluate --run "$replication_root/native_attention_seed0" --variant mlp_anchor6 --checkpoint-name "checkpoint_step${replication_step}.pt" --n 256 --reference "$replication_root/quality_seed1_10000.json" --out "$replication_root/native_attention_seed0_${replication_step}.json"
 python "$replication_archive/depth_as_time/native_attention_neighbor.py" evaluate --run "$replication_root/native_attention_neighbor_seed0" --variant mlp_anchor7 --checkpoint-name "checkpoint_step${replication_step}.pt" --n 256 --reference "$replication_root/quality_seed1_10000.json" --out "$replication_root/native_attention_neighbor_seed0_${replication_step}.json"
 python "$replication_archive/depth_as_time/summarize_commit_retention.py" --covariates "$replication_root/native_attention_neighbor_covariates_n256.npz" --first "$replication_root/native_attention_seed0_${replication_step}_mlp_anchor6.npz" --second "$replication_root/native_attention_neighbor_seed0_${replication_step}_mlp_anchor7.npz" --frequency-reference /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz --transition 7 --special-ids 0,100,101,102,103 --out "$replication_root/native_attention_seed0_retention_${replication_step}.json"
done
```

CPU final analysis should reconstruct per-sequence fidelity from actual token arrays, check counts/metadata/noise provenance, and reuse the existing paired-difference helper for KL/fidelity. The existing neighbor bundler hardcodes seed1 and must not be reused unmodified; a small isolated seed0 summary is sufficient. Quality and independent-reference results from seed1 remain descriptive evidence for those particular models, rather than being silently relabeled as training-seed replication.
