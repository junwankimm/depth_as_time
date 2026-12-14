#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
replication_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_seed1_replication_sources_v1
cd "$replication_sources"
export PYTHONPATH="$replication_sources"
replication_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
for replication_step in 3000 10000; do
 python -m depth_as_time.eval_component_share --run "$replication_results/owt_native_seed1" --variants anchor4,anchor5 --checkpoint-name "checkpoint_step${replication_step}.pt" --n 256 --batch-size 2 --seed 20261117 --out "$replication_results/owt_native_seed1_${replication_step}.json"
 python -m depth_as_time.summarize_commit_retention --covariates "$replication_results/commit_owt_seed20261117.npz" --first "$replication_results/owt_native_seed1_${replication_step}_anchor4.npz" --second "$replication_results/owt_native_seed1_${replication_step}_anchor5.npz" --frequency-reference "$replication_results/owt_pilot_seed0/anchor3/initial.npz" --transition 5 --special-ids 50256 --out "$replication_results/owt_seed1_retention_${replication_step}.json"
done
