#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
residual_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/conditional_residual_sources_v1
cd "$residual_sources"
export PYTHONPATH="$residual_sources"
python -m unittest depth_as_time.tests.test_conditional_residual -q
residual_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
for residual_model in lm1b owt; do
 python -m depth_as_time.probe_conditional_residual --kind self --manifest "$residual_results/self_horizon_normalized_sources_seed20261211/$residual_model/n128/features/manifest.json" --out "$residual_results/conditional_residual_self_normalized/$residual_model.json"
done
for residual_baseline in answer answer_h0; do
 python -m depth_as_time.probe_conditional_residual --kind elf --baseline "$residual_baseline" --layers 0,3,12 --manifest "$residual_results/elf_ensemble_confirm_seed59.json.features/manifest.json" --out "$residual_results/conditional_residual_elf59/$residual_baseline.json"
done
