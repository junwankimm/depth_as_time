#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
residual_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/conditional_residual_sources_v2
cd "$residual_sources"
export PYTHONPATH="$residual_sources"
python -m unittest depth_as_time.tests.test_conditional_residual depth_as_time.tests.test_residual_gates -q
residual_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
for residual_model in lm1b owt; do
 python -m depth_as_time.probe_conditional_residual --kind self --manifest "$residual_results/self_horizon_seed20261211/$residual_model/n128/features/manifest.json" --out "$residual_results/conditional_residual_self_raw/$residual_model.json"
done
for residual_kind in raw normalized; do
 if [ "$residual_kind" = raw ]; then residual_cache=self_horizon_seed20261211; else residual_cache=self_horizon_normalized_sources_seed20261211; fi
 python -m depth_as_time.probe_conditional_residual --kind diagonal --manifest "$residual_results/$residual_cache/lm1b/n128/features/manifest.json" --targets "$residual_results/diagonal_calibration_seed20261211/lm1b/n128/features/manifest.json" --out "$residual_results/conditional_residual_diagonal/$residual_kind.json"
done
