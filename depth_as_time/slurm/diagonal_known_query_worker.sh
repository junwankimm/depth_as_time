#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ruler_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
ruler_sources="$ruler_results/conditional_residual_sources_v2"
cd "$ruler_sources"
export PYTHONPATH="$ruler_sources"
python -m depth_as_time.probe_conditional_residual --kind diagonal --manifest "$ruler_results/diagonal_known_query_controls/manifest.json" --targets "$ruler_results/diagonal_calibration_seed20261211/lm1b/n128/features/manifest.json" --layers 1,2,3,4,5,6,7,8,9 --out "$ruler_results/diagonal_known_query_controls/fits.json"
