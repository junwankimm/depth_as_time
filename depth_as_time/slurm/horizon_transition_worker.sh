#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
horizon_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/horizon_transition_sources_v1
cd "$horizon_sources"
export PYTHONPATH="$horizon_sources"
python -m unittest depth_as_time.tests.test_horizon_transition -q
horizon_results=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.probe_horizon_transition --n 8 --out "$horizon_results/horizon_transition_seed20261231/smoke"
python - "$horizon_results/horizon_transition_seed20261231/smoke/summary.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]));predicted=sum(x['scientific_seconds'] for x in m['models'].values())*32+60
print('Predicted full256 runtime including reload allowance',predicted,flush=True)
if predicted>240:raise RuntimeError('Measured smoke timing exceeds bounded5min allocation; do not start full run')
PY
python -m depth_as_time.probe_horizon_transition --n 256 --reference "$horizon_results/horizon_transition_seed20261231/smoke" --out "$horizon_results/horizon_transition_seed20261231/n256"
