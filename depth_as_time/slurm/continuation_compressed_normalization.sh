#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_compressed_trajectory
python -m depth_as_time.probe_compressed_trajectory \
 --run depth_as_time/results/mechanism_audit/share_confirm_seed1 --evaluations-root "$root" \
 --covariates "$root/commit_lm1b_seed20261117.npz" --steps 10000,30000,60000,100000 \
 --n 1024 --batch-size 8 --seed 20261117 --normalization-diagnostic \
 --out "$root/compressed_normalization_seed1"
python - "$root" <<'PY'
import json,sys,numpy as np
from pathlib import Path
r=Path(sys.argv[1]);records=[]
for step in (10000,30000,60000,100000):
 for variant in ('anchor6','anchor7'):
  key=f'{step}_{variant}'
  with np.load(r/'compressed_trajectory_seed1'/(key+'.npz')) as old,np.load(r/'compressed_normalization_seed1'/(key+'.npz')) as new:
   for field in ('predictions','relative_mse','cosine','norm_ratio','fixed_target_commit','own_final_commit'):
    np.testing.assert_array_equal(old[field],new[field],err_msg=key+' '+field)
  records.append(key)
with (r/'compressed_normalization_seed1/exact_recollection_gate.json').open('x') as f:
 json.dump({'exact':True,'models':records,'all13_predictions_and_raw_geometry_unchanged':True},f,indent=2)
print('All8 models: every saved13-depth argmax and raw geometry array identical to prior collection',flush=True)
PY
