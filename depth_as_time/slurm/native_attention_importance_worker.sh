#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
importance_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/native_attention_importance_sources_v1
cd "$importance_sources"
export PYTHONPATH="$importance_sources:$importance_sources/depth_as_time"
python - <<'VERIFY'
import json,hashlib
from pathlib import Path
for p,h in json.load(open('source_sha256.json')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
r=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103')
a=json.load(open(r/'native_attention_neighbor_matched_10000.json'));b=json.load(open(r/'native_attention_neighbor_retention_10000.json'))
assert a['native6_minus_native7']['agreement']['paired_sequence_bootstrap_ci95'][0]>0
assert b['joint_matched']['5']['contrast_ci95'][0]>0
VERIFY
case "$1" in
 smoke) bash depth_as_time/slurm/native_attention_importance_smoke.sh ;;
 train) bash depth_as_time/slurm/native_attention_importance_train.sh ;;
 evaluate) bash depth_as_time/slurm/native_attention_importance_evaluate.sh ;;
 *) exit 2 ;;
esac
