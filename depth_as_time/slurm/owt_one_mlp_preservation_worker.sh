#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
owt_one_mlp_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_one_mlp_preservation_sources_v1
cd "$owt_one_mlp_sources"
export PYTHONPATH="$owt_one_mlp_sources:$owt_one_mlp_sources/depth_as_time"
python - <<'VERIFY'
import json,hashlib
from pathlib import Path
for p,h in json.load(open('source_sha256.json')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
r=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103')
d=json.loads((r/'owt_no_exception_analysis/summary.json').read_text())
assert all(all(g.values()) for g in d['gates'].values())
for p,h in d['source_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
VERIFY
python -m unittest depth_as_time.tests.test_owt_one_mlp_preservation
python -m depth_as_time.owt_one_mlp_preservation generate --out /ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_one_mlp_preservation_seed20261229
