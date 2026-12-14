#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
owt_neighbor_quality_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_neighbor_quality_sources_v1
cd "$owt_neighbor_quality_sources"
export PYTHONPATH="$owt_neighbor_quality_sources:$owt_neighbor_quality_sources/depth_as_time"
python - <<'VERIFY'
import json,hashlib
from pathlib import Path
for p,h in json.load(open('source_sha256.json')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
VERIFY
python -m unittest depth_as_time.tests.test_owt_neighbor_preservation
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m depth_as_time.owt_neighbor_preservation generate --out "$root/owt_neighbor_preservation_seed20261229"
python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_owt_neighbor_matched_10000.json" --text-protocol source_clean --out "$root/native_attention_owt_neighbor_10000_clean_audit.json"
