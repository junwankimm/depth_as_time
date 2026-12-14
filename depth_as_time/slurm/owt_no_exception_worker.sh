#!/usr/bin/env bash
set -euo pipefail
source /ddn/scratch/nyu/awg4562/envs/flm/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
owt_no_exception_sources=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103/owt_no_exception_sources_v1
cd "$owt_no_exception_sources"
export PYTHONPATH="$owt_no_exception_sources:$owt_no_exception_sources/depth_as_time"
python - <<'VERIFY'
import json,hashlib
from pathlib import Path
for p,h in json.load(open('source_sha256.json')).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
VERIFY
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
case "$1" in
 train)
 python -m unittest depth_as_time.tests.test_native_attention_owt_no_exception depth_as_time.tests.test_bundle_owt_no_exception
 if [[ ! -f "$root/owt_no_exception_smoke_gate.json" ]]; then python -m depth_as_time.native_attention_owt_no_exception smoke; fi
 python -m depth_as_time.run_owt_no_exception
 ;;
 evaluate)
 for step in 3000 10000; do
 if [[ ! -f "$root/owt_no_exception_seed1_${step}.json" ]]; then
 python -m depth_as_time.native_attention_owt_no_exception evaluate --run "$root/native_attention_owt_no_exception_seed1" --step "$step" --n 256 --out "$root/owt_no_exception_seed1_${step}.json"
 fi
 if [[ ! -f "$root/owt_no_exception_matched_${step}.json" ]]; then python -m depth_as_time.bundle_owt_no_exception --root "$root" --step "$step"; fi
 if [[ ! -f "$root/owt_no_exception_seed1_${step}_clean_audit.json" ]]; then
 python -m depth_as_time.audit_generation_quality --evaluation "$root/owt_no_exception_seed1_${step}.json" --text-protocol source_clean --out "$root/owt_no_exception_seed1_${step}_clean_audit.json"
 fi
 done
 ;;
 *) exit 2 ;;
esac
