#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:depth_as_time${PYTHONPATH:+:$PYTHONPATH}
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'no_exception_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
case "$1" in
smoke)
 python -m unittest depth_as_time.tests.test_native_attention_no_exception
 python -m depth_as_time.native_attention_no_exception smoke
 ;;
train)
 python - <<'PY'
import json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');d=json.loads((r/'no_exception_smoke_gate.json').read_text());assert d['exact_default_backend_8_vs_3_plus_5'] and d['all_weights_adam_rng_losses_exact']
PY
 python -m depth_as_time.native_attention_no_exception train --steps 3000 --out "$root/native_attention_no_exception_seed1"
 python -m depth_as_time.native_attention_no_exception train --steps 10000 --resume --out "$root/native_attention_no_exception_seed1"
 ;;
evaluate)
 for step in 3000 10000; do
  python -m depth_as_time.native_attention_no_exception evaluate --run "$root/native_attention_no_exception_seed1" --step "$step" --out "$root/no_exception_seed1_${step}.json"
  python -m depth_as_time.audit_generation_quality --evaluation "$root/no_exception_seed1_${step}.json" --text-protocol source_clean --out "$root/no_exception_seed1_${step}_clean_audit.json"
 done
 ;;
*) exit 2 ;;
esac
