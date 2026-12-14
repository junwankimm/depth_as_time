#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:depth_as_time${PYTHONPATH:+:$PYTHONPATH}
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for folder in ['no_exception_sources_v1','no_exception_quality_sources_v1']:
 for p,h in json.loads((r/folder/'source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.audit_generation_quality --evaluation "$root/no_exception_matched_3000.json" --text-protocol source_clean --out "$root/no_exception_matched_3000_clean_audit.json"
python -m depth_as_time.native_attention_no_exception evaluate --run "$root/native_attention_no_exception_seed1" --step 10000 --out "$root/no_exception_seed1_10000.json"
python -m depth_as_time.prepare_no_exception_audit --evaluation "$root/no_exception_seed1_10000.json" --out "$root/no_exception_matched_10000.json"
python -m depth_as_time.audit_generation_quality --evaluation "$root/no_exception_matched_10000.json" --text-protocol source_clean --out "$root/no_exception_matched_10000_clean_audit.json"
