#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:depth_as_time${PYTHONPATH:+:$PYTHONPATH}
r=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for folder in ['no_exception_sources_v1','no_exception_feature_sources_v1']:
 for p,h in json.loads((r/folder/'source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.probe_no_exception_features generate
python -m depth_as_time.probe_generation_distribution --evaluations "$r/native_attention_seed1_10000_n1024.json" "$r/native_attention_neighbor_seed1_10000_n1024.json" "$r/native_attention_importance_seed1_10000_n1024.json" "$r/no_exception_seed1_10000_n1024.json" --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$r/no_exception_features" --bootstrap 1000
python -m depth_as_time.probe_no_exception_features verify
python -m depth_as_time.probe_real_reference --reference "$r/lm1b_real_reference/reference_tokens.npz" --preservation "$r/no_exception_features/summary.json" --out "$r/no_exception_real_reference"
