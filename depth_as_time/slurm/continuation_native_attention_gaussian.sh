#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'native_attention_gaussian_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m unittest depth_as_time.tests.test_native_attention_gaussian depth_as_time.tests.test_gaussian_input depth_as_time.tests.test_gaussian_export
python -m depth_as_time.native_attention_gaussian export --out depth_as_time/results/continuation_20261103/native_attention6_60000_gaussian
python -m depth_as_time.native_attention_gaussian reload --out depth_as_time/results/continuation_20261103/native_attention6_60000_gaussian
