#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'elf_frozen_rms_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m unittest depth_as_time.tests.test_elf_frozen_rms depth_as_time.tests.test_conditional_residual
python -m depth_as_time.elf.probe_frozen_rms --mode "$1" --out "depth_as_time/results/continuation_20261103/elf_frozen_rms_${1}.json"
