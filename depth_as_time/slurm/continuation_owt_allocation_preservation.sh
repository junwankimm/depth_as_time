#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'owt_allocation_preservation_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.owt_allocation_preservation generate --out depth_as_time/results/continuation_20261103/owt_allocation_preservation_seed20261229
