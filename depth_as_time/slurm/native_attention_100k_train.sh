#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - "$root/native_attention_100k_source/source_manifest.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
for p,h in json.loads(Path(sys.argv[1]).read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.continue_native_attention_100k --run "$root/native_attention_seed1" --steps 100000
