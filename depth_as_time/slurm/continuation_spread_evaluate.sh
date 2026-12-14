#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'spread_evaluation_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
for step in 3000 10000; do
 python -m depth_as_time.spread_share evaluate --run "$root/spread_owt_seed0" --variant spread4 --checkpoint-name "checkpoint_step${step}.pt" --n 256 --quality --reference "$root/owt_quality_seed0_${step}.json" --out "$root/spread_owt_seed0_${step}.json"
 python depth_as_time/audit_generation_quality.py --evaluation "$root/spread_owt_seed0_${step}.json" --out "$root/spread_owt_seed0_${step}_audit.json"
 python depth_as_time/audit_generation_quality.py --evaluation "$root/spread_owt_seed0_${step}.json" --text-protocol source_clean --out "$root/spread_owt_seed0_${step}_clean_audit.json"
done
