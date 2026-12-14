#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
freeze="$root/owt_preservation_sources_v1"
python - "$freeze" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);d=json.loads((p/'source_sha256.json').read_text())
for name,expected in d.items():
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
pilot=json.loads((p.parent/'owt_preservation_pilot16/summary.json').read_text())
assert pilot['gates']['exact_reextraction'] and pilot['gates']['padding']['last_valid_matches_unpadded']
PY
export PYTHONPATH=.
python "$freeze/owt_preservation.py" generate \
 --native "$root/owt_pilot_seed0" --phase "$root/phase_owt_seed0" \
 --out "$root/owt_preservation_generation_seed20261229"
python "$freeze/owt_preservation.py" features \
 --generation "$root/owt_preservation_generation_seed20261229/manifest.json" \
 --out "$root/owt_preservation_features_seed20261229" --batch-size 8
