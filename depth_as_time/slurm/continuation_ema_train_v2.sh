#!/usr/bin/env bash
set -euo pipefail
variant=$1
python - <<'PY'
from pathlib import Path
import json,hashlib
p=Path('depth_as_time/results/continuation_20261103/ema_training_sources_v2/source_sha256.json')
for name,expected in json.loads(p.read_text()).items():
 if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Frozen source changed: '+name)
print('Frozen EMA sources verified',flush=True)
PY
python -m depth_as_time.refine_component_ema \
 --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --source-checkpoint checkpoint_step100000.pt \
 --variant "$variant" --updates 5000 --decay .999 --checkpoint-every 1000 --log-every 1000 \
 --out depth_as_time/results/continuation_20261103/ema_refine_seed1
