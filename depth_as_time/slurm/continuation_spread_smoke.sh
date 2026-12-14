#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'spread_smoke_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m unittest depth_as_time.tests.test_spread_share -v
for spec in uninterrupted:8 resumed:3; do
 arm=${spec%:*};steps=${spec#*:}
 python -m depth_as_time.spread_share train --teacher FMLM-B-OWT --steps "$steps" --seed 0 --eval-n 8 --checkpoint-every 2 --log-every 2 --out "$root/spread_smoke_${arm}"
done
python -m depth_as_time.spread_share train --teacher FMLM-B-OWT --steps 8 --seed 0 --eval-n 8 --checkpoint-every 2 --log-every 2 --resume --out "$root/spread_smoke_resumed"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'spread_smoke_uninterrupted/spread4/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'spread_smoke_resumed/spread4/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step','metadata'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'],b['curve']):
 for k in ('step','loss','hidden','kl','grad_norm'):assert_exact(x[k],y[k])
with (r/'spread_smoke_real_resume_gate.json').open('x') as f:json.dump({'exact':True,'updates':8,'resume_after':3,'teacher':'FMLM-B-OWT'},f,indent=2)
print('Spread8 uninterrupted versus3+5 resume exactly matches',flush=True)
PY
python -m depth_as_time.spread_share evaluate --run "$root/spread_smoke_uninterrupted" --variant spread4 --checkpoint-name checkpoint_step8.pt --n 8 --reference "$root/owt_quality_seed0_3000.json" --out "$root/spread_smoke_eval.json"
