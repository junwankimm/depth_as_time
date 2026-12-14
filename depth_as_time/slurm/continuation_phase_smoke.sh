#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_phase_share
for spec in uninterrupted:8 resumed:3; do
 arm=${spec%:*};steps=${spec#*:}
 python -m depth_as_time.phase_share train --teacher FMLM-B-LM1B --steps "$steps" --seed 0 --eval-n 8 --checkpoint-every 2 --log-every 2 --out "$root/phase_smoke_lm_${arm}"
done
python -m depth_as_time.phase_share train --teacher FMLM-B-LM1B --steps 8 --seed 0 --eval-n 8 --checkpoint-every 2 --log-every 2 --resume --out "$root/phase_smoke_lm_resumed"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'phase_smoke_lm_uninterrupted/phase6/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'phase_smoke_lm_resumed/phase6/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step','metadata'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'],b['curve']):
 for k in ('step','loss','hidden','kl','grad_norm'):assert_exact(x[k],y[k])
with (r/'phase_smoke_real_resume_gate.json').open('x') as f:json.dump({'exact':True,'updates':8,'resume_after':3,'teacher':'FMLM-B-LM1B'},f,indent=2)
print('Phase8 uninterrupted versus3+5 resume exactly matches',flush=True)
PY
python -m depth_as_time.phase_share train --teacher FMLM-B-OWT --steps 8 --seed 0 --eval-n 8 --checkpoint-every 2 --log-every 2 --out "$root/phase_smoke_owt"
python -m depth_as_time.phase_share evaluate --run "$root/phase_smoke_lm_uninterrupted" --variant phase6 --checkpoint-name checkpoint_step8.pt --n 8 --reference depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json --out "$root/phase_smoke_lm_eval.json"
python -m depth_as_time.phase_share evaluate --run "$root/phase_smoke_owt" --variant phase4 --checkpoint-name checkpoint_step8.pt --n 8 --reference "$root/owt_quality_seed0_3000.json" --out "$root/phase_smoke_owt_eval.json"
