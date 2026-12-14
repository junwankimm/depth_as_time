#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_component_normalized_hint
for spec in uninterrupted:10 resumed:4; do
 arm=${spec%:*};stop=${spec#*:}
 python -m depth_as_time.refine_component_normalized_hint --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --source-checkpoint checkpoint_step100000.pt --updates 10 --stop-after-updates "$stop" --checkpoint-every 2 --log-every 2 --out "$root/normalized_hint_smoke_${arm}"
done
python -m depth_as_time.refine_component_normalized_hint --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --source-checkpoint checkpoint_step100000.pt --updates 10 --checkpoint-every 2 --log-every 2 --resume --out "$root/normalized_hint_smoke_resumed"
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'normalized_hint_smoke_uninterrupted/anchor6/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'normalized_hint_smoke_resumed/anchor6/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step','metadata','refinement_spec'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'][-10:],b['curve'][-10:]):
 for k in ('step','loss','raw_hint','normalized_hint','kl','grad_norm'):assert_exact(x[k],y[k])
with (r/'normalized_hint_smoke_resume_gate.json').open('x') as f:json.dump({'exact':True,'source_step':100000,'updates':10,'resume_after_updates':4},f,indent=2)
print('Normalized-hint10 uninterrupted versus4+6 resume exactly identical',flush=True)
PY
python -m depth_as_time.eval_component_share --run "$root/normalized_hint_smoke_uninterrupted" --variants anchor6 --checkpoint-name checkpoint_step100010.pt --n 8 --batch-size 8 --seed 20261117 --out "$root/normalized_hint_smoke_eval_n8.json"
