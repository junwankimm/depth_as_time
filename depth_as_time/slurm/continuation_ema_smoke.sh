#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_component_ema depth_as_time.tests.test_component_objective depth_as_time.tests.test_eval_component_share
python -m depth_as_time.refine_component_ema --source depth_as_time/results/mechanism_audit/share_confirm_seed1 \
 --source-checkpoint checkpoint_step60000.pt --variant anchor6 --updates 10 --checkpoint-every 5 --log-every 5 \
 --out "$root/ema_smoke_60k"
python -m depth_as_time.fork_component_objective --source depth_as_time/results/mechanism_audit/share_confirm_seed1 \
 --checkpoint-name checkpoint_step60000.pt --variants anchor6 --hidden-weight 1 --out "$root/ema_smoke_raw_control_60k"
python -m depth_as_time.component_share --variants anchor6 --steps 60010 --seed 1 --batch-size 8 \
 --eval-batch-size 8 --eval-n 128 --hidden-weight 1 --checkpoint-every 10 --log-every 10 \
 --resume --out "$root/ema_smoke_raw_control_60k"
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'ema_smoke_60k/anchor6/last.pt',map_location='cpu',weights_only=False)
b=torch.load(r/'ema_smoke_raw_control_60k/anchor6/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'][-10:],b['curve'][-10:]):
 for k in ('step','loss','hidden','kl','grad_norm'):assert_exact(x[k],y[k])
assert a['ema']['updates']==10
with (r/'ema_smoke_60k/exact_raw_trajectory_gate.json').open('x') as f:
 json.dump({'exact':True,'steps':10,'source_step':60000,'matched':['trainable','optimizer','generator','step','loss','hidden','kl','grad_norm']},f,indent=2)
print('Real raw trajectory identical to unmodified component_share for10 updates',flush=True)
PY
python -m depth_as_time.eval_component_share --run "$root/ema_smoke_60k/raw" --variants anchor6 \
 --checkpoint-name evaluation.pt --n 8 --batch-size 8 --seed 20261117 --out "$root/ema_smoke_60k/raw_eval_n8.json"
python -m depth_as_time.eval_component_share --run "$root/ema_smoke_60k/ema" --variants anchor6 \
 --checkpoint-name evaluation.pt --n 8 --batch-size 8 --seed 20261117 --out "$root/ema_smoke_60k/ema_eval_n8.json"
