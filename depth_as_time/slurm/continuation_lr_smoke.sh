#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_component_lr
for arm in uninterrupted resumed; do
 python -m depth_as_time.fork_component_lr --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --checkpoint-name checkpoint_step60000.pt --variant anchor6 --lr 1e-5 --out "$root/lr_smoke_${arm}"
done
for spec in uninterrupted:60010 resumed:60004 resumed:60010; do
 arm=${spec%:*};step=${spec#*:}
 python -m depth_as_time.component_share --variants anchor6 --steps "$step" --seed 1 --batch-size 8 --eval-batch-size 8 --eval-n 128 --hidden-weight 1 --lr 1e-5 --checkpoint-every 2 --log-every 2 --resume --out "$root/lr_smoke_${arm}"
done
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);a=torch.load(r/'lr_smoke_uninterrupted/anchor6/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'lr_smoke_resumed/anchor6/last.pt',map_location='cpu',weights_only=False)
for k in ('trainable','optimizer','generator','step','metadata'):assert_exact(a[k],b[k])
for x,y in zip(a['curve'][-10:],b['curve'][-10:]):
 for k in ('step','loss','hidden','kl','grad_norm'):assert_exact(x[k],y[k])
with (r/'lr_smoke_exact_resume_gate.json').open('x') as f:json.dump({'exact':True,'source_step':60000,'updates':10,'resume_after_updates':4,'lr':1e-5},f,indent=2)
print('Real low-LR uninterrupted10 versus4+6 resume identical',flush=True)
PY
python -m depth_as_time.probe_hidden_channel_weights --out "$root/hidden_channel_weights_n16"
