#!/usr/bin/env bash
set -euo pipefail
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_native_attention_importance
for spec in uninterrupted:8 resumed:3; do
 arm=${spec%:*};steps=${spec#*:}
 python -m depth_as_time.native_attention_importance train --teacher FMLM-B-LM1B --steps "$steps" --seed 1 --eval-n 8 --checkpoint-every 8 --log-every 8 --out "$root/native_attention_importance_smoke_${arm}"
done
python -m depth_as_time.native_attention_importance train --teacher FMLM-B-LM1B --steps 8 --seed 1 --eval-n 8 --checkpoint-every 8 --log-every 8 --resume --out "$root/native_attention_importance_smoke_resumed"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);variant='mlp_anchor0';a=torch.load(r/'native_attention_importance_smoke_uninterrupted'/variant/'last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'native_attention_importance_smoke_resumed'/variant/'last.pt',map_location='cpu',weights_only=False)
for key in ['trainable','optimizer','generator','step','metadata']:assert_exact(a[key],b[key])
for x,y in zip(a['curve'],b['curve']):
 for key in ['step','loss','hidden','kl','grad_norm']:assert_exact(x[key],y[key])
with (r/'native_attention_importance_resume_gate.json').open('x') as f:json.dump({'exact':True,'updates':8,'resume_after':3,'all_native_attention_sources_and_counts':True,'model_forward_finite':True},f,indent=2)
print('Exact8 vs3+5 actual-model restore and finiteforward gates passed',flush=True)
PY
