#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python -m unittest depth_as_time.tests.test_native_attention_share
for spec in uninterrupted:100 resumed:40; do
 arm=${spec%:*};steps=${spec#*:}
 python -m depth_as_time.native_attention_share train --teacher FMLM-B-LM1B --steps "$steps" --seed 1 --eval-n 8 --checkpoint-every 20 --log-every 20 --out "$root/native_attention_smoke_${arm}"
done
python -m depth_as_time.native_attention_share train --teacher FMLM-B-LM1B --steps 100 --seed 1 --eval-n 8 --checkpoint-every 20 --log-every 20 --resume --out "$root/native_attention_smoke_resumed"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch,statistics
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);variant='mlp_anchor6';a=torch.load(r/'native_attention_smoke_uninterrupted'/variant/'last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'native_attention_smoke_resumed'/variant/'last.pt',map_location='cpu',weights_only=False)
for key in ['trainable','optimizer','generator','step','metadata']:assert_exact(a[key],b[key])
for x,y in zip(a['curve'],b['curve']):
 for key in ['step','loss','hidden','kl','grad_norm']:assert_exact(x[key],y[key])
seconds=statistics.median(x['step_seconds'] for x in a['curve'][20:])
record={'exact':True,'updates':100,'resume_after':40,'median_warm_step_seconds':seconds,'projected3000_training_seconds':seconds*3000,'parameters':{'whole_model':85040186,'trainable':37830144},'teacher':'FMLM-B-LM1B'}
with (r/'native_attention_resume_gate.json').open('x') as f:json.dump(record,f,indent=2)
print('EXACT_RESUME_GATE',json.dumps(record),flush=True)
PY
python -m depth_as_time.native_attention_share evaluate --run "$root/native_attention_smoke_uninterrupted" --variant mlp_anchor6 --checkpoint-name checkpoint_step100.pt --n 8 --reference "$root/quality_seed1_10000.json" --out "$root/native_attention_smoke_eval.json"
