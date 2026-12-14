#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - "$root" <<'PY'
import os,sys,shutil
from pathlib import Path
r=Path(sys.argv[1]);source=r/'native_attention_seed1/mlp_anchor6'
for name in ['original','bounded']:
 dest=r/f'native_attention_continuation_smoke_{name}/mlp_anchor6';dest.mkdir(parents=True,exist_ok=False)
 os.link(source/'checkpoint_step10000.pt',dest/'last.pt');shutil.copy2(source/'metadata.json',dest/'metadata.json')
PY
python -m depth_as_time.native_attention_share train --teacher FMLM-B-LM1B --steps 10008 --seed 1 --resume --checkpoint-every 1000 --log-every 1000 --out "$root/native_attention_continuation_smoke_original"
python -m depth_as_time.continue_native_attention --run "$root/native_attention_continuation_smoke_bounded" --steps 10008
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);states=[torch.load(r/f'native_attention_continuation_smoke_{x}/mlp_anchor6/last.pt',map_location='cpu',weights_only=False) for x in ['original','bounded']]
a,b=states
for key in ['trainable','optimizer','generator','step','metadata']:assert_exact(a[key],b[key])
for x,y in zip(a['curve'],b['curve']):
 for k in ['step','loss','hidden','kl','grad_norm']:assert_exact(x[k],y[k])
with (r/'native_attention_continuation_smoke_gate.json').open('x') as f:json.dump({'exact_original_vs_storage_only_driver':True,'start':10000,'end':10008,'weights_adam_rng_metadata_losses_identical':True},f,indent=2)
print('Storage-only continuation driver exactly reproduces original8updates',flush=True)
PY
