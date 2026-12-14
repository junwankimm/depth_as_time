#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - "$root/native_attention_repair_source/source_manifest.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
for path,h in json.loads(Path(sys.argv[1]).read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
PY
for extra in 11 0; do
 python -m depth_as_time.native_attention_repair train --teacher FMLM-B-LM1B --extra-slot "$extra" --steps 3000 --seed 1 --checkpoint-every 1000 --log-every 500 --out "$root/native_attention_repair_seed1"
done
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);states=[torch.load(r/'native_attention_repair_seed1'/f'mlp6_extra{x}'/'checkpoint_step3000.pt',map_location='cpu',weights_only=False) for x in [11,0]]
base=torch.load(r/'native_attention_seed1/mlp_anchor6/checkpoint_step3000.pt',map_location='cpu',weights_only=False)
assert all(x['step']==3000 and torch.equal(x['generator'],base['generator']) for x in states)
with (r/'native_attention_repair_training_noise_gate.json').open('x') as f:json.dump({'step':3000,'seed':1,'exact_pair_and_native6_training_noise_state':True,'equal_trainable_parameters':42552576,'extra_slots':[11,0]},f,indent=2)
PY
