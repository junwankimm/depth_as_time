#!/usr/bin/env bash
set -euo pipefail
root=/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103
python - <<'PY'
import json,hashlib
from pathlib import Path
r=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103')
assert json.loads((r/'native_attention_importance_resume_gate.json').read_text())['exact']
for p,h in json.loads((r/'native_attention_importance_sources_v1/source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.native_attention_importance train --teacher FMLM-B-LM1B --steps 10000 --seed 1 --checkpoint-every 1000 --log-every 1000 --out "$root/native_attention_importance_seed1"
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);rows={}
for step in [3000,10000]:
 a=torch.load(r/f'native_attention_importance_seed1/mlp_anchor0/checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
 b=torch.load(r/f'native_attention_seed1/mlp_anchor6/checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
 assert torch.equal(a['generator'],b['generator']);assert a['step']==b['step']==step
 rows[str(step)]={'exact_training_noise':True,'step':step}
with (r/'native_attention_importance_training_noise_gate.json').open('x') as f:json.dump(rows,f,indent=2)
PY
