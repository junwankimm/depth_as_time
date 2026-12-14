#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import json,hashlib
r=Path('depth_as_time/results/continuation_20261103')
assert json.loads((r/'normalized_hint_smoke_resume_gate.json').read_text())['exact']
for p,h in json.loads((r/'normalized_hint_training_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
resume=()
if [[ -f "$root/normalized_hint_refine_seed1/anchor6/last.pt" ]]; then resume=(--resume); fi
python -m depth_as_time.refine_component_normalized_hint --source depth_as_time/results/mechanism_audit/share_confirm_seed1 --source-checkpoint checkpoint_step100000.pt --updates 5000 --checkpoint-every 1000 --log-every 1000 --out "$root/normalized_hint_refine_seed1" "${resume[@]}"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
r=Path(sys.argv[1]);a=torch.load(r/'normalized_hint_refine_seed1/anchor6/last.pt',map_location='cpu',weights_only=False);b=torch.load(r/'ema_refine_seed1/anchor6/last.pt',map_location='cpu',weights_only=False)
assert a['step']==b['step']==105000 and torch.equal(a['generator'],b['generator'])
with (r/'normalized_hint_refine_seed1/final_noise_pair_gate.json').open('x') as f:json.dump({'exact':True,'step':105000,'reference':'ema_refine_seed1/anchor6/last.pt'},f,indent=2)
PY
