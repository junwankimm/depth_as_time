#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_matched_3000.json" --text-protocol source_clean --out "$root/native_attention_matched_3000_clean_audit.json"
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);candidate=torch.load(r/'native_attention_seed1/mlp_anchor6/checkpoint_step3000.pt',map_location='cpu',weights_only=False)
for p in [Path('depth_as_time/results/mechanism_audit/share_confirm_seed1/anchor6/checkpoint_step3000.pt'),r/'attention_capacity_seed1/attention_only/checkpoint_step3000.pt']:
 saved=torch.load(p,map_location='cpu',weights_only=False);assert torch.equal(candidate['generator'],saved['generator'])
with (r/'native_attention_training_noise_gate3000.json').open('x') as f:json.dump({'exact_training_noise_state_all_three':True,'step':3000,'seed':1},f,indent=2)
PY
