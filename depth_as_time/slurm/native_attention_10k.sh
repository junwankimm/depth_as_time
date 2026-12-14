#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
import json,hashlib
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');gate=json.loads((r/'native_attention_resume_gate.json').read_text());assert gate['exact']
assert gate['median_warm_step_seconds']*7000<480
summary=json.loads((r/'native_attention_summary_3000.json').read_text())
assert summary['rows']['mlp_anchor6']['agreement']>summary['rows']['attention_only']['agreement']
assert summary['rows']['mlp_anchor6']['kl']<summary['rows']['attention_only']['kl']
for p,h in json.loads((r/'native_attention_sources_v1/source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.native_attention_share train --teacher FMLM-B-LM1B --steps 10000 --seed 1 --resume --checkpoint-every 1000 --log-every 500 --out "$root/native_attention_seed1"
python -m depth_as_time.eval_component_share --run depth_as_time/results/mechanism_audit/share_confirm_seed1 --variants anchor6 --checkpoint-name checkpoint_step10000.pt --n 256 --batch-size 8 --seed 20261117 --out "$root/native_attention_reference_seed1_10000.json"
python -m depth_as_time.native_attention_share evaluate --run "$root/native_attention_seed1" --variant mlp_anchor6 --checkpoint-name checkpoint_step10000.pt --n 256 --reference "$root/native_attention_reference_seed1_10000.json" --out "$root/native_attention_seed1_10000.json"
python -m depth_as_time.bundle_native_attention --step 10000 --out "$root/native_attention_matched_10000.json"
PYTHONPATH=.:depth_as_time python -m depth_as_time.audit_generation_quality --evaluation "$root/native_attention_matched_10000.json" --text-protocol source_clean --out "$root/native_attention_matched_10000_clean_audit.json"
python - "$root" <<'PY'
import json,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);candidate=torch.load(r/'native_attention_seed1/mlp_anchor6/checkpoint_step10000.pt',map_location='cpu',weights_only=False)
for p in [Path('depth_as_time/results/mechanism_audit/share_confirm_seed1/anchor6/checkpoint_step10000.pt'),r/'attention_capacity_seed1/attention_only/checkpoint_step10000.pt']:
 saved=torch.load(p,map_location='cpu',weights_only=False);assert torch.equal(candidate['generator'],saved['generator'])
with (r/'native_attention_training_noise_gate10000.json').open('x') as f:json.dump({'exact_training_noise_state_all_three':True,'step':10000,'seed':1},f,indent=2)
PY

python - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103')
for p,h in json.loads((r/'native_attention_preserved_3k_sha256.json').read_text()).items():
 digest=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for chunk in iter(lambda:stream.read(2**20),b''):digest.update(chunk)
 assert digest.hexdigest()==h,p
with (r/'native_attention_preserved_3k_after_10k.json').open('x') as f:json.dump({'all_original_checkpoints_0_1000_2000_3000_unchanged':True},f)
PY
