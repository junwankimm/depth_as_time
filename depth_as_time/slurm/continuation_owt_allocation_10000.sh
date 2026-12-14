#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json,inspect,flash_attn
r=Path('depth_as_time/results/continuation_20261103')
for name in ('owt_allocation_full_sources_v1','owt_allocation_10000_sources_v1'):
 for p,h in json.loads((r/name/'source_sha256.json').read_text()).items():
  assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is False
PY
python -m depth_as_time.continue_owt_allocation --run "$root/native_attention_owt_seed1" --variant mlp_anchor4
python -m depth_as_time.continue_owt_allocation --run "$root/attention_capacity_owt_seed1" --variant attention_only
python - "$root" <<'PY'
from pathlib import Path
import hashlib,json,math,sys,torch
r=Path(sys.argv[1]);paths={'native_attention':r/'native_attention_owt_seed1/mlp_anchor4/checkpoint_step10000.pt','attention_only':r/'attention_capacity_owt_seed1/attention_only/checkpoint_step10000.pt','anchor4':r/'owt_native_seed1/anchor4/checkpoint_step10000.pt'}
states={k:torch.load(p,map_location='cpu',weights_only=False) for k,p in paths.items()};reference=states['anchor4']['generator'];counts={}
for k,state in states.items():
 assert state['step']==10000 and state['metadata']['seed']==1
 assert torch.equal(state['generator'],reference)
 assert all(math.isfinite(row[field]) for row in state['curve'] for field in ('loss','hidden','kl','grad_norm'))
 counts[k]=sum(p.numel() for p in state['trainable'].values())
assert counts=={'native_attention':37830144,'attention_only':59102208,'anchor4':11877888}
with (r/'owt_allocation_training_gate10000.json').open('x') as f:json.dump({'all_step10000_seed1':True,'same_training_generator':True,'finite_all_loss_and_gradient_records':True,'unique_trainable_counts':counts,
 'checkpoint_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},'default_flash_attention_backward':True,'optimization_bitwise_repeatability_claimed':False},f,indent=2)
PY
python -m depth_as_time.native_attention_owt evaluate --run "$root/native_attention_owt_seed1" --variant mlp_anchor4 --checkpoint-name checkpoint_step10000.pt --n 256 --reference "$root/owt_native_seed1_10000.json" --out "$root/native_attention_owt_seed1_10000.json"
python -m depth_as_time.eval_component_share --run "$root/attention_capacity_owt_seed1" --variants attention_only --checkpoint-name checkpoint_step10000.pt --n 256 --batch-size 2 --seed 20261117 --out "$root/attention_capacity_owt_seed1_10000.json"
python -m depth_as_time.bundle_owt_allocation_10000
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_allocation_seed1_10000.json" --out "$root/owt_allocation_seed1_10000_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_allocation_seed1_10000.json" --text-protocol source_clean --out "$root/owt_allocation_seed1_10000_clean_audit.json"
