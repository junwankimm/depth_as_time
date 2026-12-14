#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json,inspect,flash_attn
r=Path('depth_as_time/results/continuation_20261103')
gate=json.loads((r/'owt_allocation_smoke_gate.json').read_text())
assert all(v['exact_8_vs_3_plus_5'] for v in gate['resume'].values())
assert inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is False
for p,h in json.loads((r/'owt_allocation_full_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.native_attention_owt train --teacher FMLM-B-OWT --steps 3000 --seed 1 --checkpoint-every 1000 --log-every 1000 --out "$root/native_attention_owt_seed1"
python -m depth_as_time.component_share --teacher FMLM-B-OWT --variants attention_only --donor 3 --seed 1 --steps 3000 --batch-size 2 --eval-batch-size 2 --eval-n 64 --lr 1e-4 --lam 1 --hidden-weight 1 --checkpoint-every 500 --log-every 1000 --out "$root/attention_capacity_owt_seed1"
python - "$root" <<'PY'
from pathlib import Path
import hashlib,json,math,os,sys,torch
r=Path(sys.argv[1]);directory=r/'attention_capacity_owt_seed1/attention_only';os.link(directory/'last.pt',directory/'checkpoint_step3000.pt')
paths={'native_attention':r/'native_attention_owt_seed1/mlp_anchor4/checkpoint_step3000.pt','attention_only':directory/'checkpoint_step3000.pt','anchor4':r/'owt_native_seed1/anchor4/checkpoint_step3000.pt'}
states={k:torch.load(p,map_location='cpu',weights_only=False) for k,p in paths.items()};reference=states['anchor4']['generator'];counts={}
for k,state in states.items():
 assert state['step']==3000 and state['metadata']['seed']==1
 assert torch.equal(state['generator'],reference)
 assert all(math.isfinite(row[field]) for row in state['curve'] for field in ('loss','hidden','kl','grad_norm'))
 counts[k]=sum(p.numel() for p in state['trainable'].values())
assert counts=={'native_attention':37830144,'attention_only':59102208,'anchor4':11877888}
with (r/'owt_allocation_training_gate.json').open('x') as f:json.dump({'all_step3000_seed1':True,'same_training_generator':True,'finite_all_loss_and_gradient_records':True,'unique_trainable_counts':counts,
 'checkpoint_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},'default_flash_attention_backward':True,'optimization_bitwise_repeatability_claimed':False},f,indent=2)
PY
python -m depth_as_time.native_attention_owt evaluate --run "$root/native_attention_owt_seed1" --variant mlp_anchor4 --checkpoint-name checkpoint_step3000.pt --n 256 --reference "$root/owt_native_seed1_3000.json" --out "$root/native_attention_owt_seed1_3000.json"
python -m depth_as_time.eval_component_share --run "$root/attention_capacity_owt_seed1" --variants attention_only --checkpoint-name checkpoint_step3000.pt --n 256 --batch-size 2 --seed 20261117 --out "$root/attention_capacity_owt_seed1_3000.json"
python -m depth_as_time.bundle_owt_allocation
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_allocation_seed1_3000.json" --out "$root/owt_allocation_seed1_3000_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/owt_allocation_seed1_3000.json" --text-protocol source_clean --out "$root/owt_allocation_seed1_3000_clean_audit.json"
