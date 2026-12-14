#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
from pathlib import Path
import hashlib,json,inspect,flash_attn,torch
r=Path('depth_as_time/results/continuation_20261103')
assert json.loads((r/'spread_deterministic_real_resume_gate.json').read_text())['exact']
assert inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is False
with (r/'spread_default_backend_manifest.json').open('x') as f:
 json.dump({'flash_attention_deterministic_backward':False,'same_default_as_native_and_phase':True,'torch_version':torch.__version__,'flash_attn_version':flash_attn.__version__,
  'interpretation':'Exact restored serialized state and common input noise; default OWT optimization is not bitwise repeatable. Deterministic attention used only in separate checkpoint diagnostic.'},f,indent=2)
for p,h in json.loads((r/'spread_train_sources_v1/source_sha256.json').read_text()).items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.probe_spread_reproducibility --out "$root/spread_reproducibility_total_diagnostic.json"
python -m depth_as_time.spread_share train --teacher FMLM-B-OWT --steps 10000 --seed 0 --checkpoint-every 1000 --log-every 1000 --out "$root/spread_owt_seed0"
python - "$root" <<'PY'
from pathlib import Path
import json,sys,torch
from depth_as_time.refine_component_ema import assert_exact
r=Path(sys.argv[1]);spread=r/'spread_owt_seed0/spread4';phase=r/'phase_owt_seed0/phase4';native=r/'owt_pilot_seed0/anchor4'
a=torch.load(spread/'checkpoint_step0.pt',map_location='cpu',weights_only=False);b=torch.load(phase/'checkpoint_step0.pt',map_location='cpu',weights_only=False)
# Named parameter deduplication sees source4 first atslot1 in spread, slot4 in phase.
canonical={name.replace('backbone.blocks.1.mlp.','backbone.blocks.4.mlp.'):value for name,value in a['trainable'].items()}
assert_exact(canonical,b['trainable']);assert_exact(a['optimizer'],b['optimizer']);assert_exact(a['generator'],b['generator'])
records={}
for step in (3000,10000):
 a=torch.load(spread/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
 b=torch.load(phase/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
 c=torch.load(native/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
 assert a['step']==b['step']==c['step']==step
 assert torch.equal(a['generator'],b['generator']) and torch.equal(a['generator'],c['generator'])
 assert sum(v.numel() for v in a['trainable'].values())==sum(v.numel() for v in b['trainable'].values())==11877888
 records[str(step)]={'same_training_noise_stream_phase_and_native':True,'same_unique_trainable_parameter_count':True}
assert all((spread/f'checkpoint_step{step}.pt').exists() for step in range(0,10001,1000))
with (r/'spread_seed0_training_pair_gate.json').open('x') as f:json.dump({'exact_initialized_logical_source_tensors':True,'exact_fresh_adam_and_generator':True,'immutable_every1000':True,'steps':records},f,indent=2)
PY
