#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');assert json.loads((r/'native_attention_continuation_smoke_gate.json').read_text())['exact_original_vs_storage_only_driver']
for p,h in json.loads((r/'native_attention_continuation_sources_v1/source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.continue_native_attention --run "$root/native_attention_seed1" --steps 30000
python - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');directory=r/'native_attention_seed1/mlp_anchor6'
for p,h in json.loads((r/'native_attention_preserved_10k_sha256.json').read_text()).items():
 digest=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):digest.update(chunk)
 assert digest.hexdigest()==h,p
for step in range(11000,30001,1000):assert (directory/f'checkpoint_step{step}.pt').exists()==(step%5000==0)
with (r/'native_attention_preserved_10k_after_30k.json').open('x') as f:json.dump({'all_original_0_to_10000_checkpoints_unchanged':True,'archive_steps_new':[15000,20000,25000,30000],'atomic_last_every':1000},f,indent=2)
PY
