#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');assert json.loads((r/'native_attention_continuation_smoke_gate.json').read_text())['exact_original_vs_storage_only_driver']
for p,h in json.loads((r/'native_attention_60k_sources_v1/source_sha256.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
python -m depth_as_time.continue_native_attention_60k --run "$root/native_attention_seed1" --steps 60000
python - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('depth_as_time/results/continuation_20261103');directory=r/'native_attention_seed1/mlp_anchor6'
for p,h in json.loads((r/'native_attention_preserved_30k_sha256.json').read_text()).items():
 digest=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):digest.update(chunk)
 assert digest.hexdigest()==h,p
for step in range(31000,60001,1000):assert (directory/f'checkpoint_step{step}.pt').exists()==(step%10000==0)
with (r/'native_attention_preserved_30k_after_60k.json').open('x') as f:json.dump({'all_original_0_to_30000_checkpoints_unchanged':True,'archive_steps_new':[40000,50000,60000],'atomic_last_every':1000},f,indent=2)
PY
