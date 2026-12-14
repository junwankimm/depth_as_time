#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
run="$root/attention_capacity_seed1"
python -m depth_as_time.component_share --variants attention_only --steps 3000 --seed 1 \
    --checkpoint-every 500 --log-every 500 --out "$run"
python - "$run" <<'PY'
import sys, shutil, json, hashlib
from pathlib import Path
import torch
source=Path(sys.argv[1])/'attention_only/last.pt'
assert torch.load(source,map_location='cpu',weights_only=False)['step']==3000
target=source.with_name('checkpoint_step3000.pt')
if target.exists(): raise FileExistsError(target)
shutil.copy2(source,target)
target.with_suffix('.json').write_text(json.dumps({'step':3000,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},indent=2))
PY
python depth_as_time/eval_component_share.py --run "$run" --variants attention_only \
    --checkpoint-name checkpoint_step3000.pt --n 1024 --seed 20261117 --quality \
    --out "$root/attention_capacity_seed1_3000.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/attention_capacity_seed1_3000.json" \
    --out "$root/attention_capacity_seed1_3000_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/attention_capacity_seed1_3000.json" \
    --text-protocol source_clean --out "$root/attention_capacity_seed1_3000_clean_audit.json"
