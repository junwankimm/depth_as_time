#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
run="$root/attention_capacity_seed1"
for step in 10000 30000; do
    python -m depth_as_time.component_share --variants attention_only --steps "$step" --seed 1 \
        --checkpoint-every 1000 --log-every 2000 --resume --out "$run"
    python - "$run" "$step" <<'PY'
import sys, shutil, json, hashlib
from pathlib import Path
import torch
source=Path(sys.argv[1])/'attention_only/last.pt'; step=int(sys.argv[2])
assert torch.load(source,map_location='cpu',weights_only=False)['step']==step
target=source.with_name(f'checkpoint_step{step}.pt')
if target.exists(): raise FileExistsError(target)
shutil.copy2(source,target)
target.with_suffix('.json').write_text(json.dumps({'step':step,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},indent=2))
PY
    python depth_as_time/eval_component_share.py --run "$run" --variants attention_only \
        --checkpoint-name "checkpoint_step${step}.pt" --n 1024 --seed 20261117 --quality \
        --out "$root/attention_capacity_seed1_${step}.json"
    python depth_as_time/audit_generation_quality.py --evaluation "$root/attention_capacity_seed1_${step}.json" \
        --out "$root/attention_capacity_seed1_${step}_audit.json"
    python depth_as_time/audit_generation_quality.py --evaluation "$root/attention_capacity_seed1_${step}.json" \
        --text-protocol source_clean --out "$root/attention_capacity_seed1_${step}_clean_audit.json"
done
