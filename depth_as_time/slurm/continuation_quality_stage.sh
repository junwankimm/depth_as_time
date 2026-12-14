#!/usr/bin/env bash
set -euo pipefail
step="$1"
root=depth_as_time/results/continuation_20261103
run=depth_as_time/results/mechanism_audit/share_confirm_seed1
python -m depth_as_time.component_share --variants anchor6,anchor7 --steps "$step" \
    --seed 1 --checkpoint-every 1000 --log-every 1000 --resume --out "$run"
python - "$run" "$step" <<'PY'
import sys, shutil, hashlib, json
from pathlib import Path
import torch
run, step = Path(sys.argv[1]), int(sys.argv[2])
for variant in ('anchor6', 'anchor7'):
    source = run / variant / 'last.pt'
    assert torch.load(source, map_location='cpu', weights_only=False)['step'] == step
    target = source.with_name(f'checkpoint_step{step}.pt')
    if target.exists(): raise FileExistsError(target)
    shutil.copy2(source, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.json').write_text(json.dumps({'step': step, 'sha256': digest}, indent=2))
PY
python depth_as_time/eval_component_share.py --run "$run" --variants anchor6,anchor7 \
    --checkpoint-name "checkpoint_step${step}.pt" --n 1024 --seed 20261117 --quality \
    --out "$root/quality_seed1_${step}.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_${step}.json" \
    --out "$root/quality_seed1_${step}_audit.json"
python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_${step}.json" \
    --text-protocol source_clean --out "$root/quality_seed1_${step}_clean_audit.json"
python -m depth_as_time.summarize_commit_retention --covariates "$root/commit_lm1b_seed20261117.npz" \
    --first "$root/quality_seed1_${step}_anchor6.npz" --second "$root/quality_seed1_${step}_anchor7.npz" \
    --frequency-reference depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz \
    --transition 7 --special-ids 0,100,101,102,103 --out "$root/commit_joint_lm1b_seed1_${step}_n1024.json"
