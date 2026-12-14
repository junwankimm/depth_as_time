#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
run=depth_as_time/results/mechanism_audit/share_confirm_seed1
# Exact Adam/noise-generator resume. If interrupted during the second stage,
# resume component_share directly at100000, then run the remaining evaluation.
for updates in 60000 100000; do
    python -m depth_as_time.component_share --variants anchor6,anchor7 --steps "$updates" \
        --seed 1 --checkpoint-every 1000 --log-every 5000 --resume --out "$run"
    python - "$run" "$updates" <<'PY'
import sys, shutil
from pathlib import Path
import torch
run, step = Path(sys.argv[1]), int(sys.argv[2])
for variant in ('anchor6', 'anchor7'):
    source = run / variant / 'last.pt'
    assert torch.load(source, map_location='cpu', weights_only=False)['step'] == step
    target = source.with_name(f'checkpoint_step{step}.pt')
    if target.exists():
        raise FileExistsError(target)
    shutil.copy2(source, target)
PY
    python depth_as_time/eval_component_share.py --run "$run" --variants anchor6,anchor7 \
        --checkpoint-name "checkpoint_step${updates}.pt" --n 1024 --seed 20261117 --quality \
        --out "$root/quality_seed1_${updates}.json"
    python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_${updates}.json" \
        --out "$root/quality_seed1_${updates}_audit.json"
    python depth_as_time/audit_generation_quality.py --evaluation "$root/quality_seed1_${updates}.json" \
        --text-protocol source_clean --out "$root/quality_seed1_${updates}_clean_audit.json"
done
