#!/usr/bin/env bash
set -euo pipefail
step="$1"
root=depth_as_time/results/continuation_20261103
python - "$root" "$step" <<'PY'
import json, os, sys
from pathlib import Path
root, step = Path(sys.argv[1]), int(sys.argv[2])
features = root / f'native_{step}_features' / 'features'
real = root / f'native_{step}_real_reference'
features.mkdir(parents=True, exist_ok=False)
real.mkdir(exist_ok=False)
old = json.loads((root/'feature_distribution_seed20261117/summary.json').read_text())
for record in old['feature_caches'].values():
    source = Path(record['path'])
    os.link(source, features/source.name)
os.link(root/'real_reference_mmd/reference_features.npz', real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution \
    --evaluations "$root/quality_seed1_${step}.json" \
    --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json \
    --out "$root/native_${step}_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference \
    --reference "$root/lm1b_real_reference/reference_tokens.npz" \
    --preservation "$root/native_${step}_features/summary.json" \
    --out "$root/native_${step}_real_reference"
