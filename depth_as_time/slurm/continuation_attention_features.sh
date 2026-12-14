#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
python - "$root" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);features=root/'attention_capacity_features/features';real=root/'attention_capacity_real_reference'
features.mkdir(parents=True,exist_ok=False);real.mkdir(exist_ok=False)
for row in json.loads((root/'feature_distribution_seed20261117/summary.json').read_text())['feature_caches'].values():
    source=Path(row['path']);os.link(source,features/source.name)
os.link(root/'real_reference_mmd/reference_features.npz',real/'reference_features.npz')
PY
python -m depth_as_time.probe_generation_distribution \
 --evaluations "$root/attention_capacity_seed1_3000.json" "$root/attention_capacity_seed1_10000.json" "$root/attention_capacity_seed1_30000.json" \
 --calibration depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_3000.json \
 --out "$root/attention_capacity_features" --bootstrap 1000
python -m depth_as_time.probe_real_reference \
 --reference "$root/lm1b_real_reference/reference_tokens.npz" \
 --preservation "$root/attention_capacity_features/summary.json" \
 --out "$root/attention_capacity_real_reference"
