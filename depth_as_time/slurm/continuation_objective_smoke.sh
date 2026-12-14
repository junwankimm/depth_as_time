#!/usr/bin/env bash
set -euo pipefail
python -m unittest depth_as_time.tests.test_component_objective \
    depth_as_time.tests.test_component_share depth_as_time.tests.test_eval_component_share -q
root=depth_as_time/results/continuation_20261103
base=depth_as_time/results/mechanism_audit/share_confirm_seed1
python -m depth_as_time.fork_component_objective --source "$base" --variants anchor6 \
    --out "$root/kl_only_smoke"
python -m depth_as_time.component_share --variants anchor6 --steps 30010 --seed 1 \
    --hidden-weight 0 --checkpoint-every 10 --log-every 5 --resume --out "$root/kl_only_smoke"
python -m depth_as_time.fork_component_objective --source "$base" \
    --out "$root/kl_only_refine_seed1"
python - "$base" "$root/kl_only_refine_seed1" <<'PY'
from pathlib import Path
import sys
import torch
base, fork = map(Path, sys.argv[1:])
def exact(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: exact(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): exact(x, y)
    else:
        assert a == b
for variant in ('anchor6', 'anchor7'):
    a = torch.load(base/variant/'checkpoint_step30000.pt', map_location='cpu', weights_only=False)
    b = torch.load(fork/variant/'last.pt', map_location='cpu', weights_only=False)
    for key in ('trainable', 'optimizer', 'generator', 'step', 'curve'): exact(a[key], b[key])
    assert a['metadata'].get('hidden_weight', 1.) == 1.
    assert b['metadata']['hidden_weight'] == 0.
print('Full objective fork: trainable tensors, Adam, RNG, step and history exact for both anchors')
PY
