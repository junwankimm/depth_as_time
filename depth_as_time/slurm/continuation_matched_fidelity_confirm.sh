#!/usr/bin/env bash
set -euo pipefail
root=depth_as_time/results/continuation_20261103
out="$root/matched_fidelity_confirm_seed20261219"
test ! -e "$out"
mkdir -p "$out"
python - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1])
files=[Path('depth_as_time')/x for x in ['component_share.py','eval_component_share.py','probe_fidelity_commit.py','summarize_commit_retention.py','lens.py']]
files.append(Path('depth_as_time/slurm/continuation_matched_fidelity_confirm.sh'))
checkpoints=[Path('depth_as_time/results/mechanism_audit/share_confirm_seed1')/v/f'checkpoint_step{s}.pt' for v,s in [('anchor6',10000),('anchor7',60000)]]
checkpoints += [Path('depth_as_time/results/continuation_20261103/owt_pilot_seed0')/v/f'checkpoint_step{s}.pt' for v,s in [('anchor4',3000),('anchor5',10000)]]
(out/'source_manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files,*checkpoints]},indent=2))
PY
lm=depth_as_time/results/mechanism_audit/share_confirm_seed1
python depth_as_time/eval_component_share.py --run "$lm" --variants anchor6 --checkpoint-name checkpoint_step10000.pt \
    --n 1024 --batch-size 8 --seed 20261219 --out "$out/lm1b_first.json"
python depth_as_time/eval_component_share.py --run "$lm" --variants anchor7 --checkpoint-name checkpoint_step60000.pt \
    --n 1024 --batch-size 8 --seed 20261219 --out "$out/lm1b_second.json"
python depth_as_time/probe_fidelity_commit.py --teacher FMLM-B-LM1B --n 1024 --batch-size 8 --seed 20261219 \
    --reference "$out/lm1b_first_anchor6.npz" --out "$out/lm1b_covariates.npz"
python -m depth_as_time.summarize_commit_retention --covariates "$out/lm1b_covariates.npz" \
    --first "$out/lm1b_first_anchor6.npz" --second "$out/lm1b_second_anchor7.npz" \
    --frequency-reference depth_as_time/results/mechanism_audit/share_pilot_seed0/all/initial.npz \
    --transition 7 --special-ids 0,100,101,102,103 --out "$out/lm1b_retention.json"
owt="$root/owt_pilot_seed0"
python depth_as_time/eval_component_share.py --run "$owt" --variants anchor4 --checkpoint-name checkpoint_step3000.pt \
    --n 256 --batch-size 2 --seed 20261219 --out "$out/owt_first.json"
python depth_as_time/eval_component_share.py --run "$owt" --variants anchor5 --checkpoint-name checkpoint_step10000.pt \
    --n 256 --batch-size 2 --seed 20261219 --out "$out/owt_second.json"
python depth_as_time/probe_fidelity_commit.py --teacher FMLM-B-OWT --n 256 --batch-size 2 --seed 20261219 \
    --reference "$out/owt_first_anchor4.npz" --out "$out/owt_covariates.npz"
python -m depth_as_time.summarize_commit_retention --covariates "$out/owt_covariates.npz" \
    --first "$out/owt_first_anchor4.npz" --second "$out/owt_second_anchor5.npz" \
    --frequency-reference "$root/owt_pilot_seed0/anchor3/initial.npz" \
    --transition 5 --special-ids 50256 --out "$out/owt_retention.json"
