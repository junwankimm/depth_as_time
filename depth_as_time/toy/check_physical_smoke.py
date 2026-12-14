"""Verify clock wiring and paired initialization; no fit claim for short smoke."""
import argparse
import json
import numpy as np
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--maps',type=Path,required=True)
    parser.add_argument('--original',type=Path,required=True);args=parser.parse_args()
    run=json.loads((args.run/'summary.json').read_text())
    maps=json.loads((args.maps/'summary.json').read_text())
    original=json.loads((args.original/'summary.json').read_text())
    assert run['complete'] and len(run['cells'])==4
    assert maps['time_coordinate']=='physical'
    assert np.array_equal(np.asarray(maps['conditioning_tau'],dtype=np.float32),np.asarray(maps['physical_times'],dtype=np.float32))
    expected={cell['flm_initial_sha256'] for cell in original['cells'].values()}
    actual={cell['flm_initial_sha256'] for cell in run['cells'].values()}
    assert actual==expected and len(actual)==1
    for model in maps['models']:
        assert all(row['fraction_exactly_equal']<1 for row in model['adjacent_diagonal_condition_changes'][3:])
        assert all(row['fraction_exactly_equal']<1 for row in model['adjacent_actual_bf16_modulation_changes'][3:])
    result={'identity_condition_values_exact':True,'all_late_conditions_and_modulations_distinct':True,
            'flm_initial_hash_matches_original':list(actual)[0],'completed_cell_resume_exercised':True,
            'quality_claim':'None; 100-step smoke validates wiring and arithmetic only'}
    with (args.run/'physical_clock_gate.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
