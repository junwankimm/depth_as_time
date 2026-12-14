"""Check actual recorded initial states of the paired quality fork."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from check_psd_fork_smoke import compare


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);args=p.parse_args()
    states=[]
    for coupling in ['joint','product']:
        tag=f'raw_{coupling}_sigma0.25_s0'
        state=torch.load(args.run/'states'/tag/'step_000000.pt',map_location='cpu',weights_only=True)
        parent=torch.load(args.parent/(tag+'_fmlm.pt'),map_location='cpu',weights_only=True)
        compare(state['model'],parent,coupling+' parent EMA');compare(state['model'],state['ema'],coupling+' EMA reset')
        if state['optimizer']['state']:raise ValueError('Nonfresh initial Adam')
        states.append(state)
    for key in ['torch_cpu_rng','torch_cuda_rng','smooth_rng']:compare(states[0][key],states[1][key],key)
    result={'actual_initial_noise_states_identical':True,'both_parent_ema_warmstarts_exact':True,
            'both_adam_and_ema_resets_verified':True,'seed':20261207,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (args.run/'paired_initial_state_gate.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
