"""Compare actual PSD interrupted/resumed versus uninterrupted online states."""
import argparse
import json
from pathlib import Path
import torch


def compare(a,b,path='root'):
    if torch.is_tensor(a):
        if not torch.equal(a,b):
            maximum=(a.double()-b.double()).abs().max().item()
            raise ValueError(f'Nonidentical resumed tensor {path}: max difference {maximum}')
    elif isinstance(a,dict):
        if a.keys()!=b.keys():raise ValueError(f'Keys differ at {path}')
        for k in a:compare(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError(f'Lengths differ at {path}')
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'.'+str(i))
    elif a!=b:raise ValueError(f'Value differs at {path}: {a} versus {b}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',type=Path,required=True);p.add_argument('--full',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);args=p.parse_args()
    tag='raw_joint_sigma0.25_s0'
    checkpoints=[]
    for root in [args.split,args.full]:
        states=root/'states'/tag;pointer=json.loads((states/'latest.json').read_text())
        checkpoints.append(torch.load(states/pointer['file'],map_location='cpu',weights_only=True))
    for key in ['model','ema','optimizer','scheduler','torch_cpu_rng','torch_cuda_rng','smooth_rng','step']:
        compare(checkpoints[0][key],checkpoints[1][key],key)
    initial=torch.load(args.full/'states'/tag/'step_000000.pt',map_location='cpu',weights_only=True)
    parent=torch.load(args.parent/(tag+'_fmlm.pt'),map_location='cpu',weights_only=True)
    compare(initial['model'],parent,'parent warmstart')
    if initial['optimizer']['state']:raise ValueError('Fork Adam was not fresh')
    compare(initial['ema'],initial['model'],'new EMA')
    result={'actual_psd_resume_bitwise_identical':True,'online_ema_adam_scheduler_cpu_cuda_smoothing_rng_checked':True,
            'parent_ema_weights_exact':True,'fresh_adam_and_ema_verified':True}
    with (args.split/'resume_smoke_gate.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
