"""Collect a new same-noise FMLM/128-query-FLM trajectory set with the original GPU sampler."""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from depth_as_time import lens


@torch.inference_mode()
def main():
    out=Path(__file__).resolve().parent/'results/referee_development'
    rank=int(os.environ.get('LOCAL_RANK',0))
    world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(rank)
    if world>1:torch.distributed.init_process_group('gloo')
    torch.backends.cuda.matmul.allow_tf32=True
    seed=61453
    for ds,count,batch in [('LM1B',96,8),('OWT',48,2)]:
        tick=time.monotonic()
        student=lens.load_backbone('FMLM-B-'+ds)
        teacher=lens.load_backbone('FLM-B-'+ds)
        lut=lens.TimeLUT(student.vocab_size)
        gen=torch.Generator(device='cuda').manual_seed(seed)
        idx=np.r_[np.arange(0,128,2),127]
        ss=[];tt=[]
        for j in range(0,count,batch):
            z=torch.randn(batch,student.config.model.length,student.vocab_size,device='cuda',generator=gen)
            if (j//batch)%world!=rank:continue
            hidden,c=lens.hidden_states(student,z,0.,1.)
            ids=torch.stack([lens.readout(student,h,c).argmax(-1) for h in hidden],1)
            if not ss:torch.testing.assert_close(ids[:,-1],lens.model_logprobs(student,z,0.,1.).argmax(-1),rtol=0,atol=0)
            path=[]
            def retain(k,tau,physical,x,logp):
                if k in idx:path.append(logp.argmax(-1))
            end=lens.flm_trajectory(teacher,lut,z,128,callback=retain)
            assert torch.equal(path[-1],end)
            ss.append(ids.cpu().numpy().astype(np.int32))
            tt.append(torch.stack(path,1).cpu().numpy().astype(np.int32))
            if (j+batch)%16==0:print(ds,j+batch,flush=True)
        dest=out/f'{ds}_fresh128_{seed}.npz'
        payload=(ss,tt)
        gather=[None]*world if rank==0 else None
        if world>1:torch.distributed.gather_object(payload,gather,dst=0)
        else:gather=[payload]
        if rank!=0:continue
        rows=[gather[j%world][0][j//world] for j in range(count//batch)]
        paths=[gather[j%world][1][j//world] for j in range(count//batch)]
        temp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(temp,s_tokens=np.concatenate(rows),t_tokens=np.concatenate(paths),cross_steps=idx,seed=seed)
        temp.replace(dest)
        (out/f'{ds}_fresh128_metadata.json').write_text(json.dumps({'seed':seed,'samples':count,'batch':batch,
            'workers':world,'seconds':time.monotonic()-tick,'slurm_job':os.environ['SLURM_JOB_ID'],'gpu':torch.cuda.get_device_name()},indent=2)+'\n')

    if world>1:torch.distributed.destroy_process_group()


if __name__=='__main__':main()
