from pathlib import Path
"""Direct teacher-to-student FFN narrowing at the same ~85M parameter budget as native6."""
import numpy as np
import torch
from depth_as_time import packed_fmlm as e
from depth_as_time.confirm_width_cpu import original
from depth_as_time.recompress_width_cpu import fit,CKPT,TEACHER,ROOT
from depth_as_time.loop_quality import write,digest

@torch.inference_mode()
def main():
    import argparse
    from safetensors.torch import load_file
    parser=argparse.ArgumentParser()
    parser.add_argument("--owt",action="store_true")
    owt=parser.parse_args().owt
    torch.set_num_threads(3)
    if owt:
        teacher=load_file(str(TEACHER.parent.parent/'FMLM-B-OWT/model.safetensors'))
        states=Path('depth_as_time/results/continuation_20261103/native_attention_owt_seed1/mlp_anchor4')
        trainable=torch.load(states/'checkpoint_step0.pt',map_location='cpu',mmap=True,weights_only=False)['trainable']
        teacher.update({k.removeprefix('backbone.'):v for k,v in trainable.items() if k.endswith('adaLN_modulation.value')})
    else:
        parent=e.parent_weights(CKPT,TEACHER)
        teacher=original(parent)
    sample_shape=(1,1024 if owt else 128,teacher['vocab_embed.embedding'].shape[0])
    ncal=4 if owt else 32
    ntest=12 if owt else 64
    artifact='native_budget_owt' if owt else 'native_budget' 
    slots=list(range(12))
    cal=[[] for _ in slots]
    def observe(i,inputs,activated):
        cal[i].append(activated.reshape(-1,3072).float())
    rng=torch.Generator().manual_seed(60301)
    for _ in range(ncal):
        e.forward(teacher,torch.randn(*sample_shape,generator=rng),mlp_slots=slots,mlp_observer=observe)
    # 5 units at the first slot pay for 10 extra output biases, saving 5 parameters net.
    # The second allocation protects the known transition, borrowing only from neighbor7.
    configs={'uniform':[507]+[512]*11,'protect6':[507]+[512]*5+[768,256]+[512]*4,
             'protect7':[507]+[512]*5+[256,768]+[512]*4}
    if owt:
        configs={'uniform':[507]+[512]*11,'protect4':[507]+[512]*3+[768,256]+[512]*6,
                 'protect5':[507]+[512]*3+[256,768]+[512]*6}
    arms={name:dict(teacher) for name in configs}
    for i in slots:
        x=torch.cat(cal[i]);cal[i].clear()
        for width in {v[i] for v in configs.values()}:
            smaller=fit(x,teacher,i,width)
            for name,widths in configs.items():
                if widths[i]==width: arms[name].update(smaller)
    # Discard teacher-only unfurled modulation parameters in deployment accounting.
    needed=[k for k in arms['uniform'] if k!='rotary_emb.inv_freq' and not
            (k.startswith('blocks.') and 'adaLN_modulation' in k and not k.endswith('.value'))]
    count=sum(arms['uniform'][k].numel() for k in needed)
    assert count==(110651986+4722432 if owt else 85040186)-5,count
    if not owt: arms['native6_100k']=parent
    rows={k:[] for k in arms}
    ids={k:[] for k in [*arms,'teacher']}
    for seed in (60302,60303):
        rng.manual_seed(seed)
        for _ in range(ntest):
            z=torch.randn(*sample_shape,generator=rng)
            ref=e.forward(teacher,z,mlp_slots=slots);truth=ref.argmax(-1)
            ids['teacher'].append(truth.numpy())
            for name,w in arms.items():
                pred=e.forward(w,z,mlp_slots=None if name=='native6_100k' else slots)
                tokens=pred.argmax(-1)
                ids[name].append(tokens.numpy())
                rows[name].append([float((truth==tokens).float().mean()),float((ref.exp()*(ref-pred)).sum(-1).mean())])
        print(seed,{k:np.mean(v[-ntest:],axis=0).round(4).tolist() for k,v in rows.items()},flush=True)
    write(ROOT/f'{artifact}.json',dict(widths=configs,parameters=count,calibration=ncal,seed_cal=60301,seeds=[60302,60303],
          per_sequence=rows,metrics=['original1 agreement','KL(original1||candidate)'],source=digest(__file__)))
    np.savez_compressed(ROOT/f'{artifact}_tokens.npz',**{k:np.concatenate(v) for k,v in ids.items()})
if __name__=='__main__':
    main()
