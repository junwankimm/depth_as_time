"""Test the all-invocation balanced width on disjoint inputs with identical control generations."""
import json
import numpy as np
import torch
from depth_as_time import packed_fmlm as engine
from depth_as_time.recompress_width_cpu import ROOT,CKPT,TEACHER
from depth_as_time.confirm_width_cpu import original
from depth_as_time.loop_quality import write,digest

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    with np.load(ROOT/'confirm_tokens.npz') as f:
        refs={k:f[k] for k in ['teacher','parent','wide_10k']}
    parent=engine.parent_weights(CKPT,TEACHER)
    src=ROOT/'cal128_common1536_exception1536.pt'
    state={**parent,**torch.load(src,map_location='cpu',weights_only=True)}
    file=ROOT/'balanced_f32.safetensors'
    engine.save_weights(state,file,32)
    reloaded=engine.load_weights(file)
    assert all(torch.equal(state[k],reloaded[k]) for k in state)
    teacher=original(parent)
    rng=torch.Generator().manual_seed(60214)
    rows=[];ids=[]
    for i in range(128):
        z=torch.randn(1,128,30522,generator=rng)
        ref=engine.forward(teacher,z,mlp_slots=list(range(12)))
        truth=ref.argmax(-1).numpy()
        np.testing.assert_array_equal(truth[0],refs['teacher'][i])
        out=engine.forward(reloaded,z);tokens=out.argmax(-1).numpy()
        rows.append([float(np.mean(tokens==truth)),float((ref.exp()*(ref-out)).sum(-1).mean()),float(np.mean(tokens==refs['parent'][i]))])
        ids.append(tokens)
    np.savez_compressed(ROOT/'balanced_tokens.npz',balanced=np.concatenate(ids),**refs)
    write(ROOT/'balanced.json',dict(n=128,seed=60214,params=sum(v.numel() for k,v in state.items() if k!='rotary_emb.inv_freq'),
        file_bytes=file.stat().st_size,sha256=digest(file),calibration_input=128,delta_sha256=digest(src),metrics=['teacher agreement','teacher KL','parent agreement'],per_sequence=rows))
    print(np.mean(rows,axis=0),flush=True)
if __name__=='__main__':
    main()
