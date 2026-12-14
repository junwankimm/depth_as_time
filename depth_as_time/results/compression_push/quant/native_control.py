"""Equal-byte baselines: quantize the original native 12-MLP task directly."""
import numpy as np
import torch
from safetensors.torch import load_file
from depth_as_time.packed_fmlm import _condition, _linear, forward, load_weights, pack_codes, save_weights, unpack_codes
from run import OUT, TEACHER, digest, write


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    codes=torch.randint(0,32,(4096,),generator=torch.Generator().manual_seed(311),dtype=torch.uint8)
    torch.testing.assert_close(unpack_codes(pack_codes(codes,5),5),codes)
    w=load_file(TEACHER)
    cond=_condition(w,torch.empty(1))
    with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            prefix=f"blocks.{i}.adaLN_modulation"
            w[prefix+".value"]=_linear(w,prefix,cond)[0].float()
            del w[prefix+".weight"],w[prefix+".bias"]
    result={"scope":"Same 128 fresh CPU Gaussian inputs, original native folded LM1B at task 0->1, group64 round-to-nearest, same FP32 vectors/FP16 scales and eager CPU BF16 reference.",
            "seed":2026112001,"n":128,"teacher_source_sha256":digest(TEACHER),
            "folded_parameters":sum(t.numel() for k,t in w.items() if k!="rotary_emb.inv_freq"),"models":{}}
    models={}
    for bits in (4,5,6):
        name=f"native_q{bits}"
        p=OUT/f"{name}.safetensors"
        if not p.exists():
            save_weights(w,p,bits)
        models[name]=load_weights(p)
        result["models"][name]={"artifact_bytes":p.stat().st_size,"sha256":digest(p)}
    for bits in (6,8,32):
        name=f"shared_q{bits}"
        p=OUT/f"native6_{bits}bit.safetensors"
        models[name]=load_weights(p)
        result["models"][name]={"artifact_bytes":p.stat().st_size,"sha256":digest(p)}
    rows={k:[] for k in models}
    ids={k:[] for k in models}
    refs=[]
    gen=torch.Generator().manual_seed(result["seed"])
    for j in range(result["n"]):
        z=torch.randn(1,128,30522,generator=gen)
        target=forward(w,z)
        y=target.argmax(-1)
        refs.append(y.numpy().astype(np.int32))
        for name,m in models.items():
            out=forward(m,z)
            pred=out.argmax(-1)
            rows[name].append([(pred==y).float().mean().item(),(target.exp()*(target-out)).sum(-1).mean().item()])
            ids[name].append(pred.numpy().astype(np.int32))
        if (j+1)%16==0:
            print(j+1,flush=True)
        if (j+1) in (64,128):
            half=slice(j+1-64,j+1)
            np.savez_compressed(OUT/f"native_score_{j+1}.npz",teacher=np.concatenate(refs[half]),
                    **{k:np.concatenate(v[half]) for k,v in ids.items() if k.startswith("native")})
    np.testing.assert_array_equal(np.concatenate(refs),np.load(OUT/"teacher_n128.npy"))
    with np.load(OUT/"tokens_n128.npz") as old:
        for bits in (6,8,32):
            np.testing.assert_array_equal(old[f"b{bits}"],np.concatenate(ids[f"shared_q{bits}"]))
    np.savez_compressed(OUT/"native_control_paired.npz",**{k:np.asarray(v) for k,v in rows.items()})
    ix=np.random.default_rng(20261117).integers(0,128,(3000,128))
    def report(v):
        return {"mean":float(v.mean()),"sequence_bootstrap_ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
    for name,r in rows.items():
        result["models"][name].update(teacher_agreement=report(np.array(r)[:,0]),teacher_kl=report(np.array(r)[:,1]))
    for native,shared in ((4,6),(5,8),(4,8),(6,8)):
        diff=np.subtract(rows[f"native_q{native}"],rows[f"shared_q{shared}"])
        result[f"native_q{native}_minus_shared_q{shared}"]={"teacher_agreement":report(diff[:,0]),"teacher_kl":report(diff[:,1])}
    write(OUT/"native_control.json",result)
    print(result,flush=True)

if __name__=="__main__":
    main()
