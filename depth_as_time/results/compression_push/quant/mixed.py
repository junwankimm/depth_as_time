"""Test region-specific storage at fixed group size and validate one calibrated choice."""
import json
import numpy as np
import torch
from depth_as_time.packed_fmlm import forward, load_weights, save_weights
from run import OUT, write, digest

SIZE = 16
CAL_SEED = 2026112021
TEST_SEED = 2026112001


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dense = load_weights(OUT/"native6_32bit.safetensors")
    low = {bit:load_weights(OUT/f"native6_{bit}bit.safetensors") for bit in (4,6,8)}
    regions = {"embedding":["vocab_embed.embedding"],"output":["output_layer.linear.weight"],
               "body":[k for k,v in dense.items() if k.startswith("blocks.") and v.ndim == 2]}
    assignments = {"q8":{}}
    for name,keys in regions.items():
        for bit in (4,6):
            assignments[f"{name}{bit}"] = {k:bit for k in keys}
    models = {name:{k:low[rule.get(k,8)][k] for k in dense} for name,rule in assignments.items()}
    def evaluate(n, seed, models):
        gen=torch.Generator().manual_seed(seed)
        ids={k:[] for k in models}
        rows={k:[] for k in models}
        parent=[]
        for _ in range(n):
            noise=torch.randn(1,128,30522,generator=gen)
            ref=forward(dense,noise)
            pred=ref.argmax(-1)
            parent.append(pred.numpy().astype(np.int32))
            for name, weights in models.items():
                got=forward(weights,noise)
                tokens=got.argmax(-1)
                ids[name].append(tokens.numpy().astype(np.int32))
                rows[name].append([(tokens==pred).float().mean().item(),(ref.exp()*(ref-got)).sum(-1).mean().item()])
        return {k:np.asarray(r) for k,r in rows.items()},{k:np.concatenate(t) for k,t in ids.items()},np.concatenate(parent)
    rows,_,_=evaluate(SIZE,CAL_SEED,models)
    cal={k:{"agreement":v[:,0].mean().item(),"kl":v[:,1].mean().item(),
            "bytes_saved_payload":sum(dense[key].numel()*(8-bit)//8 for key,bit in assignments[k].items())} for k,v in rows.items()}
    # Choose the smallest option that loses <=2.5 pp of mean calibration top-1
    # relative to uniform Q8. Selection only uses the disjoint calibration seed.
    allowed=[k for k in cal if k!="q8" and cal[k]["agreement"]>=cal["q8"]["agreement"]-.025]
    best=max(allowed,key=lambda k:(cal[k]["bytes_saved_payload"],cal[k]["agreement"])) if allowed else "q8"
    report={"rule":"Largest byte saving with <=2.5pp mean top1 loss vs Q8 on 16 separate calibration sequences.",
            "calibration_seed":CAL_SEED,"calibration_size":SIZE,"calibration":cal,"selected":best,"test_seed":TEST_SEED}
    write(OUT/"mixed_calibration.json",report)
    print(json.dumps(report),flush=True)
    if best=="q8":
        return
    path=OUT/f"native6_q8_{best}.safetensors"
    if not path.exists():
        save_weights(dense,path,8,bit_overrides=assignments[best])
    loaded=load_weights(path)
    for k,v in models[best].items():
        if not torch.equal(v,loaded[k]):
            raise ValueError(k+" differs after mixed packing")
    test,ids,parent=evaluate(128,TEST_SEED,{best:loaded})
    with np.load(OUT/"tokens_n128.npz") as common:
        np.testing.assert_array_equal(parent,common["b32"])
    np.savez_compressed(OUT/"mixed_tokens.npz",b32=parent,**ids)
    np.savez_compressed(OUT/"mixed_paired.npz",**test)
    ix=np.random.default_rng(TEST_SEED+1).integers(0,128,(3000,128))
    def interval(values):
        return {"mean":float(values.mean()),"sequence_bootstrap_ci95":np.quantile(values[ix].mean(1),[.025,.975]).tolist()}
    report.update(path=str(path),sha256=digest(path),artifact_bytes=path.stat().st_size,
                  test_n=128,agreement=interval(test[best][:,0]),kl=interval(test[best][:,1]))
    write(OUT/"mixed_evaluation.json",report)
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    main()
