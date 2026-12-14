"""Choose between two Q4 grouping layouts per native MLP on disjoint native inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from depth_as_time import packed_fmlm as engine
from depth_as_time.loop_quality import write, digest
from depth_as_time.precision_all_layers import roundtrip


@torch.inference_mode()
def evaluate(dataset):
    root = Path("depth_as_time/results/compression_push/precision_transfer") / dataset
    source = Path("/ddn/scratch/nyu/awg4562/models/flm") / f"FMLM-B-{dataset}" / "model.safetensors"
    w = load_file(str(source))
    c = engine._condition(w,torch.empty(1))
    native_q4 = engine.load_weights(root/"uniform.safetensors")
    with torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            prefix=f"blocks.{i}.adaLN_modulation"
            w[prefix+".value"]=engine._linear(w,prefix,c)[0].float()
            del w[prefix+".weight"],w[prefix+".bias"]
    assert w.keys()==native_q4.keys()
    row, col = {}, {}
    raw = {}
    for i in range(12):
        p = f"blocks.{i}.mlp."
        for j in (0,2):
            k = p+str(j)+".weight"
            row[k] = native_q4[k]
            col[k] = roundtrip(w[k].T,4).T.contiguous()
            assert torch.equal(roundtrip(w[k],4),row[k])
        down = w[p+"2.weight"]
        in_energy=down.square().sum(0)
        out_energy=down.square().sum(1)
        k = p+"2.weight"
        raw[i] = {
            "down_shape":list(down.shape),
            "down_top1pct_input_channels_energy_fraction":float(in_energy.topk(max(1,round(len(in_energy)*.01))).values.sum()/in_energy.sum()),
            "down_top1pct_output_channels_energy_fraction":float(out_energy.topk(max(1,round(len(out_energy)*.01))).values.sum()/out_energy.sum()),
            "down_weight_mse_row":float((row[k]-down).square().mean()),
            "down_weight_mse_column":float((col[k]-down).square().mean()),
        }
    local = {i:[] for i in range(12)}
    def observe(i,x,activation):
        key = f"blocks.{i}.mlp."
        up,down=key+"0",key+"2"
        gate=w[f"blocks.{i}.adaLN_modulation.value"].bfloat16().chunk(6)[5]
        def output(act,weight):
            return (gate*F.linear(act,weight,w[down+".bias"])).float()
        target=output(activation,w[down+".weight"])
        record={"target_energy":float(target.square().mean())}
        for label,weights in (("row",row),("column",col)):
            changed_activation=F.gelu(F.linear(x,weights[up+".weight"],w[up+".bias"]),approximate="tanh")
            pair=output(changed_activation,weights[down+".weight"])
            down_only=output(activation,weights[down+".weight"])
            record[label+"_joint_mse"]=float((pair-target).square().mean())
            record[label+"_down_only_mse"]=float((down_only-target).square().mean())
        local[i].append(record)
    shape=(1,128 if dataset=="LM1B" else 1024,w["vocab_embed.embedding"].shape[0])
    rng=torch.Generator().manual_seed(60409)
    for _ in range(4):
        engine.forward(w,torch.randn(*shape,generator=rng),mlp_observer=observe)
    averaged={i:{k:float(np.mean([r[k] for r in records])) for k in records[0]} for i,records in local.items()}
    chosen=[i for i in range(12) if averaged[i]["column_joint_mse"]<averaged[i]["row_joint_mse"]]
    keys=[f"blocks.{i}.mlp.{j}.weight" for i in chosen for j in (0,2)]
    path=root/"local_axis.safetensors"
    if not path.exists():
        engine.save_weights(w,path,4,transpose_group=keys)
    reloaded=engine.load_weights(path)
    assert all(torch.equal(v,(col[k] if k in keys else native_q4[k])) for k,v in reloaded.items())
    rec={"dataset":dataset,"calibration_seed":60409,"calibration_n":4,"holdout_seed":60408,"selected_column_slots":chosen,
         "protocol":"Pick lower native-input gated residual output MSE for both native MLP matrices jointly, per slot. Other tensors retain default Q4. Row groups are contiguous over input coordinates of [out,in]; column groups are contiguous over output coordinates.",
         "gated_errors_per_sequence":local,"gated_errors_mean":averaged,"weight_summaries":raw,
         "artifact_bytes":path.stat().st_size,"uniform_bytes":(root/"uniform.safetensors").stat().st_size,"artifact_sha256":digest(path),
         "calibration_source_sha256":digest(__file__),"teacher_weight_sha256":digest(source)}
    write(root/"axis_calibration.json",rec)
    print(dataset,"selected column slots",chosen,"bytes",path.stat().st_size,flush=True)
    n = 48 if dataset=="LM1B" else 12
    rng=torch.Generator().manual_seed(60408)
    rows=[]
    for _ in range(n):
        z=torch.randn(*shape,generator=rng)
        ref=engine.forward(w,z)
        got=engine.forward(reloaded,z)
        rows.append([float((ref.argmax(-1)==got.argmax(-1)).float().mean()),float((ref.exp()*(ref-got)).sum(-1).mean())])
    rec.update(holdout_n=n,per_sequence=rows)
    write(root/"axis_local.json",rec)
    print(dataset,"holdout",n,np.mean(rows,0),flush=True)


def compare(dataset):
    root=Path("depth_as_time/results/compression_push/precision_transfer")/dataset
    local=json.loads((root/"axis_local.json").read_text())
    alt=json.loads((root/"axis_factorial.json").read_text())
    n=local["holdout_n"]
    assert n==alt["n"] and local["holdout_seed"]==alt["seed"]
    test=np.array(local["per_sequence"])
    indices=np.random.default_rng(60410).integers(0,n,(5000,n))
    contrasts={}
    for name,rows in alt["per_sequence"].items():
        delta=test-np.asarray(rows)
        contrasts[name]={"delta_agreement":float(delta.mean(0)[0]),"delta_kl":float(delta.mean(0)[1]),
                         "paired_ci95_agreement_kl":np.quantile(delta[indices].mean(1),[.025,.975],axis=0).tolist()}
    # Independently reproduce the common held-out baseline on the first full input.
    source = Path("/ddn/scratch/nyu/awg4562/models/flm") / f"FMLM-B-{dataset}" / "model.safetensors"
    native=load_file(str(source))
    condition=engine._condition(native,torch.empty(1))
    with torch.autocast("cpu",dtype=torch.bfloat16):
        for i in range(12):
            prefix=f"blocks.{i}.adaLN_modulation"
            native[prefix+".value"]=engine._linear(native,prefix,condition)[0].float()
    shape=(1,128 if dataset=="LM1B" else 1024,native["vocab_embed.embedding"].shape[0])
    z=torch.randn(*shape,generator=torch.Generator().manual_seed(60408))
    ref=engine.forward(native,z)
    baseline=engine.forward(engine.load_weights(root/"uniform.safetensors"),z)
    paired=[float((ref.argmax(-1)==baseline.argmax(-1)).float().mean()),float((ref.exp()*(ref-baseline)).sum(-1).mean())]
    np.testing.assert_array_equal(paired,alt["per_sequence"]["default"][0])
    # Diagnose the sign of the joint local effect on the same four
    # calibration inputs without changing the selected holdout model.
    peak = 6 if dataset=="LM1B" else 4
    pref=f"blocks.{peak}.mlp."
    gate=native[f"blocks.{peak}.adaLN_modulation.value"].bfloat16().chunk(6)[5]
    projections = [native[pref+str(j)+".weight"] for j in (0,2)]
    layouts = {"row":[roundtrip(x,4) for x in projections],
               "column":[roundtrip(x.T,4).T.contiguous() for x in projections]}
    decomposition={"row":[],"column":[]}
    def inspect(i,x,native_activation):
        if i != peak:
            return
        def gated_down(a,weight):
            return (gate * F.linear(a,weight,native[pref+"2.bias"])).float()
        target=gated_down(native_activation,projections[1])
        for label,(up,down) in layouts.items():
            qact=F.gelu(F.linear(x,up,native[pref+"0.bias"]),approximate="tanh")
            outputs=[gated_down(qact,projections[1]),gated_down(native_activation,down),gated_down(qact,down)]
            decomposition[label].append([float((v-target).square().mean()) for v in outputs])
    g=torch.Generator().manual_seed(60409)
    for _ in range(4):
        engine.forward(native,torch.randn(*shape,generator=g),mlp_observer=inspect)
    peaks={name:np.mean(v,axis=0).tolist() for name,v in decomposition.items()}
    for name,values in peaks.items():
        expected=local["gated_errors_mean"][str(peak)]
        np.testing.assert_array_equal(values[1:],[expected[name+"_down_only_mse"],expected[name+"_joint_mse"]])
    result={"baseline_seed_first_pair_exact":True,"dataset":dataset,"n":n,"selected_column_slots":local["selected_column_slots"],
            "mean_agreement_kl":test.mean(0).tolist(),"local_minus_comparators":contrasts,
            "artifact_bytes":local["artifact_bytes"],"uniform_bytes":local["uniform_bytes"]}
    result.update(peak_mlp=peak,calibration_gated_mse_labels=["up_only","down_only","both"],peak_projection_gated_mse=peaks)
    write(root/"axis_local_comparisons.json",result)
    print(dataset,result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["evaluate","compare"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for dataset in ("LM1B","OWT"):
        (evaluate if args.mode=="evaluate" else compare)(dataset)
