"""Validate donor/packing results, plot held-out controls, and summarize paired uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    args=p.parse_args()
    path=args.results
    def read(name):
        return json.loads((path/name).read_text())
    rankings=read("donor_rankings.json")["datasets"]
    names=["raw","constant","scalar_affine","scalar_centered","affine"]
    display=["Shared","Constant","Scalar\naffine","Scalar +\nchannel bias","Channel\naffine"]
    summary={}
    fig_confirm,conf_axes=plt.subplots(1,2,figsize=(7.1,3.6),sharey=True,constrained_layout=True)
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.6),sharey=True,constrained_layout=True)
    for (key,records),ax in zip(rankings.items(),axes):
        ds=key.lower()
        initial,controls=read(f"repair_{ds}.json"),read(f"controls_{ds}.json")
        bank,package=read(f"codebook_{ds}.json"),read(f"folded_k8_{ds}.json")
        assert len({bank["calibration_seed"],bank["evaluation_seed"],initial["fit_seed"],
                    initial["evaluation_seed"],controls["evaluation_seed"]})==5
        assert controls["fit_seed"]==initial["fit_seed"]
        scores=records["methods"]
        selected=scores["relative_update_error_proxy"]["selected_donors_in_recipient_order"]
        oracle=scores["empirical_best_kl"]["selected_donors_in_recipient_order"]
        models=controls["models"]
        vals=np.array([models["local_k8_"+n]["agreement"] for n in names])
        kls=np.array([models["local_k8_"+n]["kl"] for n in names])
        assert np.all(np.isfinite(kls)) and np.all((vals>=0)&(vals<=1))
        for v in models.values():
            assert np.isclose(np.mean(v["kl"]),v["mean_kl"])
            assert np.isclose(np.mean(v["agreement"]),v["mean_agreement"])
            assert v["mapping"]==package["mapping"]
        with (path/package["artifact"]).open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==package["sha256"]
        assert (path/package["artifact"]).stat().st_size==package["folded_compressed"]["file_bytes"]
        assert package["repaired_to_loaded_max_abs_logprob_error"]==0.
        assert package["native_to_folded_teacher_max_abs_logprob_error"]==0.
        n=vals.shape[1]
        boot=np.random.default_rng(78241).integers(n,size=(10000,n))
        stats={}
        for j,name in enumerate(names[:-1]):
            change=100*(vals[-1]-vals[j])
            stats[name]={"affine_minus_method_agreement_pp":float(change.mean()),
                         "paired_sequence_bootstrap_95ci":np.quantile(change[boot].mean(axis=1),[.025,.975]).tolist(),
                         "affine_minus_method_kl":float(np.mean(kls[-1]-kls[j]))}
        summary[key]={"empirical_best_selected":sum(a==b for a,b in zip(selected,oracle)),
                      "recipients":len(oracle),"controls_n":n,"paired_comparisons":stats,
                      "relative_replay_error_calibration_max":bank["native_relative_replay_error_max"]}
        confirm=read(f"confirm_{ds}.json")
        assert confirm["n"]=={"LM1B":64,"OWT":16}[key]
        assert confirm["seed"] not in {controls["evaluation_seed"],initial["evaluation_seed"],
                                       bank["calibration_seed"],bank["evaluation_seed"],confirm["fit_seed"]}
        assert confirm["fit_sha256"]==hashlib.sha256((path/controls["adapters_file"]).read_bytes()).hexdigest()
        for name,row in confirm["models"].items():
            assert row["mapping"]==package["mapping"] and len(row["agreement"])==confirm["n"]
            assert np.isclose(np.mean(row["agreement"]),row["mean_agreement"])
            assert np.isclose(np.mean(row["kl"]),row["mean_kl"])
        summary[key]["confirmation"]={k:{m:row[m] for m in ("parameters","mean_kl","mean_agreement")}
                                       for k,row in confirm["models"].items()}
        summary[key]["confirmation_paired"]=confirm["paired"]
        axis=conf_axes[0 if key=="LM1B" else 1]
        colors=["#99a9ad","#207384","#c47730"]
        for j,(name,row) in enumerate(confirm["models"].items()):
            yy=np.asarray(row["agreement"])*100
            ci=np.quantile(yy[np.random.default_rng(71).integers(len(yy),size=(3000,len(yy)))].mean(1),[.025,.975])
            axis.bar(j,yy.mean(),color=colors[j],width=.6)
            axis.errorbar(j,yy.mean(),yerr=[[yy.mean()-ci[0]],[ci[1]-yy.mean()]],fmt="none",color="#283c42",capsize=3)
            axis.text(j,ci[1]+2,f"{yy.mean():.1f}%",ha="center",fontsize=10)
        axis.set(xticks=[0,1,2],xticklabels=["Raw","Scalar","Channelwise"],ylim=(0,90),title=f"{key} · n={confirm['n']}")
        axis.spines[["top","right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y",alpha=.18)
        scalar_pack=read(f"folded_k8_scalar_{ds}.json")
        artifact=path/scalar_pack["artifact"]
        assert scalar_pack["repaired_to_loaded_max_abs_logprob_error"]==0.
        assert artifact.stat().st_size==scalar_pack["folded_compressed"]["file_bytes"]
        with artifact.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==scalar_pack["sha256"]
        xx=np.arange(len(names))
        ax.plot(xx,100*vals,color="#a9bac4",alpha=.43,lw=.7)
        ax.plot(xx,100*vals.mean(1),color="#115c75",lw=2,marker="o",ms=5)
        for x,y in zip(xx,100*vals.mean(1)):
            ax.text(x,y+4,f"{y:.1f}",ha="center",fontsize=9)
        ax.set(xticks=xx,xticklabels=display,ylim=(0,98),title=f"{key} · {n} sequences",xlabel="Correction at substituted MLPs")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Agreement with uncompressed teacher (%)")
    fig.savefig(path/"affine_controls.png",dpi=180)
    conf_axes[0].set_ylabel("Agreement with native teacher (%)")
    fig_confirm.savefig(path/"confirmation.png",dpi=180)
    if (path/"quality_lm1b.json").exists():
        quality=read("quality_lm1b.json")
        assert quality["sequence_ids"]==list(range(32)) and quality["confirmed_seed"]==727041803
        models=quality["models"]
        quality_cmp={}
        ix=np.random.default_rng(20261117).integers(0,32,(3000,32))
        def nll(row):
            ll=np.asarray(row["strict"]["per_sequence_nll"])
            ct=np.asarray(row["strict"]["per_sequence_count"])
            return ll.sum()/ct.sum(),ll[ix].sum(1)/ct[ix].sum(1)
        base,baseboot=nll(models["raw"])
        for k,row in models.items():
            mu,boot=nll(row)
            repeats=np.array(row["per_sequence_repeat2"])-models["raw"]["per_sequence_repeat2"]
            quality_cmp[k]={"gen_ppl":row["strict"]["ppl"],"repeat2":row["repeat2"],
                            "gen_ppl_ratio_to_raw":float(np.exp(mu-base)),
                            "ratio_ci95":np.quantile(np.exp(boot-baseboot),[.025,.975]).tolist(),
                            "repeat2_minus_raw_ci95":np.quantile(repeats[ix].mean(1),[.025,.975]).tolist()}
        summary["LM1B"]["quality_first32"]=quality_cmp
    args.results.joinpath("summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    script_root=Path(__file__).resolve().parent
    scripts=["analyze_mlp_donor_compatibility.py","validate_donor_rankings_cpu.py",
             "eval_joint_mlp_donors_cpu.py","calibrate_mlp_codebook_cpu.py","repair_mlp_donors_cpu.py",
             "confirm_scalar_mlp_cpu.py","export_mlp_codebook_cpu.py","summarize_mlp_compatibility.py",
             "score_mlp_codebook_lm1b.py","results/compression_push/width_cpu/score_owt.py","audit_generation_quality.py"]
    sources={name:hashlib.sha256((script_root/name).read_bytes()).hexdigest() for name in scripts}
    sources["models/dit.py"]=hashlib.sha256((script_root.parent/"models/dit.py").read_bytes()).hexdigest()
    content={"source_sha256":sources,"native_model_sha256":{k:v["weights_sha256"] for k,v in rankings.items()},
             "archives_sha256":{v["source"]:v["source_sha256"] for v in rankings.values()}}
    (path/"manifest.json").write_text(json.dumps(content,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
