"""Test donor score robustness to withholding donor identities and to restricted donor choices."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def cross_validate(dataset,archive):
    pairs=dataset["pairs"]
    rcps=dataset["recipients"]
    n=dataset["n_calibration"]
    training={(row["recipient"],row["donor"]):np.mean(row["kl_reference_to_intervention"][:n])
              for row in archive["interventions"] if row["component"]=="mlp" and not row["oracle_norm_matching"]}
    y=np.log1p([training[x["recipient"],x["donor"]] for x in pairs])
    target=np.log1p([np.mean(x["eval_kl"]) for x in pairs])
    ds=np.array([x["donor"] for x in pairs])
    rs=np.array([x["recipient"] for x in pairs])
    methods={"recipient":[],"recipient_and_depth":["depth_gap"],
             "recipient_depth_and_local":["depth_gap","relative_update_error_proxy"],
             "recipient_and_local":["relative_update_error_proxy"]}
    fit={}
    for name,features in methods.items():
        design=np.column_stack([rs==r for r in rcps]+[np.log1p([x["scores"][key] for x in pairs]) for key in features])
        preds=np.zeros_like(target)
        for d in dataset["donors"]:
            keep=ds!=d
            beta=np.linalg.lstsq(design[keep],y[keep],rcond=None)[0]
            preds[~keep]=design[~keep]@beta
        corr=[spearmanr(preds[rs==r],target[rs==r]).statistic for r in rcps]
        fit[name]={"log1p_kl_rmse":float(np.mean((preds-target)**2)**.5),
                   "mean_within_recipient_spearman":float(np.mean(corr))}
    return fit


def pooled_choices(dataset):
    methods=["depth_gap","relative_norm_error","relative_update_error_proxy","isotropic_function_mse"]
    metrics={}
    for m in methods:
        oracle_ranks=[]
        kls=[]
        for r in dataset["recipients"]:
            rows=[x for x in dataset["pairs"] if x["recipient"]==r]
            for triple in combinations(rows,3):
                kl=np.array([np.mean(row["eval_kl"]) for row in triple])
                scores=np.array([row["scores"][m] for row in triple])
                selected=scores==scores.min()
                # Uniform random tie break: compute the expectation exactly.
                kls.append(kl[selected].mean())
                oracle_ranks.append(np.mean(kl[selected]==kl.min()))
        metrics[m]={"top1_fraction_of_all_three_donor_pools":float(np.mean(oracle_ranks)),
                    "mean_selected_test_kl":float(np.mean(kls)),"pools":len(kls)}
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rankings",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=json.loads(args.rankings.read_text())
    result={}
    for name,ds in data["datasets"].items():
        source=Path(__file__).resolve().parent/ds["source"]
        x={"out_of_donor":cross_validate(ds,json.loads(source.read_text())),"three_donor_pools":pooled_choices(ds)}
        result[name]=x
        print(name,json.dumps(x))
    args.out.write_text(json.dumps({"method":"Within-dataset OLS trained on calibration-half log1p KL only. "
                                    "Hold one donor ID out simultaneously across all recipients. Score that donor "
                                    "on independent evaluation sequences. Triple-donor pool choices compare deterministic "
                                    "unfitted methods over all C(11,3) candidate triples per recipient, counting score ties fractionally.",
                                    "datasets":result},allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
