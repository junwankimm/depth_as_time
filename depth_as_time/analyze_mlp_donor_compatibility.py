"""Test frozen donor rankings on archived interventions with disjoint calibration and test sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "mechanism_audit"
ARCHIVES = {"LM1B": ARCHIVE / "pilot-222249/lm1b_transition.json",
            "OWT": ARCHIVE / "iteration_owt_seed0.json"}


def weight_map(path):
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
    weights = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if entry["dtype"] != "F32":
            raise ValueError(f"Expected FP32 checkpoint at {name}")
        weights[name] = np.memmap(path, mode="r", dtype="<f4", shape=tuple(entry["shape"]),
                                  offset=8 + length + entry["data_offsets"][0])
    return weights


def time_condition(weights):
    embeddings = []
    for prefix, time in (("sigma_map", 0.), ("sigma_map_prime", 1.)):
        dim = weights[prefix + ".mlp.0.weight"].shape[1]
        half = dim // 2
        angles = time * np.exp(-np.log(10000.) * np.arange(half) / half)
        inputs = np.concatenate((np.cos(angles), np.sin(angles))).astype("f")
        hidden = inputs @ weights[prefix + ".mlp.0.weight"].T + weights[prefix + ".mlp.0.bias"]
        embeddings.append((hidden * expit(hidden)) @ weights[prefix + ".mlp.2.weight"].T
                          + weights[prefix + ".mlp.2.bias"])
    summed = embeddings[0] + embeddings[1]
    return summed * expit(summed)


def gaussian_scores(weights, recipients, donors, seed=42, n=64):
    """FP32 surrogates on standardized isotropic post-attention states with recipient AdaLN."""
    c = time_condition(weights)
    z = np.random.default_rng(seed).standard_normal((n, 768), dtype=np.float32)
    z -= z.mean(axis=1, keepdims=True)
    z /= np.sqrt(np.mean(z*z, axis=1, keepdims=True) + 1e-5)
    scores = {}
    for r in recipients:
        prefix = f"blocks.{r}."
        _, _, _, shift, scale, gate = np.split(
            c @ weights[prefix+"adaLN_modulation.weight"].T + weights[prefix+"adaLN_modulation.bias"], 6)
        outputs = {}
        for d in donors:
            key = f"blocks.{d}."
            x = z * weights[key+"norm2.weight"] * (1 + scale) + shift
            h = x @ weights[key+"mlp.0.weight"].T + weights[key+"mlp.0.bias"]
            h = .5 * h * (1 + np.tanh(np.sqrt(np.float32(2/np.pi))*(h + .044715*h*h*h)))
            outputs[d] = gate * (h @ weights[key+"mlp.2.weight"].T + weights[key+"mlp.2.bias"])
        for d in donors:
            if d != r:
                scores[r,d] = float(np.mean((outputs[d]-outputs[r])**2))
    return scores


def parameter_distance(weights, r, d):
    total = 0.
    for suffix in ("mlp.0.weight","mlp.0.bias","mlp.2.weight","mlp.2.bias","norm2.weight"):
        delta = weights[f"blocks.{r}."+suffix] - weights[f"blocks.{d}."+suffix]
        total += np.sum(delta*delta, dtype=np.float64)
    return float(total)


def rank_correlation(a, b):
    x, y = rankdata(a), rankdata(b)
    return float(np.corrcoef(x, y)[0, 1])


def analyze_dataset(path, model_root):
    data = json.loads(path.read_text())
    assert data["identity_controls"]["all_passed"] and data["status"] == "complete"
    recipients, donors = data["recipients"], data["requested_donors"]
    model_path = model_root / data["args"]["teacher"] / "model.safetensors"
    weights = weight_map(model_path)
    with model_path.open("rb") as stream:
        model_sha = hashlib.file_digest(stream,"sha256").hexdigest()
    gaussian = gaussian_scores(weights, recipients, donors)
    rows = []
    n = data["args"]["n_samples"]
    for row in data["interventions"]:
        if row["component"] != "mlp" or row["oracle_norm_matching"]:
            continue
        r,d = row["recipient"],row["donor"]
        assert row["sequence_ids"] == list(range(n))
        assert max(row["residual"]["max_abs_recipient_input_difference"]) == 0
        kl = np.asarray(row["kl_reference_to_intervention"])
        if r == d:
            assert np.all(kl == 0) and min(row["token_agreement"]) == 1
            continue
        local = row["residual"]
        calibration = slice(0,n//2)
        test = slice(n//2,n)
        # The three recorded statistics are separately averaged over tokens. Their
        # combination is a moment approximation, not the per-token squared error.
        raw = np.array(local["raw_update_norm_same_input"])[calibration]
        base = np.array(local["reference_update_norm_same_input"])[calibration]
        cos = np.array(local["raw_update_cosine_with_reference"])[calibration]
        ratio = raw/base
        scores = {"depth_gap": abs(r-d), "weight_l2_sq": parameter_distance(weights,r,d),
                  "isotropic_function_mse": gaussian[r,d],
                  "relative_norm_error": float(np.mean(np.array(local["mean_absolute_update_norm_error"])[calibration]/base)),
                  "cosine_error": float(np.mean(1-cos)),
                  "relative_update_error_proxy": float(np.mean((ratio-1)**2 + 2*ratio*(1-cos)))}
        rows.append({"recipient":r, "donor":d, "scores":scores, "eval_kl":kl[test].tolist(),
                     "eval_agreement":row["token_agreement"][test]})
    assert len(rows) == len(recipients)*(len(donors)-1)
    results = {}
    grouped = [[row for row in rows if row["recipient"] == r] for r in recipients]
    for method in list(rows[0]["scores"]) + ["uniform_donor", "empirical_best_kl"]:
        choices, realized_kl, realized_agreement, correlations = [], [], [], []
        for group in grouped:
            kls = np.array([np.mean(x["eval_kl"]) for x in group])
            if method == "uniform_donor":
                chosen = group
            elif method == "empirical_best_kl":
                chosen = [group[int(kls.argmin())]]
            else:
                scores = [x["scores"][method] for x in group]
                correlations.append(rank_correlation(scores, kls))
                chosen = [x for x, score in zip(group,scores) if score == min(scores)]
            choices.append([x["donor"] for x in chosen])
            realized_kl.append(np.mean([x["eval_kl"] for x in chosen],axis=0))
            realized_agreement.append(np.mean([x["eval_agreement"] for x in chosen],axis=0))
        results[method] = {"selected_donors_in_recipient_order": choices,
                           "mean_test_kl": float(np.mean(realized_kl)),
                           "mean_test_agreement": float(np.mean(realized_agreement)),
                           "mean_within_recipient_spearman": float(np.mean(correlations)) if correlations else None,
                           "within_recipient_spearman": correlations,
                           "kl_per_eval_sequence": np.mean(realized_kl,axis=0).tolist()}
    return {"recipients": recipients,"donors":donors, "n_calibration":n//2,"n_test":n-n//2,
            "source":str(path.relative_to(ROOT)), "source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "weights_sha256":model_sha,"methods":results,"pairs":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    datasets = {name:analyze_dataset(path,args.model_root) for name,path in ARCHIVES.items()}
    report = {"protocol":"Independently select donors within each recipient. Equal recipient weighting. "
              "Cosine and norm scores use first half only. KL and agreement use second half only. "
              "Depth ties average all choices. Gaussian uses 64 standard normal vectors and seed 42. "
              "Source intervention transfers MLP plus its norm2, retaining recipient AdaLN and attention.",
              "datasets":datasets}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name,dataset in datasets.items():
        for m,s in dataset["methods"].items():
            print(name,m,s["mean_within_recipient_spearman"],s["mean_test_kl"],s["mean_test_agreement"],
                  s["selected_donors_in_recipient_order"])


if __name__ == "__main__":
    main()
