"""Render calibration, held-out endpoint comparisons, and peak-MLP decomposition."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent.parent/"precision_transfer"
report=["# Calibrating the four-bit grouping axis on native activations","",
        "Each of the 12 native MLPs uses either row grouping or column grouping for both matrices. Four independent native sequences (seed 60409) determine the layout per MLP by squared error in the gated MLP output. The held-out teacher-log-probability comparison uses seed 60408. All remaining matrices retain their default four-bit grouping. Each matrix retains the same four-bit-code and FP16-scale counts under either orientation.",""]
for dataset in ("LM1B","OWT"):
    directory=root/dataset
    result=json.loads((directory/"axis_local_comparisons.json").read_text())
    local=json.loads((directory/"axis_local.json").read_text())
    controls=json.loads((directory/"axis_factorial.json").read_text())["per_sequence"]
    chosen=", ".join(map(str,result["selected_column_slots"]))
    report += [f"## {dataset}","", f"Column grouping was selected for blocks {chosen}. The reloaded artifact uses {result['artifact_bytes']:,} bytes, including {result['artifact_bytes']-result['uniform_bytes']:,} additional header bytes.", "",
               "| Layout | Original agreement | Original KL | Calibrated minus layout, agreement pp [95% CI] | Calibrated minus layout, KL [95% CI] |",
               "| --- | ---: | ---: | ---: | ---: |"]
    for name,rs in controls.items():
        agreement,kl=[sum(r[j] for r in rs)/len(rs) for j in (0,1)]
        x=result["local_minus_comparators"][name]
        lo,hi=x["paired_ci95_agreement_kl"]
        report.append(f"| {name} | {100*agreement:.2f}% | {kl:.4f} | {100*x['delta_agreement']:+.2f} [{100*lo[0]:+.2f}, {100*hi[0]:+.2f}] | {x['delta_kl']:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}] |")
    acc,kl=result["mean_agreement_kl"]
    report.extend([f"| Calibrated | {acc*100:.2f}% | {kl:.4f} | — | — |","",
                   f"At native block {result['peak_mlp']}, the following gated output errors use the same native inputs as calibration. The up-only diagnostic quantizes the first matrix and feeds its GELU activations into the original down projection. The down-only diagnostic feeds native GELU activations into the quantized down projection.","",
                   "| Grouping | Up-only gated MSE | Down-only gated MSE | Both gated MSE |",
                   "| --- | ---: | ---: | ---: |"])
    for label,v in result["peak_projection_gated_mse"].items():
        report.append(f"| {label} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} |")
    report += ["",f"[Complete local errors, weight statistics and held-out sequences]({dataset}/axis_local.json) · [Paired contrasts and numerical checks]({dataset}/axis_local_comparisons.json) · [Complete Q4 export]({dataset}/local_axis.safetensors)",""]
report += ["The 95% intervals use 5,000 paired resamples of held-out sequences and condition on the fitted checkpoint and the four calibration inputs. The two datasets use 48 sequences of length 128 and 12 of length 1,024 respectively. Both baseline agreements and KL values were reproduced exactly on the first holdout input. The evaluator checked every exported tensor against its independently constructed layout. Use the repository's two-thread CPU evaluator to reproduce both datasets.","",
           "```bash","python -m depth_as_time.calibrate_quantization_axis evaluate","python -m depth_as_time.calibrate_quantization_axis compare","```",""]
confirmation=root/"OWT/local_axis_quality_comparisons.json"
if confirmation.exists():
    q=json.loads(confirmation.read_text())
    f=json.loads((root/"OWT/local_axis_confirmation.json").read_text())
    paired=f["local_minus_uniform"]
    lo,hi=paired["stratified_sequence_bootstrap_95ci"]
    report+=["## Independent OWT generation confirmation","",
        f"The locked layout agreed with the original teacher on {100*f['agreement']['mean']:.2f}% of tokens across 24 additional sequences of length 1,024 (12 per seed, 60401 and 60402), compared with {100*f['uniform_agreement']['mean']:.2f}% for default Q4. The paired difference was {100*paired['mean']:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}].",
        "",f"Source-clean strict GPT2-large GenPPL was {q['strict_gen_ppl']:.2f}, and the repeated-bigram fraction was {100*q['repeat2']:.3f}%. The source tokenizer was GPT2, with a scoring limit of 1,024 and batch size 1. The table compares archived scores from the same 24 inputs. Intervals resample whole sequences within each seed.",
        "","| Reference | Reference GenPPL | Calibrated / reference GenPPL [95% CI] | Repeated-bigram difference, pp [95% CI] |","| --- | ---: | ---: | ---: |"]
    for name,x in q["against"].items():
        lo,hi=x["ratio_stratified_bootstrap_ci95"]
        d=x["repeat2_delta"];rl,rh=d["stratified_sequence_bootstrap_95ci"]
        report.append(f"| {name} | {x['reference_ppl']:.2f} | {x['ppl_ratio']:.4f} [{lo:.4f}, {hi:.4f}] | {100*d['mean']:+.3f} [{100*rl:+.3f}, {100*rh:+.3f}] |")
    report.extend(["","[Candidate token IDs](OWT/local_axis_confirm_tokens.npz) · [Agreement by seed](OWT/local_axis_confirmation.json) · [Scorer outputs](OWT/local_axis_quality.json) · [Paired quality contrasts](OWT/local_axis_quality_comparisons.json)",""])
(root/"LOCAL_AXIS.md").write_text("\n".join(report))
