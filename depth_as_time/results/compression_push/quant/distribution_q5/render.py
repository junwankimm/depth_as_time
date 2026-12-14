"""Render the distribution comparison from its saved estimates."""
import json
from pathlib import Path


folder=Path(__file__).resolve().parent
source=folder/"summary.json"
if not source.exists():
    source=folder/"paired_native.json"
d=json.loads(source.read_text())
real=d["real_reference"]
original_b=d["independent_original_reference"]
labels={"original":"Original FP32","native_q5_peak_axis":"Native Q5, peak-axis grouping","shared_q8":"Trained shared-MLP Q8"}
lines=["# Does the Q5 peak-axis model preserve the output distribution?","",
       "Comparing 128 paired generations, the Q5 model had a higher estimated distance to held-out LM1B text than the original. "
       "The interval for the difference barely includes zero. Similar strict GenPPL on these generations leaves uncertainty "
       "about preservation in the GPT2-large feature comparison.","",
       "| LM1B generator | U-MMD² to real LM1B (2,048 chunks) | U-MMD² to independent original (1,024 samples) |",
       "|---|---:|---:|"]
for name,value in real["points"].items():
    lines.append(f"| {labels[name]} | {value:.8f} | {original_b['points'][name]:.8f} |")
lines+=["","| Paired difference, lower favors first model | Real-reference difference [95% interval] | Independent-original difference [95% interval] |",
        "|---|---:|---:|"]
for key in real["paired_contrasts"]:
    first,second=key.split("_minus_")
    cells=[]
    for ref in (real,original_b):
        stats=ref["paired_contrasts"][key]
        left,right=stats["reference_conditional_normal_95ci"]
        cells.append(f"{stats['difference']:+.8f} [{left:+.8f}, {right:+.8f}]")
    lines.append(f"| {labels[first]} minus {labels[second]} | "+" | ".join(cells)+" |")
lines+=["","Both comparisons use the complete 128 × 128 source-ID arrays from generation seed 2026112001. "
        "The real reference is the historical 2,048 wrapped LM1B test chunks. The independent original reference uses vocabulary-space Gaussian noise "
        "seed 20261223. We checked zero full-sequence overlaps with each reference. The RBF kernel uses the historical σ² = 558.0770202947108, "
        "set by the median off-diagonal squared distance among 256 independent original generations (seed 20261111). "
        "The independent U-statistic excludes within-sample diagonals and includes every generated-reference pair.",
        "", "For the paired contrast, delete each entire generated input in turn from both generators, leaving the reference fixed. "
        "The intervals use the resulting jackknife standard error times 1.96 and condition on the reference, bandwidth and checkpoints. "
        "Near-zero U-statistics can fluctuate in either direction. This single feature representation and sample size cannot establish equivalence.","",
        "The feature pipeline strips source BERT special tokens, right-pads GPT2-large tokens, truncates at 128 and takes the final-layer "
        "last attention-mask-valid 1,280-dimensional feature in FP32, without normalization. GPT2-large uses pinned revision "
        "`32b71b12589c2f8d625668d2335a01cac3249519` and the cached BERT tokenizer uses `86b5e0934494bd15c9632b12f734a8a67f723594`. "
        "Eight evenly spaced real chunks and eight independent original samples were re-extracted on CPU. All token lengths matched the historical GPU cache exactly. "
        "The largest relative feature-vector L2 discrepancies were 0.0820% (real) and 0.0553% (independent original). CPU and GPU feature values differ slightly. "
        "All new generators use the same CPU batch-eight path.","",
        f"[Machine-readable estimates and hashes]({source.name}) · [CPU feature extraction and estimator](../../../../confirm_q5_distribution_cpu.py)",""]
replica_path=folder/"replication_60411.json"
if replica_path.exists():
    replica=json.loads(replica_path.read_text())
    m=replica["mmd_real"];b=replica["mmd_original_B"];q=replica["source_clean_quality"]
    title="## Independent replication on 256 new paired inputs"
    sections=[title,"",
              "After the initial real-MMD interval straddled zero, we fixed seed 60411, the same two original/Q5 model files, "
              "a sample size of 256, the primary real-reference contrast and the historical bandwidth before scoring. These results stand separately from the original 128. "
              "All 256 original and Q5 sequences are disjoint from both earlier generated arrays and both fixed references.","",
              "| Generator | U-MMD² to real LM1B | U-MMD² to independent original B | Strict GenPPL | Repeated bigrams |",
              "|---|---:|---:|---:|---:|"]
    for name in ("original","native_q5_peak_axis"):
        sections.append(f"| {labels[name]} | {m['points'][name]:.8f} | {b['points'][name]:.8f} | {q[name]['strict']['ppl']:.2f} | {100*q[name]['repeat2']:.2f}% |")
    for label,ref in (("Primary real-reference",m),("Secondary independent-original",b)):
        row=ref["paired_contrasts"]["native_q5_peak_axis_minus_original"]
        lo,hi=row["reference_conditional_normal_95ci"]
        sections.extend(["",f"{label} Q5-minus-original U-MMD² was {row['difference']:+.8f} [{lo:+.8f}, {hi:+.8f}]."])
    ratio=q["paired_ppl_ratio_q5_over_original"];rr=q["paired_repeat2_q5_minus_original"]
    sections+=["",f"The strict GenPPL ratio was {ratio['ratio']:.4f} [{ratio['sequence_bootstrap_ci95'][0]:.4f}, {ratio['sequence_bootstrap_ci95'][1]:.4f}]. "
               f"The repeated-bigram difference was {100*rr['mean']:+.3f} percentage points, "
               f"[{100*rr['sequence_bootstrap_ci95'][0]:+.3f}, {100*rr['sequence_bootstrap_ci95'][1]:+.3f}]. "
               "The same FP32 forward supplied final-token features and the tied language-model head logits. Eight archived sequence checks reproduced feature lengths, strict scored token counts and repetition exactly.",
               "", "[Replication estimates and gate errors](replication_60411.json) · [Frozen generation inputs and provenance](seed60411_tokens.json) · [Replication code](../../../../replicate_q5_distribution_cpu.py)",""]
    lines=lines[:2]+sections+["## Initial 128 paired inputs",""]+lines[2:]
(folder/"REPORT.md").write_text("\n".join(lines))
