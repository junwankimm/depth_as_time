"""Render complete portable-weight comparisons and pairwise uncertainty."""
from pathlib import Path
import json
import numpy as np
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from run import OUT, write
from summarize_native import score_pair


def main():
    common = json.loads((OUT/"summary.json").read_text())
    direct = json.loads((OUT/"native_control_quality.json").read_text())
    mixed = json.loads((OUT/"mixed_evaluation.json").read_text())
    mixed_q = json.loads((OUT/"mixed_quality_raw.json").read_text())["models"][mixed["selected"]]
    parent_ppl, parent_rep = score_pair(("quality_0_64.json","quality_64_128.json"),"b32")
    mixed["gen_ppl"]=mixed_q["strict"]["ppl"]
    mixed["ppl_ratio_vs_parent"]=paired_ppl_ratio(mixed_q["strict"],parent_ppl)
    with np.load(OUT/"mixed_tokens.npz") as ids:
        teacher=np.load(OUT/"teacher_n128.npy")
        mixed["teacher_agreement"]=float((ids[mixed["selected"]]==teacher).mean())
    write(OUT/"mixed_summary.json",mixed)
    ci=lambda rec: f'{rec["mean"]:.4f} [{rec["sequence_bootstrap_ci95"][0]:.4f}, {rec["sequence_bootstrap_ci95"][1]:.4f}]'
    rows=[]
    for bits in (32,16,8,6,4):
        v=common["models"][str(bits)]
        agreement=ci(v["agreement_to_parent"]) if bits!=32 else "1"
        kl=f'{v["kl_parent_to_packed"]["mean"]:.5f}' if bits!=32 else "0"
        rows.append(f'| Shared {bits}-bit | {v["artifact_bytes"]:,} | {agreement} | {kl} | {v["agreement_original_1step"]["mean"]:.4f} | {v["strict_gen_ppl"]:.2f} | {100*v["mean_repeated_bigrams"]:.3f}% |')
    rows.append(f'| Shared Q8, Q4 output | {mixed["artifact_bytes"]:,} | {ci(mixed["agreement"])} | {mixed["kl"]["mean"]:.5f} | {mixed["teacher_agreement"]:.4f} | {mixed["gen_ppl"]:.2f} | {100*mixed_q["repeat2"]:.3f}% |')
    for bits in (4,5,6):
        v=direct["models"][f"native_q{bits}"]
        rows.append(f'| Native {bits}-bit | {v["artifact_bytes"]:,} | — | — | {v["teacher_agreement"]["mean"]:.4f} | {v["gen_ppl"]:.2f} | {100*v["repeat2"]["mean"]:.3f}% |')
    contrasts=[]
    for b,s in ((4,6),(5,8)):
        contrast=direct[f"native_q{b}_minus_shared_q{s}"]
        ratio=contrast["ppl_ratio"]
        contrasts.append(f'| Native Q{b} vs shared Q{s} | {ci(contrast["teacher_agreement"])} | {ci(contrast["teacher_kl"])} | {ratio["ratio"]:.4f} [{ratio["sequence_bootstrap_ci95"][0]:.4f}, {ratio["sequence_bootstrap_ci95"][1]:.4f}] |')
    report = """# Packed one-step FMLM on LM1B

The 100k shared checkpoint retains all twelve attention layers and two distinct MLPs, with 85,040,186 unique parameters. The native control retains all twelve distinct MLPs. Every inference file includes the embedding, conditioning, rotary buffer and output head. Both layouts fold fixed-task block conditioning.

| Export | File bytes | Top-1 agreement to FP32 shared parent [95% CI] | KL from shared parent | Top-1 agreement to original | Strict GenPPL | Repeated bigrams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(rows) + """

| Comparison | Original agreement difference [95% CI] | Original KL difference [95% CI] | GenPPL ratio [95% CI] |
| --- | ---: | ---: | ---: |
""" + "\n".join(contrasts) + f"""

The original uncompressed one-step teacher scored {direct['original_teacher']['gen_ppl']:.2f} GenPPL on these same inputs. The distributed original file is {common['teacher_safetensors_bytes']:,} bytes in FP32. The Q4 output-head allocation was chosen on 16 separate calibration sequences from six region and precision options. All final figures use 128 paired fresh Gaussian inputs of 128 tokens each. Intervals resample whole sequences and condition on these checkpoints. Strict GPT2-large GenPPL uses source-clean decoding and the repository's EOS mask.

Weights use symmetric round-to-nearest with one FP16 scale per 64 matrix entries and FP32 vectors. FP16 and FP32 controls serialize every tensor at the indicated precision. The portable forward matched all final log probabilities of the repository's explicit PyTorch attention branch on a full-length input. Evaluation used CPU PyTorch 2.8.0, FP32 vocabulary input and BF16 attention/body/output. The files expand once into dense FP32 weights at load. Disk savings are measured. GPU latency and packed-kernel memory require separate measurements.

## Loading one artifact

From the repository root, in an environment with PyTorch and safetensors, the same loader handles shared and native weights.

```python
from pathlib import Path
import torch
from depth_as_time.packed_fmlm import forward, load_weights

directory = Path("depth_as_time/results/compression_push/quant")
weights = load_weights(directory / "native_q5.safetensors")
noise = torch.randn(1, 128, 30522, generator=torch.Generator().manual_seed(1))
tokens = forward(weights, noise).argmax(-1)
```

The artifact hashes, paired confidence intervals and original-versus-shared controls are available in [the uniform sweep](summary.json), [the native controls](native_control_quality.json) and [the mixed-precision result](mixed_summary.json). The scripts and raw token/score files are in this directory.
"""
    (OUT/"REPORT.md").write_text(report)


if __name__=="__main__":
    main()
