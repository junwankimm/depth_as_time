# Packed one-step FMLM on LM1B

The 100k shared checkpoint retains all twelve attention layers and two distinct MLPs, with 85,040,186 unique parameters. The native control retains all twelve distinct MLPs. Every inference file includes the embedding, conditioning, rotary buffer and output head. Both layouts fold fixed-task block conditioning.

| Export | File bytes | Top-1 agreement to FP32 shared parent [95% CI] | KL from shared parent | Top-1 agreement to original | Strict GenPPL | Repeated bigrams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared 32-bit | 340,168,888 | 1 | 0 | 0.7753 | 221.27 | 2.540% |
| Shared 16-bit | 170,088,396 | 0.9808 [0.9788, 0.9828] | 0.00261 | 0.7750 | 220.80 | 2.489% |
| Shared 8-bit | 88,051,232 | 0.9726 [0.9695, 0.9754] | 0.00536 | 0.7742 | 219.64 | 2.526% |
| Shared 6-bit | 66,819,864 | 0.9229 [0.9188, 0.9270] | 0.04241 | 0.7653 | 226.07 | 2.399% |
| Shared 4-bit | 45,588,480 | 0.5448 [0.5365, 0.5530] | 1.75426 | 0.5159 | 655.84 | 1.329% |
| Shared Q8, Q4 output | 76,330,832 | 0.9480 [0.9446, 0.9513] | 0.02121 | 0.7706 | 218.42 | 2.614% |
| Native 4-bit | 70,815,968 | — | — | 0.5391 | 494.74 | 1.163% |
| Native 5-bit | 87,329,904 | — | — | 0.8267 | 230.38 | 1.994% |
| Native 6-bit | 103,843,832 | — | — | 0.9189 | 212.66 | 2.229% |

| Comparison | Original agreement difference [95% CI] | Original KL difference [95% CI] | GenPPL ratio [95% CI] |
| --- | ---: | ---: | ---: |
| Native Q4 vs shared Q6 | -0.2262 [-0.2366, -0.2156] | 2.3647 [2.2727, 2.4540] | 2.1884 [2.0771, 2.3085] |
| Native Q5 vs shared Q8 | 0.0526 [0.0444, 0.0605] | -0.2501 [-0.2718, -0.2290] | 1.0489 [1.0157, 1.0846] |

The original uncompressed one-step teacher scored 210.20 GenPPL on these same inputs. The distributed original file is 557,382,616 bytes in FP32. The Q4 output-head allocation was chosen on 16 separate calibration sequences from six region and precision options. All final figures use 128 paired fresh Gaussian inputs of 128 tokens each. Intervals resample whole sequences and condition on these checkpoints. Strict GPT2-large GenPPL uses source-clean decoding and the repository's EOS mask.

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
