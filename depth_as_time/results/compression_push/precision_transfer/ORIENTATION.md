# Transposed four-bit groups at the transition MLP

Within the pretrained LM1B checkpoint, changing only the grouping axis at the two block-6 MLP matrices recovered 85.7% of the teacher-token agreement gained by switching those matrices to eight bits. The same intervention at OWT block 4 gave a near-zero agreement difference against uniform Q4. Both comparisons keep every attention, MLP and vocabulary parameter and use full-length paired Gaussian input.

## Independent orientation test

Discovery evaluated transposed grouping on noise seed 60407 (32 LM1B and 6 OWT sequences). The confirmation used the original precision-transfer streams 60401 and 60402. Those streams had previously evaluated uniform and peak-Q8 controls. The transposed candidate was newly forwarded on both. Cached native IDs and the original controls were reused, with exact per-sequence reproduction of the reference agreements. Teacher log probabilities were unavailable for confirmation KL.

| Dataset | Sequences × length | Uniform Q4 | Transposed peak Q4 | Peak Q8 | Transposed minus uniform, pp | Transposed minus peak Q8, pp |
|---|---:|---:|---:|---:|---:|---:|
| LM1B | 128 × 128 | 52.89% | 70.84% | 73.84% | +17.96 [+17.03, +18.92] | -3.00 [-3.58, -2.41] |
| OWT | 24 × 1024 | 63.68% | 63.48% | 65.05% | -0.20 [-0.59, +0.15] | -1.57 [-2.00, -1.16] |

Intervals use 10,000 paired, whole-sequence bootstrap replicates stratified by noise seed and condition on the checkpoint. On the separate discovery stream, mean teacher KL for uniform / transposed / peak-Q8 was 2.976 / 1.140 / 0.921 on LM1B and 1.263 / 1.261 / 1.160 on OWT.

## Export and verification

The two selected weight matrices are transposed before forming contiguous 64-value groups. Each group still uses one FP16 scale and four-bit codes. The loader restores native matrix layout before dense evaluation. We checked the loaded selected matrices against an independent `roundtrip(W.T, 4).T` calculation, and both packed tensors and decoded weights for every unchanged matrix against the original uniform archive. Both exports are independent, complete one-step artifacts. The measured byte differences with uniform files come entirely from the headers.

| Dataset | Uniform bytes | Transposed bytes | Peak Q8 bytes | Transposed file SHA-256 |
|---|---:|---:|---:|---|
| LM1B | 70,815,968 | 70,816,040 | 73,175,344 | `5d705f3329b09e4b89c8f721a5327ca3ce84ffabc3c4b6873a63bb4c49a58ea2` |
| OWT | 86,999,488 | 86,999,568 | 89,358,864 | `bbc5866ee3e20d52a91c311635836f261b465040d9ad028bf2f185ce798644b1` |

[LM1B export](LM1B/transposed_q4.safetensors) · [LM1B per-sequence evaluation](LM1B/transposed_confirm.json) · [LM1B token IDs](LM1B/transposed_tokens.npz)

[OWT export](OWT/transposed_q4.safetensors) · [OWT per-sequence evaluation](OWT/transposed_confirm.json) · [OWT token IDs](OWT/transposed_tokens.npz)

Call `load_weights(path)` and `forward(weights, noise)` from `depth_as_time.packed_fmlm` to run a packed model. Existing version-one artifacts retain their original row grouping. Version-two metadata names the matrices whose stored shapes and packing order are transposed. The serialized code payload is reduced relative to FP32; the validated CPU forward unpacks weights once and uses dense matrix products.

To verify the files and repeat the paired experiment from the repository root using the existing CPU Torch environment:

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
/ddn/scratch/nyu/awg4562/envs/i1check/bin/python -m depth_as_time.confirm_transposed_q4 LM1B
/ddn/scratch/nyu/awg4562/envs/i1check/bin/python -m depth_as_time.confirm_transposed_q4 OWT
```
