# Fixed paired late-MLP preservation check — authorized3k protocol

A single fixed pair is justified as a small practical quality check after native6's 30k→60k PPL plateau. It should not become another slot search, and terminal exceptions are prior art. The test asks whether preserving the inherited final MLP improves this compression recipe more than preserving the already selected frozen-KL importance rival.

## Exactly two cells

Both retain all twelve independently trainable native attention sets, per-slot norms/modulation, frozen boundaries, donor5 MLP sharing, and the existing own6 MLP. Add one independently trainable inherited MLP:

- **6+11:** own11 at the final slot; donor5 at the other ten MLP applications.
- **6+0:** own0 at the initial slot; donor5 at the other ten applications. Slot0 is the existing largest-frozen-donor-KL rival, with no new ranking.

Each has three unique MLPs: donor5, own6, and own11/0. Actual teacher safetensor headers confirm every relevant MLP has 4,722,432 parameters. Therefore both cells have **89,762,618 total / 42,552,576 trainable parameters**, exactly 4,722,432 more than the current two-MLP cell. No attention, width, depth, head, adapter, or time-conditioning change is needed.

## Authorized execution

Use one isolated wrapper over the frozen native-attention constructor, replace exactly one extra `.mlp` with a deep copy of its teacher source, and explicitly make the block parameters trainable. No shared module changes. Dedicated metadata records both exceptions and all twelve assignments; the ordinary anchor loader should reject it.

Before training, check exact common initial attention/donor5/own6 tensors across the pair; exact own11/0 sources; three distinct MLP objects with 10/1/1 occurrences; unchanged per-slot norms/modulation and frozen boundaries; the parameter counts above; fold-batch equivalence; and an actual tiny uninterrupted-versus-restored Adam/RNG trajectory. This catches the specific risk that copying from a frozen teacher accidentally freezes the added MLP.

Train **exactly 3,000 updates per arm from the original teacher-derived initialization**, seed1, batch8, Adam1e-4, gradient clip1, hidden-hint1 plus endpoint-KL1, with identical Gaussian training streams. No continuation from the already trained native6 checkpoint: that would introduce an inherited-optimization advantage relative to the original 3k baseline. Keep atomic last every1k and immutable3k endpoints; evaluate only the fixed endpoints. No automatic10k continuation.

Compare the pair first; also include the existing native6-only 3k checkpoint as a lower-capacity reference. Use identical evaluation noise and exact teacher-array gates. Primary measures are original-token fidelity and endpoint KL. Source-clean PPL must be accompanied by entropy/repetition and fixed feature-distribution metrics: the native7/0 controls already show why lower PPL alone can mislead. A single n1024 quality/feature pass for both arms and the existing 3k baseline can reuse original B/C and real-reference caches. Preserve B-as-P orientation, MAUVE25 primary and26/27 variation, and the existing independent U-MMD estimator. Any later fresh-noise confirmation must use a fixed comparison, not select a checkpoint or slot.

## Cost and decision rule

Observed two-MLP training steps span roughly .04–.065s across allocations. With the extra 4.72M trainable parameters, budget conservatively **.055–.075s/update**: 330–450s for both 3k arms, plus loading/checkpoint overhead. One **12-minute, one-GPU** training cap should suffice after a measured smoke; a separate **3-minute** quality/feature cap and **2-minute** smoke give a total cap of .283 GPU-hours, with expected use about .15–.20 GPU-hours. Three-MLP Adam checkpoints should be about .51GB each, checked from the actual serialized smoke. Final-only archival plus atomic resume bounds added persistent training states conservatively near2GB for the pair plus atomic temporary and smoke snapshots; do not delete existing checkpoints.

Advance beyond3k only after inspecting finite training, the prespecified paired fidelity/KL contrast, and independent preservation/real-reference metrics. A favorable PPL result alone is insufficient. Three-thousand-update failure can reflect adaptation time; it does not prove the architecture incapable, but it does not authorize a sweep or longer training automatically.

## What remains confounded

Equal capacity controls the extra parameter budget between 6+11 and6+0. It does **not** separate inherited source identity from recipient location, final-head coadaptation, initialization advantage, or the layerwise hint objective's preference for native final states. The existing frozen-KL winner0 was selected before adding own6; it need not be the strongest conditional rival in the new three-MLP model. Comparisons to the smaller native6-only cell also change capacity. One training-noise seed and this outcome-motivated repair hypothesis limit generalization. Even a positive result supports practical inherited-component compatibility, not a causal late-repair phase, intrinsic terminal-layer necessity, or a new sharing architecture.

Actual smoke222719 passed both cells: source/count/fold and bitwise8-versus3+5 weights/Adam/RNG. Serialized Adam checkpoint510.72MB; warm updates~.05s. Scratch headroom before smoke~94GiB. Train cap12minutes, source archive `results/continuation_20261103/native_attention_repair_source`.

Authorized fullpair training job222720 has12min cap. Threecell generation/source-cleanPPL/features use4min evaluation cap (parent-authorized allowance for all three n1024 rows). Both preserve original A20261117/B20261223/C20261111 and native128 feature protocol. CPU independent MMD/MAUVE and real-reference scoring follow without further GPU training. Initial own11 hiddenloss399.04 resembles existing native6-only399.46; own0 starts3.11 (existing own0-only3.26). This inherited early-state stabilization is documented, not equalized away.

Completed at the fixed3k endpoints. Results and limitations: [NATIVE_ATTENTION_REPAIR_RESULTS.md](NATIVE_ATTENTION_REPAIR_RESULTS.md). No10k extension launched. Actual GPUcost .1625allocatedhours, including smoke/train/fullquality.

A subsequently authorized paired exact3→10k adaptation-budget check also completed, with original3k results preserved. Final10k results and all reference conventions are in the same results note. No30k continuation authorized or launched. IncrementalGPUcost.225allocatedhours; totalrepairprotocolthrough10k.3875GPUhours.
