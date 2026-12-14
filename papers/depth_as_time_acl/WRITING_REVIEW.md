# Storyline review

The draft reads as a set of probes followed by two methods, with the introduction making the methods the easiest results to remember. The main contribution is the analysis of what the FMLM predicts within one evaluation. Its readouts approach its own endpoint, native confidence peaks and then softens with a checkpoint-specific scale caveat, and token choices settle in cohorts. The teacher-time controls qualify what that progression means. Guidance and sharing then put different observations to use. Guidance uses score changes after late reference depths. Sharing uses the largest transition in token choices to nominate a block.

## Writing priorities

1. **Abstract.** The four analysis findings need to read as one account of the trajectory. The current abstract omits the commitment finding as a result in its own right and closes with application statistics that compete for attention.
2. **Introduction.** Give the central question room to develop. Explain why progress toward a model's own endpoint and correspondence with a teacher solver are distinct empirical questions before previewing guidance and sharing.
3. **Analysis, endpoint and readout checks.** Explain what each definition measures before giving notation. State the relative timing of the two models' progress before reporting halfway values. Give the native and matched readouts distinct topic sentences so that the OWT caveat stays next to the claim it qualifies.
4. **Analysis, commitment and solver time.** Explain how persistent argmax choices complement entropy. Open the solver-time test with the lexical confound and make clear that the alignment and retrieval tests ask different questions.
5. **Guidance.** Separate the motivation for the fixed reference, the full sweep, the fresh comparisons, and the update controls. Keep the LM1B two-step comparison in view while making the OWT exception and the limits of entropy as a reference-selection rule easy to find.
6. **Sharing.** Lead with the nomination and the storage-matched result. Distinguish the all-position width allocation from the source-by-position controls, then use the compressed guidance result to connect back to the preceding section.
7. **Captions and appendix.** State what each display shows before listing protocols and move some secondary comparisons out of the running text. Break long reproducibility inventories into paragraphs organized around what each detail documents.
8. **Discussion.** Interpret the teacher-time and same-noise results together, then explain the distinct uses of late score changes and commitment cohorts. Keep the GenPPL-only scope of the link after compression explicit.

## Claims to flag for the authors

- **Readout softening and Limitations.** The Limitations sentence can be read as saying that all OWT entropy softening disappears after scale matching. The analysis reports a smaller entropy rise at a different minimum, while the short-query NLL reversal changes sign. The reported results and limitation are retained.
- **Guided versus two-step LM1B.** “Comparable” could be read as formal equivalence. The reported paired intervals support the paper's descriptive comparison, and the draft specifies no equivalence margin. The claim and intervals are retained.
- **Calibration and test splits.** The appendix says “Every selection is made on data disjoint from the reported evaluation,” but the paper also reports selection-sweep results and the archived strength analysis on overlapping inputs. The intended scope may be the fresh confirmation. The split claim and overlap disclosure are retained.
- **Late updates after compression.** “Alternating has no useful reference” is an absolute formulation beside a best reported ratio of $.991$. The criterion for usefulness is implicit here. The statement and its reported value are retained.
- **Guidance sweep and early-reference MMD.** The original description attributes the MMD decrease to higher diversity. The sweep reports their co-occurrence. Both observations are retained without asserting a causal explanation.

## Build note

The original source declared the bibliography style twice because `acl.sty` already selects `acl_natbib`. The revised source relies on the style file's declaration, which resolves the BibTeX error and preserves the bibliography.
