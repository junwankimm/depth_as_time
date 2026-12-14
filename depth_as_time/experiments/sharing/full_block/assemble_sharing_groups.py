"""Group the regenerated weight-sharing tokens for distributional scoring (MMD, entropy, distinct-2).

genppl_protocol_rescore.py writes one `<run>_tokens.npz` per model (3 x 1,024 inputs, CUDA seeds
1-3). This script packs them into four files, each holding the release as `native` plus two
students, so score_samples.py can report paired contrasts to the release. Token values are copied
unchanged (cast to int64, the dtype of the archived groups).
"""
import argparse
from pathlib import Path

import numpy as np

GROUPS = [
    ["lm1b_tied1_K12", "lm1b_tied2_split_K12"],
    ["lm1b_tied2_alt_K12", "lm1b_tied_struct_K12_g2b6"],
    ["lm1b_tied_struct_K12_g3", "lm1b_untied_K4"],
    ["lm1b_tied_struct_K12_g2b6_s1", "lm1b_tied_struct_K12_g2b6_s2"],
]


def find(rescore_dir, run):
    """Locate `<run>_tokens.npz` in any rescore_* subdirectory."""
    paths = sorted(Path(rescore_dir).glob(f"rescore_*/{run}_tokens.npz"))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one {run}_tokens.npz under {rescore_dir}, found {paths}")
    return paths[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rescore-dir", type=Path, required=True,
                   help="genppl_stage_a.sbatch job directory containing rescore_0..2")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    load = lambda run: np.load(find(a.rescore_dir, run))["tokens"].astype(np.int64)  # noqa: E731
    native = load("teacher")
    for g, runs in enumerate(GROUPS):
        np.savez(a.out / f"group{g}_tokens.npz", native=native, **{r: load(r) for r in runs})
        print("group", g, ["native", *runs], flush=True)


if __name__ == "__main__":
    main()
