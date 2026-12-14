"""Nominate a native block from its generator's depthwise token predictions.

Input traces have shape [embedding + successive block outputs, sequence, position].
A token commits at the earliest depth from which all predictions equal its final ID.
Depth zero and ties can yield no block nomination. Only NumPy is needed for saved
traces. The optional CPU collector uses the repository's native DIT attention path.
"""
import argparse
import json
from pathlib import Path

import numpy as np


SPECIAL_IDS = {"LM1B": (0, 100, 101, 102, 103), "OWT": (50256, 50257)}


def per_sequence_histograms(traces, special_ids=()):
    tokens = np.asarray(traces)
    if tokens.ndim == 2:
        tokens = tokens[:, None, :]
    if tokens.ndim != 3 or len(tokens) < 2 or min(tokens.shape[1:]) == 0:
        raise ValueError("Expect [depth, sequence, position] with an input and at least one block")
    if tokens.dtype.kind not in "ui" or (tokens.dtype.kind == "i" and np.min(tokens) < 0):
        raise ValueError("Token IDs must be nonnegative integers")
    layers, sequences, _ = tokens.shape
    final = tokens[-1]
    commit = np.zeros(final.shape, dtype=np.intp)
    # At the final readout the ID always matches; the last preceding mismatch
    # determines the first permanently correct readout.
    for d in range(layers - 1):
        commit[tokens[d] != final] = d + 1
    counts = {}
    special_ids = tuple(special_ids)
    for label, valid in (("non_special", ~np.isin(final, special_ids)),
                         ("all_tokens", np.ones_like(final, dtype=bool))):
        encoded = commit + np.arange(sequences)[:, None]*layers
        histogram = np.bincount(encoded[valid], minlength=sequences*layers).reshape(sequences,layers)
        # Churn is the fraction changing from the immediately preceding readout.
        # The positions and denominator are common across blocks, so counts suffice.
        changed = np.stack([((tokens[d] != tokens[d-1]) & valid).sum(1) for d in range(1,layers)], axis=1)
        counts[label] = (histogram, changed)
    return counts


def nominate(counts, first_depth):
    counts = np.asarray(counts)
    winners = np.flatnonzero(counts == counts.max()) + first_depth
    if counts.max() == 0:
        return {"peak_depth": None, "peak_slot": None, "tied_depths": [], "status": "no_support"}
    if len(winners) > 1:
        return {"peak_depth": None, "peak_slot": None, "tied_depths": winners.tolist(), "status": "tie"}
    depth = int(winners[0])
    return {"peak_depth": depth, "peak_slot": depth-1 if depth else None,
            "tied_depths": [], "status": "nominated" if depth else "input_peak"}


def select_commitment_slot(traces, special_ids=()):
    """Return the non-special primary nomination and its all-token sensitivity."""
    special_ids = tuple(special_ids)
    rows = per_sequence_histograms(traces, special_ids)
    output = {"special_ids_excluded": list(map(int, special_ids)), "depth_zero": "input embedding",
              "rule": "Unique maximum including depth zero; ties, empty evidence and input-depth peaks give no block."}
    for name, (commits, churn) in rows.items():
        counts = commits.sum(0)
        changes = churn.sum(0)
        n = int(counts.sum())
        output[name] = {**nominate(counts, 0), "n_sequences": len(commits), "n_positions": n,
                        "commit_counts_by_output_depth": counts.tolist(),
                        "commit_fraction_by_output_depth": (counts/n).tolist() if n else [None]*len(counts),
                        "adjacent_churn": {**nominate(changes, 1), "counts_by_block": changes.tolist(),
                                          "fraction_by_block": (changes/n).tolist() if n else [None]*len(changes)}}
    return output


def collect_native_traces(model_dir, sequences, seed):
    """Generate the released native, noncausal one-step (0,1) CPU readouts."""
    if sequences < 1:
        raise ValueError('Sequence count must be positive')
    import torch
    from depth_as_time.eval_joint_mlp_donors_cpu import load_native
    from depth_as_time.collect_referee_control import evaluate
    model = load_native(model_dir)
    if model.causal or model.is_di4c or model.sigma_map_prime is None:
        raise ValueError("Native collection requires a noncausal FMLM with an interval conditioning head")
    generator = torch.Generator().manual_seed(seed)
    traces = []
    with torch.inference_mode():
        for _ in range(sequences):
            z = torch.randn(1, model.config.model.length, model.vocab_size, generator=generator)
            lp, trace = evaluate(model, z, 0., 1., trace=True)
            np.testing.assert_array_equal(trace[:, -1], lp.argmax(-1).numpy())
            traces.append(trace[0].astype(np.int32))
    return np.stack(traces, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--traces", type=Path, help="NPY or NPZ of native argmax IDs")
    source.add_argument("--model-dir", type=Path, help="Local released model directory (CPU)")
    parser.add_argument("--key", default="traces", help="NPZ key for argmax IDs")
    parser.add_argument("--depth-axis", type=int, choices=(0,1), default=0, help="0 for D,N,L; 1 for N,D,L")
    mask = parser.add_mutually_exclusive_group(required=True)
    mask.add_argument("--dataset", choices=SPECIAL_IDS, help="Released tokenizer special-token convention")
    mask.add_argument("--special-ids", nargs="*", type=int, help="Explicit special IDs; bare flag includes all IDs")
    parser.add_argument("--sequences", type=int, default=8, help="Native CPU samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, help="Write JSON here; otherwise print it")
    parser.add_argument("--save-traces", type=Path, help="Write newly collected [D,N,L] argmax IDs as NPZ")
    args = parser.parse_args()
    special_ids = SPECIAL_IDS[args.dataset] if args.dataset else args.special_ids
    if args.model_dir:
        import contextlib
        import os
        import sys
        if args.threads < 1:
            parser.error("--threads must be positive")
        if args.dataset:
            config = json.loads((args.model_dir/'config.json').read_text())
            name = config["config"]["data"]["tokenizer_name_or_path"].split("/")[-1]
            expected = {"LM1B": "bert-base-uncased", "OWT": "gpt2"}[args.dataset]
            if name != expected:
                parser.error(f"Checkpoint tokenizer {name!r} does not match {args.dataset}")
        cpus = sorted(os.sched_getaffinity(0))[:args.threads]
        os.sched_setaffinity(0, cpus)
        os.environ.update(OMP_NUM_THREADS=str(len(cpus)), OMP_THREAD_LIMIT=str(len(cpus)), GOMP_SPINCOUNT='0')
        import torch
        torch.set_num_threads(len(cpus))
        with contextlib.redirect_stdout(sys.stderr):
            traces = collect_native_traces(args.model_dir,args.sequences,args.seed)
        if args.save_traces:
            with args.save_traces.open('xb') as stream:
                np.savez_compressed(stream,traces=traces)
    else:
        if args.save_traces:
            parser.error("--save-traces requires --model-dir")
        if args.traces.suffix.lower() == ".npz":
            with np.load(args.traces, allow_pickle=False) as archive:
                traces = archive[args.key]
        else:
            traces = np.load(args.traces, allow_pickle=False)
        traces = np.moveaxis(traces,args.depth_axis,0)
    result = select_commitment_slot(traces,special_ids)
    if args.model_dir:
        result['sampling'] = {'model_dir':str(args.model_dir),'seed':args.seed,'n':args.sequences,
                              'backend':'native CPU custom SDPA','query':[0,1]}
    content = json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.out:
        with args.out.open('x') as stream:
            stream.write(content)
    else:
        print(content,end='')


if __name__ == '__main__':
    main()
