"""Explicit objective switch in a NEW run, preserving weights, Adam, RNG and step.

The source checkpoints remain untouched. This intentionally changes one scientific
setting and records its provenance, instead of allowing ordinary resume to change it.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def fork_payload(payload, hidden_weight):
    if not math.isfinite(hidden_weight) or hidden_weight < 0:
        raise ValueError('hidden_weight must be finite and nonnegative')
    return {**payload, 'metadata': {**payload['metadata'], 'hidden_weight': hidden_weight}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--checkpoint-name', default='checkpoint_step30000.pt')
    p.add_argument('--variants', default='anchor6,anchor7')
    p.add_argument('--hidden-weight', type=float, default=0.)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import torch
    from depth_as_time.component_share import parse_variants, write_json
    from depth_as_time.eval_component_share import checked_metadata
    if a.out.exists():
        raise FileExistsError(a.out)
    source_args = json.loads((a.source / 'args.json').read_text())
    variants = parse_variants(a.variants)
    if not set(variants).issubset(parse_variants(source_args['variants'])):
        raise ValueError('Fork variants are absent from the source experiment')
    if not math.isfinite(a.hidden_weight) or a.hidden_weight < 0:
        raise ValueError('Invalid hidden weight')
    source_files = {v: a.source / v / a.checkpoint_name for v in variants}
    if any(not f.is_file() for f in source_files.values()):
        raise ValueError('Every named source checkpoint must exist')
    a.out.mkdir(parents=True)
    write_json(a.out / 'args.json', {**source_args, 'variants': a.variants,
                                   'hidden_weight': a.hidden_weight, 'out': str(a.out), 'resume': False})
    provenance = {'protocol': 'Intentional objective fork; all trainable weights, Adam state, noise RNG, '
                             'step and prior curve preserved. Frozen components reconstruct from the same '
                             'original checkpoint. Only hidden-loss weight changes; ordinary resume '
                             'continues to reject that change.', 'variants': {}}
    for variant, source in source_files.items():
        payload = torch.load(source, map_location='cpu', weights_only=False)
        manifest = json.loads((a.source / variant / 'metadata.json').read_text())
        checked_metadata(manifest, payload['metadata'])
        forked = fork_payload(payload, a.hidden_weight)
        directory = a.out / variant
        directory.mkdir()
        torch.save(forked, directory / 'last.pt')
        write_json(directory / 'metadata.json', forked['metadata'])
        write_json(directory / 'curve.json', forked['curve'])
        provenance['variants'][variant] = {
            'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'switch_after_step': payload['step'],
            'old_hidden_weight': payload['metadata'].get('hidden_weight', 1.0),
            'new_hidden_weight': a.hidden_weight,
            'initial_fork_sha256': hashlib.sha256((directory / 'last.pt').read_bytes()).hexdigest()}
        del payload, forked
    write_json(a.out / 'objective_fork.json', provenance)
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
