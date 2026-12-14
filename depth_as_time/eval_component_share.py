"""Fresh-noise evaluation of component-sharing checkpoints using existing quality metrics."""
import argparse
import json
import os
from pathlib import Path


def checked_metadata(manifest, checkpoint):
    from depth_as_time.component_share import validate_resume
    def normalize(values):
        defaults = {'anchor_init': 'own', 'anchor_source': None}
        if 'hidden_weight' in manifest or 'hidden_weight' in checkpoint:
            defaults['hidden_weight'] = 1.0
        return {**defaults, **values}
    expected, actual = normalize(manifest), normalize(checkpoint)
    validate_resume(expected, actual)
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--variants', default='all,anchor5,anchor6,anchor7')
    p.add_argument('--checkpoint-name', default='last.pt', help='Named checkpoint within each variant directory')
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261103)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--quality', action='store_true', help='existing GPT2-large generative PPL and entropy')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run GPU evaluation inside Slurm')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'depth_as_time'))
    import numpy as np
    import torch
    import transformers
    from depth_as_time import lens
    from depth_as_time.component_share import ComponentShared, batch_sizes, parameter_counts, parse_variants
    from depth_as_time.probe_onestep import GenPPL, unigram_entropy
    variants = parse_variants(a.variants)
    for variant in variants:
        tokens_path = a.out.with_name(a.out.stem + '_' + variant + '.npz')
        if tokens_path.exists():
            raise FileExistsError(tokens_path)
    metadata = {v: json.loads((a.run / v / 'metadata.json').read_text()) for v in variants}
    teacher_names = {m['teacher'] for m in metadata.values()}
    if len(teacher_names) != 1:
        raise ValueError('All runs must use the same teacher')
    if any(m['fold_batch_size'] != a.batch_size for m in metadata.values()):
        raise ValueError('Use the original folding batch size for numerically matched evaluation')
    teacher = lens.load_backbone(teacher_names.pop(), 'cuda').eval().requires_grad_(False)
    length, vocab = int(teacher.config.model.length), int(teacher.vocab_size)
    tokenizer_name = str(teacher.config.data.tokenizer_name_or_path)
    # The local cache uses the canonical organization-qualified BERT name.
    if tokenizer_name == 'bert-base-uncased':
        tokenizer_name = 'google-bert/bert-base-uncased'
    elif tokenizer_name == 'gpt2':
        tokenizer_name = 'openai-community/gpt2'
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True) if a.quality else None
    gen = GenPPL('openai-community/gpt2-large', 'cuda', batch_size=8) if a.quality else None

    def batches():
        g = torch.Generator(device='cuda').manual_seed(a.seed)
        for size in batch_sizes(a.n, a.batch_size):
            z = torch.randn(size, length, vocab, device='cuda', generator=g)
            if size < a.batch_size:
                z = torch.cat([z, z[-1:].expand(a.batch_size - size, -1, -1)], 0)
            yield z, size

    def quality(ids):
        values = {'entropy': unigram_entropy(ids)}
        if gen is not None:
            values['gen_ppl'] = gen(tokenizer.batch_decode(ids), length)
        return values

    result = {'args': {**vars(a), 'run': str(a.run), 'out': str(a.out)},
              'protocol': 'fixed fresh noise; per-sequence agreement/KL; existing repo GPT2-large PPL protocol',
              'tokenizer': tokenizer_name,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'models': {}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        teacher_ids = torch.cat([lens.model_logprobs(teacher, z, 0., 1.)[:size].argmax(-1).cpu()
                                 for z, size in batches()])
        result['teacher'] = {**quality(teacher_ids), 'parameters': parameter_counts(teacher)}
        for v in variants:
            ck = torch.load(a.run / v / a.checkpoint_name, map_location='cpu', weights_only=False)
            checked = checked_metadata(metadata[v], ck['metadata'])
            student = ComponentShared(teacher, v, donor=ck['metadata']['donor'],
                                      anchor_init=ck['metadata'].get('anchor_init', 'own'),
                                      anchor_source=ck['metadata'].get('anchor_source'),
                                      fold_batch_size=ck['metadata']['fold_batch_size'])
            params = {n: q for n, q in student.named_parameters() if q.requires_grad}
            if set(params) != set(ck['trainable']):
                raise ValueError('Checkpoint architecture mismatch')
            for name, param in params.items():
                param.copy_(ck['trainable'][name])
            kl, agree, ids = [], [], []
            for z, size in batches():
                ref, got = lens.model_logprobs(teacher, z, 0., 1.)[:size], student(z)[:size]
                kl.extend((ref.exp() * (ref - got)).sum(-1).mean(-1).cpu().tolist())
                agree.extend((ref.argmax(-1) == got.argmax(-1)).float().mean(-1).cpu().tolist())
                ids.append(got.argmax(-1).cpu())
            ids = torch.cat(ids)
            r = {'step': ck['step'], 'training_seed': ck['metadata']['seed'],
                 'donor': checked['donor'], 'anchor_init': checked['anchor_init'],
                 'anchor_source': checked['anchor_source'], 'teacher': checked['teacher'],
                 'fold_batch_size': checked['fold_batch_size'],
                 'hidden_weight': checked.get('hidden_weight', 1.0),
                 'agreement': float(np.mean(agree)), 'kl': float(np.mean(kl)),
                 'per_sequence_agreement': agree, 'per_sequence_kl': kl,
                 'parameters': parameter_counts(student), **quality(ids)}
            result['models'][v] = r
            np.savez_compressed(a.out.with_name(a.out.stem + '_' + v + '.npz'),
                                student_tokens=ids.numpy(), teacher_tokens=teacher_ids.numpy())
            print(v, {k: val for k, val in r.items() if not k.startswith('per_sequence')}, flush=True)
            del student, params, ck
            torch.cuda.empty_cache()
    with a.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(a.out, flush=True)


if __name__ == '__main__':
    main()
