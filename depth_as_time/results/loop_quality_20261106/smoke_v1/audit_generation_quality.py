"""Score archived generations with explicit EOS/padding masks and sequence uncertainty.

Retain the historical repo score beside the strict score; do not silently replace
published numbers. Text decoding and GPT2 truncation follow the existing protocol.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def valid_targets(ids, attention, eos, initial_bos=None):
    ids, attention = np.asarray(ids), np.asarray(attention, dtype=bool)
    if ids.ndim != 2 or ids.shape != attention.shape:
        raise ValueError('ids and attention must have identical batch x length shapes')
    is_eos = ids == eos
    if initial_bos is not None:
        bos = np.asarray(initial_bos, dtype=bool)
        if bos.shape != (len(ids),) or np.any(bos & ~is_eos[:, 0]):
            raise ValueError('Explicit initial BOS must identify an actual scorer EOS at position zero')
        is_eos[bos, 0] = False
    prior_eos = np.cumsum(is_eos, axis=1) - is_eos
    return (attention & (prior_eos == 0))[:, 1:]


def aggregate_ppl(nll, count):
    nll, count = np.asarray(nll, dtype=float), np.asarray(count, dtype=float)
    if nll.shape != count.shape or count.sum() <= 0:
        raise ValueError('Need matching arrays with positive total token count')
    rng = np.random.default_rng(20261117)
    ix = rng.integers(0, len(nll), (3000, len(nll)))
    lengths = count[ix].sum(1)
    samples = np.exp(nll[ix].sum(1)[lengths > 0] / lengths[lengths > 0])
    return {'ppl': float(np.exp(nll.sum() / count.sum())),
            'sequence_bootstrap_ci95': np.quantile(samples, [.025, .975]).tolist(),
            'n_tokens': int(count.sum()), 'per_sequence_nll': nll.tolist(),
            'per_sequence_count': count.tolist()}


def paired_ppl_ratio(model, reference):
    n, c = (np.asarray(model['per_sequence_' + k], dtype=float) for k in ('nll', 'count'))
    rn, rc = (np.asarray(reference['per_sequence_' + k], dtype=float) for k in ('nll', 'count'))
    if n.ndim != 1 or any(x.shape != n.shape for x in (c, rn, rc)) or min(c.sum(), rc.sum()) <= 0:
        raise ValueError('Paired sequences and positive total counts required')
    ix = np.random.default_rng(20261117).integers(0, len(n), (3000, len(n)))
    nc, nr = c[ix].sum(1), rc[ix].sum(1)
    valid = (nc > 0) & (nr > 0)
    ratios = np.exp(n[ix].sum(1)[valid] / nc[valid] - rn[ix].sum(1)[valid] / nr[valid])
    return {'ratio': float(np.exp(n.sum() / c.sum() - rn.sum() / rc.sum())),
            'sequence_bootstrap_ci95': np.quantile(ratios, [.025, .975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--text-protocol', choices=['legacy', 'source_clean'], default='legacy',
                   help='Original decoding or complete wrapped chunk with source specials removed')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU scoring requires Slurm')
    if a.out.exists():
        raise FileExistsError(a.out)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import torch.nn.functional as F
    import transformers
    from depth_as_time.probe_onestep import GenPPL
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    d = json.loads(a.evaluation.read_text())
    source_tok = transformers.AutoTokenizer.from_pretrained(d['tokenizer'], local_files_only=True)
    scorer = GenPPL('openai-community/gpt2-large', 'cuda', batch_size=8)
    tokens = {}
    for variant in d['models']:
        with np.load(a.evaluation.with_name(a.evaluation.stem + '_' + variant + '.npz')) as arr:
            tokens[variant] = arr['student_tokens']
            if 'teacher' not in tokens:
                tokens['teacher'] = arr['teacher_tokens']
            elif not np.array_equal(tokens['teacher'], arr['teacher_tokens']):
                raise ValueError('Archived teacher tokens differ across models')
    result = {'source_evaluation': str(a.evaluation), 'text_protocol': a.text_protocol,
              'slurm_job_id': os.environ['SLURM_JOB_ID'],
              'protocol': 'Repo truncation; legacy text uses original decoding, source_clean changes text. '
                          'The legacy field denotes the legacy MASK on the selected text protocol. '
                          'Strict mask keeps real first EOS, '
                          'excludes later targets and padding. Legacy score retained for comparison. '
                          'Initial source BOS is not termination when BOS=EOS. Bootstrap whole sequences. '
                          'source_clean preserves complete wrapped chunks, removes source specials, '
                          'and reports their fraction; it is a separate metric, not a replacement.', 'models': {}}
    with torch.no_grad():
        for name, ids in tokens.items():
            texts = source_tok.batch_decode(ids, skip_special_tokens=a.text_protocol == 'source_clean')
            encoded = scorer.tok(texts, return_tensors='pt',
                                 return_token_type_ids=False, padding=True, truncation=True,
                                 max_length=ids.shape[1])
            x_all, attention = encoded['input_ids'], encoded['attention_mask']
            initial_bos = None
            if (a.text_protocol == 'legacy' and source_tok.bos_token_id is not None
                    and source_tok.bos_token_id == source_tok.eos_token_id):
                initial_bos = ids[:, 0] == source_tok.bos_token_id
            strict = valid_targets(x_all.numpy(), attention.numpy(), scorer.tok.eos_token_id,
                                   initial_bos=initial_bos)
            eos = x_all.numpy() == scorer.tok.eos_token_id
            legacy = ((np.cumsum(eos, axis=1) == 1) | ~eos)[:, 1:]
            nlls = []
            for start in range(0, len(ids), 8):
                x = x_all[start:start + 8].cuda()
                m = attention[start:start + 8].cuda()
                logits = scorer.model(x, attention_mask=m)[0]
                nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:], reduction='none')
                nlls.append(nll.cpu().numpy())
            nll = np.concatenate(nlls)
            quality = {k: aggregate_ppl((nll * mask).sum(1), mask.sum(1))
                       for k, mask in [('strict', strict), ('legacy', legacy)]}
            repeated, lengths, all_bigrams = [], [], set()
            total_bigrams = 0
            for index, (row, attn) in enumerate(zip(x_all.numpy(), attention.numpy())):
                seq = row[attn.astype(bool)].tolist()
                if initial_bos is not None and initial_bos[index]:
                    seq = seq[1:]
                if scorer.tok.eos_token_id in seq:
                    seq = seq[:seq.index(scorer.tok.eos_token_id)]
                pairs = list(zip(seq[:-1], seq[1:]))
                lengths.append(len(seq))
                repeated.append(1 - len(set(pairs)) / len(pairs) if pairs else 0.)
                all_bigrams.update(pairs)
                total_bigrams += len(pairs)
            quality.update(mean_gpt2_length=float(np.mean(lengths)),
                           source_special_fraction=float(np.isin(ids, source_tok.all_special_ids).mean()),
                           mean_repeated_bigram_fraction=float(np.mean(repeated)),
                           corpus_distinct2=len(all_bigrams) / max(total_bigrams, 1),
                           per_sequence_repeated_bigram_fraction=repeated)
            original = d['teacher'] if name == 'teacher' else d['models'][name]
            quality['reported_legacy_ppl'] = original.get('gen_ppl')
            if a.text_protocol == 'legacy' and quality['reported_legacy_ppl'] is not None and not np.isclose(
                    quality['legacy']['ppl'], quality['reported_legacy_ppl'], rtol=2e-5):
                raise RuntimeError(f'Legacy score reproduction failed for {name}')
            result['models'][name] = quality
            print(name, 'strict/legacy', quality['strict']['ppl'], quality['legacy']['ppl'],
                  'repeat2', quality['mean_repeated_bigram_fraction'], flush=True)
    result['paired_ppl_ratio_to_teacher'] = {
        name: {mask: paired_ppl_ratio(value[mask], result['models']['teacher'][mask])
               for mask in ('strict', 'legacy')}
        for name, value in result['models'].items() if name != 'teacher'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
