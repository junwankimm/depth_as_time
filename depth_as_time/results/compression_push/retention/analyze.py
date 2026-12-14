"""CPU audit of fixed 10k exceptions, baseline argmax repair, and lexical transfer."""
import hashlib
import json
import os
import string
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parents[1] / 'continuation_20261103'
SOURCES = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    SOURCES[str(path.relative_to(ARCHIVE) if path.is_relative_to(ARCHIVE) else path)] = digest(path)
    return json.loads(path.read_text())


def read_npz(path, sha=None):
    actual = digest(path)
    if sha and actual != sha:
        raise ValueError(path)
    SOURCES[str(path.relative_to(ARCHIVE))] = actual
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def matched(files):
    tokens = {}
    for name, filename in zip(('one', 'selected', 'neighbor'), files, strict=True):
        row = read_npz(ARCHIVE / (filename + '.npz'))
        if 'y' in tokens:
            np.testing.assert_array_equal(tokens['y'], row['teacher_tokens'])
        tokens['y'] = row['teacher_tokens']
        tokens[name] = row['student_tokens']
        if 'agreement' in row:
            np.testing.assert_allclose((tokens[name] == tokens['y']).mean(1), row['agreement'])
    return tokens


def inputs(dataset):
    if dataset == 'LM1B':
        small = matched([f'{directory}/eval_step10000' for directory in (
            'native_attention_no_exception_seed1/shared_mlp5', 'native_attention_seed1/mlp_anchor6',
            'native_attention_neighbor_seed1/mlp_anchor7')])
        full = matched(('no_exception_seed1_10000_n1024_shared_mlp5',
                        'native_attention_seed1_10000_n1024_mlp_anchor6',
                        'native_attention_neighbor_seed1_10000_n1024_mlp_anchor7'))
        for directory in ('native_attention_no_exception_seed1/shared_mlp5', 'native_attention_seed1/mlp_anchor6',
                          'native_attention_neighbor_seed1/mlp_anchor7'):
            meta = read_json(ARCHIVE / directory / 'eval_step10000.json')
            assert (meta['step'], meta['seed'], meta['n']) == (10000, 1000004, 128)
        for name, variant in (('no_exception', 'shared_mlp5'), ('native_attention', 'mlp_anchor6'),
                              ('native_attention_neighbor', 'mlp_anchor7')):
            meta = read_json(ARCHIVE / (name + '_seed1_10000_n1024.json'))
            model = meta['models'][variant]
            assert meta['args']['seed'] == 20261117 and model['training_seed'] == 1 and model['step'] == 10000
        return small, full, (1000004, 20261117)
    small = matched([f'owt_no_exception_matched_10000_{name}' for name in ('shared_mlp3', 'mlp_anchor4', 'mlp_anchor5')])
    meta = read_json(ARCHIVE / 'owt_no_exception_matched_10000.json')
    assert meta['args']['seed'] == 20261117 and all(m['training_seed'] == 1 and m['step'] == 10000 for m in meta['models'].values())
    meta = read_json(ARCHIVE / 'owt_one_mlp_preservation_seed20261229/summary.json')
    original = read_json(ARCHIVE / 'owt_preservation_generation_seed20261229/manifest.json')['sets']['original_a']
    full = {'y': read_npz(ARCHIVE / 'owt_preservation_generation_seed20261229/original_a.npz', original['sha256'])['tokens']}
    assert meta['training_seed'] == 1 and meta['step'] == 10000 and meta['generation_seed'] == 20261229
    for key, name in (('one', 'one_mlp_a'), ('selected', 'native_attention_a'), ('neighbor', 'native_neighbor_a')):
        row = meta['sets'][name]
        file = ARCHIVE / Path(row['tokens_path']).parent.name / Path(row['tokens_path']).name
        full[key] = read_npz(file, row['tokens_sha256'])['tokens']
        np.testing.assert_array_equal((full[key] == full['y']).mean(1), meta['metrics'][name]['agreement'])
    return small, full, (20261117, 20261229)


def vocab(dataset):
    hub = Path(os.environ['HF_HOME']) / 'hub'
    if dataset == 'LM1B':
        path = next((hub / 'models--google-bert--bert-base-uncased/snapshots').glob('*/vocab.txt'))
        labels = path.read_text().splitlines()
        special = {0, 100, 101, 102, 103}
    else:
        path = next((hub / 'models--openai-community--gpt2/snapshots').glob('*/vocab.json'))
        dictionary = read_json(path)
        labels = [None] * (len(dictionary) + 1)
        for word, index in dictionary.items():
            labels[index] = word
        labels[-1] = '[ADDED_MASK]'
        special = {50256, 50257}
    SOURCES[str(path)] = digest(path)
    classes, forms = [], []
    for i, token in enumerate(labels):
        plain = token.removeprefix('Ġ') if dataset == 'OWT' else token.removeprefix('##')
        english = plain.isascii() and plain.isalpha()
        if i in special:
            category = 'special'
        elif english:
            category = 'ASCII_letters'
        elif plain and all(c in string.punctuation for c in plain):
            category = 'ASCII_punctuation'
        elif plain.isascii() and plain.isdigit():
            category = 'ASCII_digits'
        else:
            category = 'other'
        classes.append(category)
        # Compare only full LM vocabulary stems with OWT space-delimited starts.
        # Further subword continuation may follow either token.
        allowed = (dataset == 'LM1B' and not token.startswith('##')) or (dataset == 'OWT' and token.startswith('Ġ'))
        forms.append(plain if allowed and english and plain.islower() else None)
    return labels, np.array(classes), forms


def fractions(y, one, selected, neighbor):
    a, b, n = one == y, selected == y, neighbor == y
    rescued = b & ~a
    lost = ~b & a
    return {
        'n': int(y.size), 'one_correct': int(a.sum()), 'selected_correct': int(b.sum()), 'neighbor_correct': int(n.sum()),
        'both_correct': int((a & b).sum()), 'both_wrong': int((~a & ~b).sum()), 'rescued': int(rescued.sum()),
        'lost': int(lost.sum()), 'net_pp': 100 * (rescued.sum() - lost.sum()) / y.size,
        'rescued_among_one_wrong': rescued.sum() / (~a).sum() if (~a).any() else None,
        'lost_among_one_correct': lost.sum() / a.sum() if a.any() else None,
        'selected_rescue_also_rescued_by_neighbor': int((rescued & n).sum()),
        'selected_loss_also_lost_by_neighbor': int((lost & ~n).sum()),
        'neighbor_only_rescue_where_one_wrong': int((~a & ~b & n).sum()),
        'both_wrong_same_prediction': int((~a & ~b & (one == selected)).sum()),
    }


def remap(y, one, size):
    # Unique counts per (baseline prediction, original token), no dense V x V table.
    encoded = one.ravel().astype('int64') * size + y.ravel()
    codes, counts = np.unique(encoded, return_counts=True)
    src, dst = np.divmod(codes, size)
    # Source, descending count, prefer identity on ties, then lower target ID.
    order = np.lexsort((dst, src != dst, -counts, src))
    source_sorted = src[order]
    first = np.r_[True, source_sorted[:-1] != source_sorted[1:]]
    table = np.arange(size)
    table[src[order[first]]] = dst[order[first]]
    return table


def rank(x):
    vals, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - .5 * (counts - 1))[inverse]


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and min(np.std(x), np.std(y)) > 0 else None


def analyze(dataset):
    small, full, seeds = inputs(dataset)
    assert not ({row.tobytes() for row in small['y']} & {row.astype(small['y'].dtype).tobytes() for row in full['y']})
    labels, classes, forms = vocab(dataset)
    size = len(labels)
    y, one, selected, neighbor = [full[k] for k in ('y', 'one', 'selected', 'neighbor')]
    a, b = one == y, selected == y
    result = {'seeds_discovery_evaluation': seeds, 'shapes': [list(small['y'].shape), list(y.shape)],
              'all': fractions(y, one, selected, neighbor), 'independent_discovery': fractions(**small)}
    bootstrap = np.random.default_rng(3663).integers(0, len(y), (2000, len(y)))
    def interval(values):
        return np.quantile(values[bootstrap].mean(1), [.025, .975]).tolist()
    one_accuracy = a.mean(1)
    result['net_pp_ci95_sequence'] = interval(100 * (b.mean(1) - one_accuracy))
    maps = {}
    for name, data in [('trained_on_independent_sequences', small), ('fitted_on_evaluation_upper_bound', full)]:
        table = remap(data['y'], data['one'], size)
        remapped = table[one]
        score = (remapped == y).mean(1)
        maps[name] = {'improvement_pp': 100*(score.mean() - a.mean()), 'fidelity': score.mean(),
                      'fraction_gain_over_one_explained': (score.mean()-a.mean())/(b.mean()-a.mean()),
                      'changed_input_types': int((table != np.arange(size)).sum()),
                      'fraction_positions_changed': (remapped != one).mean()}
        if name == 'trained_on_independent_sequences':
            maps[name]['improvement_ci95_pp'] = interval(100*(score-one_accuracy))
    result['argmax_lookup'] = maps
    def per_type(d):
        yy = d['y'].ravel()
        counts = np.bincount(yy, minlength=size)
        ac = np.bincount(yy[d['one'].ravel() == yy], minlength=size)
        bc = np.bincount(yy[d['selected'].ravel() == yy], minlength=size)
        return counts, ac, bc
    disc, train_a, train_b = per_type(small)
    obs, test_a, test_b = per_type(full)
    result['by_original_token_class'] = {}
    for group in np.unique(classes):
        keep = classes[y] == group
        if keep.any():
            result['by_original_token_class'][group] = fractions(y[keep], one[keep], selected[keep], neighbor[keep])
    result['frequency_quantities'] = {}
    for label, mask in [('unseen', disc == 0), ('1_to_4', (disc >= 1) & (disc <= 4)),
                        ('5_to_19', (disc >= 5) & (disc <= 19)), ('at_least_20', disc >= 20)]:
        keep = mask[y] & (classes[y] != 'special')
        if keep.any():
            result['frequency_quantities'][label] = fractions(y[keep], one[keep], selected[keep], neighbor[keep])
    # Discovery-ranked concentration compares common types and types with largest net counts.
    result['top_k_net_share'] = {}
    for k in [1, 10, 50, 100]:
        entry = {}
        for label, priority in [('most_frequent', disc), ('largest_net_count', train_b - train_a)]:
            idx = np.lexsort((np.arange(size), -priority))[:k]
            entry[label] = {'net_share':(test_b[idx]-test_a[idx]).sum()/(test_b-test_a).sum(),
                            'position_share': obs[idx].sum()/obs.sum(), 'lexemes': [labels[i] for i in idx[:10]]}
        result['top_k_net_share'][k] = entry
    result['replicate_type_gains'] = {}
    for cutoff in [10, 20, 50]:
        keep = (disc >= cutoff) & (obs >= cutoff) & (classes != 'special')
        dg = (train_b[keep] - train_a[keep]) / disc[keep]
        tg = (test_b[keep] - test_a[keep]) / obs[keep]
        result['replicate_type_gains'][cutoff] = {
            'types': int(keep.sum()), 'non_special_position_coverage': obs[keep].sum()/obs[classes != 'special'].sum(),
            'spearman_equal_type_gain':correlation(rank(dg),rank(tg)), 'positive_evaluation_gain_fraction': (tg > 0).mean(),
        }
    lexical = {f: (int(obs[i]), int(test_a[i]), int(test_b[i])) for i, f in enumerate(forms) if f}
    return result, lexical


def compare_lexical(lm, ow):
    out = {}
    for count in [10, 20, 50, 100]:
        common = sorted(k for k in lm.keys() & ow.keys() if min(lm[k][0],ow[k][0]) >= count)
        if len(common) < 4:
            continue
        arrays = [np.array([lookup[k] for k in common]) for lookup in (lm, ow)]
        gain = [rank((v[:, 2]-v[:, 1])/v[:,0]) for v in arrays]
        controls = np.column_stack([np.ones(len(common))]+[rank(v[:,0]) for v in arrays]+[rank(v[:,1]/v[:,0]) for v in arrays])
        residuals = [g - controls @ np.linalg.lstsq(controls, g, rcond=None)[0] for g in gain]
        out[count] = {'common_lowercase_ascii_forms': len(common),
                      'unweighted_spearman_gain': correlation(*gain),
                      'partial_rank_correlation_given_both_counts_and_baseline_agreements': correlation(*residuals),
                      'coverage_positions_LM1B_OWT': [int(v[:,0].sum()) for v in arrays]}
    return out


def main():
    result, lexical = {}, {}
    for name in ('LM1B', 'OWT'):
        result[name], lexical[name] = analyze(name)
    result['cross_dataset'] = compare_lexical(lexical['LM1B'], lexical['OWT'])
    result['sources_sha256'] = SOURCES
    result['analysis_sha256'] = digest(Path(__file__))
    (OUT / 'retention.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
