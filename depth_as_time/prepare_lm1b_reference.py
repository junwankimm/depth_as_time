"""Small reproducible held-out LM1B reference, following literal repository wrapping."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np


def load_repository_preprocessing(path):
    """Execute only two trusted local pure preprocessing functions, without GPU imports."""
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ('lm1b_detokenizer', '_group_texts')]
    if len(selected) != 2:
        raise ValueError('Expected repository LM1B detokenizer and chunker')
    scope = {'re': re, 'itertools': itertools, 'torch': SimpleNamespace(ones=np.ones)}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope['lm1b_detokenizer'], scope['_group_texts']


def pack_batch(texts, tokenizer, detokenizer, group, length=128):
    # Literal dataloader behavior: encoding SEP includes CLS first, so EOS=101.
    bos, eos = tokenizer.encode(tokenizer.bos_token)[0], tokenizer.encode(tokenizer.eos_token)[0]
    rows = tokenizer([detokenizer(text) for text in texts], add_special_tokens=False,
                     return_attention_mask=False, return_token_type_ids=False)['input_ids']
    rows = [row + [eos] for row in rows]
    packed = group({'input_ids': rows}, length, bos, eos)['input_ids']
    return np.asarray(packed, dtype=np.int64).reshape(-1, length), sum(map(len, rows)) % (length - 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--dataloader', type=Path, default=Path('dataloader.py'))
    p.add_argument('--checkpoint-config', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--n', type=int, default=2048)
    p.add_argument('--seed', type=int, default=20261129)
    a = p.parse_args()
    import pyarrow.parquet as pq
    import transformers
    config = json.loads(a.checkpoint_config.read_text())['config']
    if not (config['data']['wrap'] and config['data']['insert_valid_eos']
            and config['data']['valid'] == 'lm1b' and config['model']['length'] == 128):
        raise ValueError('Unsupported reference preprocessing')
    output = a.source_dir / 'reference_tokens.npz'
    if output.exists():
        raise FileExistsError(output)
    tokenizer = transformers.BertTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    tokenizer.bos_token, tokenizer.eos_token = tokenizer.cls_token, tokenizer.sep_token
    tokenizer.padding_side = tokenizer.truncation_side = 'right'
    detokenizer, group = load_repository_preprocessing(a.dataloader)
    parquet = a.source_dir / 'test.parquet'
    expected = json.loads((a.source_dir / 'download_manifest.json').read_text())['test.parquet']['sha256']
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != expected:
        raise ValueError('Downloaded test data hash mismatch')
    table = pq.read_table(parquet, columns=['text'])
    if len(table) != 306688:
        raise ValueError('Unexpected official HF test size')
    rng = np.random.default_rng(a.seed)
    # Select map groups across the held-out split; never use evaluation generations for selection.
    batches = sorted(rng.choice(len(table) // 1000, size=16, replace=False).tolist())
    arrays, origins, dropped = [], [], {}
    for batch in batches:
        texts = table.slice(batch * 1000, 1000)['text'].to_pylist()
        ids, remainder = pack_batch(texts, tokenizer, detokenizer, group)
        arrays.append(ids)
        origins.extend((batch, i) for i in range(len(ids)))
        dropped[str(batch)] = remainder
    pool = np.concatenate(arrays)
    if len(pool) < a.n:
        raise ValueError('Predeclared sixteen map groups have insufficient chunks')
    selected = rng.choice(len(pool), a.n, replace=False)
    ids, origin = pool[selected], np.asarray(origins)[selected]
    np.savez_compressed(output, tokens=ids, source_map_batch=origin[:, 0], source_chunk=origin[:, 1])
    manifest = {'dataset': 'billion-word-benchmark/lm1b', 'split': 'test',
                'dataset_parquet_revision': '8d52bfd3cc2819fc1166dbb8144c328e2690de3e',
                'provenance': 'HF loading script maps TEST to official heldout-monolingual.tokenized.shuffled/news.en.heldout-*.',
                'preprocessing': 'Exact local lm1b_detokenizer and _group_texts bodies. Slow BertTokenizer; '
                    'add_special_tokens=False per sentence, then append literal encode(eos_token)[0]. '
                    'Concatenate each selected1000-sentence map group, drop remainder modulo126, '
                    'wrap126-token payload with literal encode(bos_token)[0] and encode(eos_token)[0]. '
                    'This reproduces wrapping but not unavailable historical multiprocessing shard boundaries.',
                'literal_bos_id': tokenizer.encode(tokenizer.bos_token)[0],
                'literal_eos_id': tokenizer.encode(tokenizer.eos_token)[0],
                'named_eos_token_id': tokenizer.eos_token_id,
                'tokenizer': str(a.tokenizer), 'transformers_version': transformers.__version__,
                'n': a.n, 'length': 128, 'seed': a.seed, 'test_sentence_count': len(table),
                'selected_map_groups': batches, 'group_size': 1000, 'candidate_chunks': len(pool),
                'dropped_tokens_by_group': dropped, 'selection': '16 full groups sampled without replacement; '
                    'then2048 chunks sampled without replacement and randomly ordered. Last688 test sentences excluded.',
                'source_hashes': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in (parquet, a.dataloader, a.checkpoint_config, Path(__file__), output)},
                'tokenizer_file_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in a.tokenizer.iterdir() if p.is_file()}}
    (a.source_dir / 'preprocessing_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ('n', 'length', 'literal_bos_id', 'literal_eos_id', 'candidate_chunks')}, indent=2))


if __name__ == '__main__': main()
