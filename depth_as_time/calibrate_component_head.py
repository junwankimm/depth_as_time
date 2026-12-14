"""Matched output-linear calibration with every compressed hidden computation frozen.

This diagnostic changes no deployed parameter count or architecture. It tests
whether the previously frozen vocabulary head limits fidelity/quality. Both
anchor6/7 start from archived30k checkpoints and see identical fresh noise.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

try:
    import torch
except ModuleNotFoundError:
    torch = None


def configure_head_only(student):
    student.eval().requires_grad_(False)
    head = student.backbone.output_layer.linear
    if not isinstance(head, torch.nn.Linear):
        raise TypeError('Expected the existing linear vocabulary projection')
    head.requires_grad_(True)
    return head


def frozen_parameter_hash(student):
    digest = hashlib.sha256()
    for name, value in student.named_parameters():
        if not value.requires_grad:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_head_checkpoint(path, student, optimizer, generator, step, metadata):
    temporary = str(path) + '.tmp'
    torch.save({'head': {k: v.detach().cpu() for k, v in
                         student.backbone.output_layer.linear.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'generator': generator.get_state(),
                'step': step, 'metadata': metadata}, temporary)
    os.replace(temporary, path)


def load_head_checkpoint(path, student, optimizer, generator, metadata):
    from depth_as_time.component_share import validate_resume
    ck = torch.load(path, map_location='cpu', weights_only=False)
    validate_resume(ck['metadata'], metadata)
    student.backbone.output_layer.linear.load_state_dict(ck['head'], strict=True)
    optimizer.load_state_dict(ck['optimizer'])
    generator.set_state(ck['generator'])
    return ck['step']


def load_finished_variant(marker, tokens, metadata, evaluation):
    from depth_as_time.component_share import validate_resume
    if not marker.exists():
        return None
    record = json.loads(marker.read_text())
    validate_resume(record['head_calibration'], metadata)
    validate_resume(record['evaluation_signature'], evaluation)
    if not tokens.is_file() or hashlib.sha256(tokens.read_bytes()).hexdigest() != record['tokens_sha256']:
        raise ValueError('Completed evaluation token artifact changed or is missing')
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-run', type=Path, required=True)
    p.add_argument('--base-checkpoint', default='checkpoint_step30000.pt')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--seed', type=int, default=913)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--n', type=int, default=1024)
    p.add_argument('--eval-seed', type=int, default=20261117)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Head calibration requires a Slurm allocation')
    if min(a.steps, a.batch_size, a.n) <= 0 or a.n % a.batch_size or a.lr <= 0:
        raise ValueError('Positive steps/LR and complete evaluation batches required')
    if a.out.exists() and not a.resume:
        raise FileExistsError(a.out)
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'depth_as_time'))
    import numpy as np
    import transformers
    from depth_as_time import lens
    from depth_as_time.component_share import ComponentShared, parameter_counts, write_json
    from depth_as_time.probe_onestep import GenPPL, unigram_entropy
    a.out.mkdir(parents=True, exist_ok=True)
    teacher = lens.load_backbone('FMLM-B-LM1B', 'cuda').eval().requires_grad_(False)
    length, vocab = int(teacher.config.model.length), int(teacher.vocab_size)
    tokenizer = transformers.AutoTokenizer.from_pretrained('google-bert/bert-base-uncased', local_files_only=True)
    scorer = GenPPL('openai-community/gpt2-large', 'cuda', batch_size=8)
    def batches():
        g = torch.Generator(device='cuda').manual_seed(a.eval_seed)
        for _ in range(a.n // a.batch_size):
            yield torch.randn(a.batch_size, length, vocab, device='cuda', generator=g)
    def quality(ids):
        return {'gen_ppl': scorer(tokenizer.batch_decode(ids), length), 'entropy': unigram_entropy(ids)}
    with torch.no_grad():
        teacher_ids = torch.cat([lens.model_logprobs(teacher, z, 0., 1.).argmax(-1).cpu() for z in batches()])
    output = a.out / f'quality_head_step{a.steps}.json'
    if output.exists():
        raise FileExistsError(output)
    result = {'args': {'seed': a.eval_seed, 'n': a.n, 'batch_size': a.batch_size},
              'tokenizer': 'google-bert/bert-base-uncased', 'slurm_job_id': os.environ['SLURM_JOB_ID'],
              'protocol': 'Same-noise original comparison; existing output linear only calibrated with KL. '
                          'All input/time/norm/attention/MLP computations and model size unchanged.',
              'teacher': {**quality(teacher_ids), 'parameters': parameter_counts(teacher)}, 'models': {}}
    for variant in ('anchor6', 'anchor7'):
        path = a.base_run / variant / a.base_checkpoint
        base_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        ck = torch.load(path, map_location='cpu', weights_only=False)
        meta = ck['metadata']
        if (meta['teacher'], meta['variant'], ck['step'], meta['fold_batch_size']) != (
                'FMLM-B-LM1B', variant, 30000, a.batch_size):
            raise ValueError('Expected the declared native30k checkpoint and folding batch size')
        student = ComponentShared(teacher, variant, donor=meta['donor'], fold_batch_size=a.batch_size,
                                  anchor_init=meta.get('anchor_init', 'own'), anchor_source=meta.get('anchor_source'))
        params = {name: parameter for name, parameter in student.named_parameters() if parameter.requires_grad}
        if set(params) != set(ck['trainable']):
            raise ValueError('Base checkpoint architecture mismatch')
        with torch.no_grad():
            for name, value in params.items():
                value.copy_(ck['trainable'][name])
        del params, ck
        head = configure_head_only(student)
        frozen_hash = frozen_parameter_hash(student)
        metadata = {'base_sha256': base_hash, 'base_checkpoint': str(path), 'variant': variant,
                    'seed': a.seed, 'lr': a.lr, 'batch_size': a.batch_size,
                    'trainable': [name for name, value in student.named_parameters() if value.requires_grad],
                    'objective': 'KL(original FMLM || calibrated compressed output)', 'head_only': True}
        directory = a.out / variant
        directory.mkdir(exist_ok=True)
        opt = torch.optim.Adam(head.parameters(), lr=a.lr)
        generator = torch.Generator(device='cuda').manual_seed(a.seed)
        checkpoint = directory / 'last.pt'
        start = load_head_checkpoint(checkpoint, student, opt, generator, metadata) if a.resume and checkpoint.exists() else 0
        if a.steps < start:
            raise ValueError('Requested budget precedes saved head step')
        token_file = output.with_name(output.stem + '_' + variant + '.npz')
        marker = directory / f'eval_head_step{a.steps}.json'
        evaluation = {'seed': a.eval_seed, 'n': a.n, 'batch_size': a.batch_size, 'head_steps': a.steps,
                      'teacher_tokens_sha256': hashlib.sha256(teacher_ids.numpy().tobytes()).hexdigest()}
        complete = load_finished_variant(marker, token_file, metadata, evaluation)
        if complete is not None:
            if start != a.steps:
                raise ValueError('Completed evaluation does not match saved head checkpoint step')
            result['models'][variant] = complete
            print(variant, 'reusing verified completed evaluation', flush=True)
            del student, opt, head
            torch.cuda.empty_cache()
            continue
        write_json(directory / 'metadata.json', metadata)
        started = time.monotonic()
        for step in range(start + 1, a.steps + 1):
            z = torch.randn(a.batch_size, length, vocab, device='cuda', generator=generator)
            with torch.no_grad():
                target = lens.model_logprobs(teacher, z, 0., 1.)
            got = student(z)
            loss = (target.exp() * (target - got)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Head calibration loss is nonfinite')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
            if step == start + 1 or step % 500 == 0:
                print(variant, step, 'KL', float(loss.detach()), 'seconds', time.monotonic()-started, flush=True)
            if step % 1000 == 0:
                save_head_checkpoint(checkpoint, student, opt, generator, step, metadata)
        save_head_checkpoint(checkpoint, student, opt, generator, a.steps, metadata)
        if frozen_parameter_hash(student) != frozen_hash:
            raise RuntimeError('A supposedly frozen parameter changed during head calibration')
        ids, agreement, kl = [], [], []
        with torch.no_grad():
            for z in batches():
                target, got = lens.model_logprobs(teacher, z, 0., 1.), student(z)
                ids.append(got.argmax(-1).cpu())
                agreement.extend((target.argmax(-1) == got.argmax(-1)).float().mean(-1).cpu().tolist())
                kl.extend((target.exp() * (target - got)).sum(-1).mean(-1).cpu().tolist())
            ids = torch.cat(ids)
            record = {'step': 30000, 'head_calibration_steps': a.steps, 'training_seed': meta['seed'],
                      'head_calibration_seed': a.seed, 'head_calibration': metadata,
                      'frozen_parameters_sha256_before_and_after': frozen_hash,
                      'teacher': meta['teacher'], 'donor': meta['donor'], 'anchor_init': meta.get('anchor_init', 'own'),
                      'anchor_source': meta.get('anchor_source'), 'fold_batch_size': a.batch_size,
                      'parameters': parameter_counts(student), 'agreement': float(np.mean(agreement)),
                      'kl': float(np.mean(kl)), 'per_sequence_agreement': agreement, 'per_sequence_kl': kl,
                      **quality(ids)}
        if token_file.exists():
            # A previous process may have committed tokens immediately before
            # interruption. Recompute and require exact equality before reuse.
            with np.load(token_file) as saved:
                if not (np.array_equal(saved['student_tokens'], ids.numpy()) and
                        np.array_equal(saved['teacher_tokens'], teacher_ids.numpy())):
                    raise ValueError('Uncommitted token artifact differs from recomputed evaluation')
        else:
            temporary = token_file.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, student_tokens=ids.numpy(), teacher_tokens=teacher_ids.numpy())
            temporary.replace(token_file)
        record.update(evaluation_signature=evaluation,
                      tokens_sha256=hashlib.sha256(token_file.read_bytes()).hexdigest())
        write_json(marker, record)
        result['models'][variant] = record
        print(variant, {k: record[k] for k in ('agreement', 'kl', 'gen_ppl', 'entropy')}, flush=True)
        del student, opt, head, target, got
        if a.steps > start:
            del loss, z
        torch.cuda.empty_cache()
    write_json(output, result)


if __name__ == '__main__':
    main()
