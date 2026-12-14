"""Trace fixed-condition folding numerics; run only inside Slurm."""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', default='FMLM-B-LM1B')
    p.add_argument('--batch-sizes', default='1,2,8')
    p.add_argument('--seed', type=int, default=900001)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Diagnostic GPU work requires Slurm')
    import torch
    from depth_as_time import lens
    from depth_as_time.component_share import ComponentShared, task_condition

    def diff(a, b):
        a, b = torch.broadcast_tensors(a, b)
        return {'exact': torch.equal(a, b), 'max_abs': float((a.float() - b.float()).abs().max()),
                'unequal': int((a != b).sum()), 'elements': a.numel(),
                'dtype_a': str(a.dtype), 'dtype_b': str(b.dtype)}

    def emit(tag, **values):
        print(json.dumps({'tag': tag, **values}), flush=True)

    teacher = lens.load_backbone(args.teacher).eval().requires_grad_(False)
    with torch.no_grad():
        for size in [int(v) for v in args.batch_sizes.split(',')]:
            folded = ComponentShared(teacher, 'untied_folded')
            gen = torch.Generator(device='cuda').manual_seed(args.seed)
            z = torch.randn(size, teacher.config.model.length, teacher.vocab_size,
                            device='cuda', generator=gen)
            c1, cb = task_condition(teacher, 1), task_condition(teacher, size)
            emit('condition', batch=size, fp32=diff(c1, cb),
                 bf16=diff(c1.bfloat16(), cb.bfloat16()))
            real_states, native_c, native_modulations = [], [], []
            handles = []
            for block in teacher.blocks:
                handles.append(block.register_forward_hook(lambda m, a, out: real_states.append(out.clone())))
                handles.append(block.adaLN_modulation.register_forward_pre_hook(
                    lambda m, a: native_c.append(a[0].clone())))
                handles.append(block.adaLN_modulation.register_forward_hook(
                    lambda m, a, out: native_modulations.append(out.clone())))
            try:
                native = lens.model_logprobs(teacher, z, 0., 1.)
            finally:
                for handle in handles:
                    handle.remove()
            lens_states, lens_c = lens.hidden_states(teacher, z, 0., 1.)
            lens_output = lens.readout(teacher, lens_states[-1], lens_c)
            output, folded_states = folded(z, return_hidden=True)
            emit('outputs_before', batch=size, native_vs_lens=diff(native, lens_output),
                 native_vs_folded=diff(native, output), native_c_vs_cb=diff(native_c[0], cb))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for i, (source, block) in enumerate(zip(teacher.blocks, folded.backbone.blocks)):
                    from_c1 = source.adaLN_modulation(c1)
                    from_c1_expanded = source.adaLN_modulation(c1.expand(size, -1).contiguous())
                    from_cb = source.adaLN_modulation(cb)
                    got = block.adaLN_modulation(cb)
                    emit('layer', batch=size, layer=i,
                         original_vs_folded_mod=diff(native_modulations[i], got),
                         original_vs_cb=diff(native_modulations[i], from_cb),
                         cb_vs_c1=diff(from_cb, from_c1),
                         cb_vs_c1_expanded=diff(from_cb, from_c1_expanded),
                         c1_vs_expanded=diff(from_c1, from_c1_expanded),
                         native_vs_lens_h=diff(real_states[i], lens_states[i + 1]),
                         native_vs_folded_h=diff(real_states[i], folded_states[i]))
                    # Diagnostic intervention: same fixed vector, evaluated using
                    # this actual batch GEMM shape. Do not alter production code.
                    block.adaLN_modulation.value.copy_(from_cb[0].float())
            patched, patched_states = folded(z, return_hidden=True)
            emit('outputs_batch_shape_fold', batch=size, native_vs_patched=diff(native, patched),
                 last_hidden=diff(real_states[-1], patched_states[-1]))
            del folded, z, real_states, native_c, native_modulations, lens_states, folded_states, patched_states
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
