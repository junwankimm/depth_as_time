"""Summarize the fixed recurrence pilot without selecting a favorable checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.summarize_native_attention import paired_difference
from depth_as_time.loop_quality import digest, route_indices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args(); root=a.run
    d=json.loads((root/'evaluation.json').read_text())
    q=json.loads((root/'quality.json').read_text())
    timing=json.loads((root/'timing.json').read_text())
    done=json.loads((root/'complete.json').read_text())
    if done['status']!='complete' or not done['source_parent_unchanged'] or not done['identical_training_noise']:
        raise ValueError('Incomplete scientific gates')
    if q['text_protocol']!='source_clean':raise ValueError('Wrong scorer protocol')
    rows={}
    for name, value in d['models'].items():
        v=q['models'][name]
        rows[name]={k:value[k] for k in ('agreement','kl','entropy')}
        rows[name].update(ppl=v['strict']['ppl'],repeat2=v['mean_repeated_bigram_fraction'],distinct2=v['corpus_distinct2'])
    rows['original_2step']=dict(ppl=q['models']['teacher']['strict']['ppl'],repeat2=q['models']['teacher']['mean_repeated_bigram_fraction'],
                               distinct2=q['models']['teacher']['corpus_distinct2'],agreement=1.,kl=0.)
    contrasts={}
    for candidate,reference in [('trained_middle','trained_base'),('trained_late','trained_base'),
                                ('trained_middle','trained_late'),('trained_base','untrained_base'),
                                ('trained_middle','original_1step'),('trained_late','original_1step')]:
        contrasts[candidate+'_minus_'+reference]={
            'agreement':paired_difference(d['models'][candidate]['per_sequence_agreement'],d['models'][reference]['per_sequence_agreement']),
            'kl':paired_difference(d['models'][candidate]['per_sequence_kl'],d['models'][reference]['per_sequence_kl']),
            'ppl_ratio':paired_ppl_ratio(q['models'][candidate]['strict'],q['models'][reference]['strict']),
            'repeat2':paired_difference(q['models'][candidate]['per_sequence_repeated_bigram_fraction'],q['models'][reference]['per_sequence_repeated_bigram_fraction'])}
    speed={}
    for batch,record in timing['batches'].items():
        speed[batch]={}
        for route in ['base','middle','late']:
            x=record['loop_'+route]
            speed[batch][route]=dict(median_ms=x['wall_median_ms'],p90_ms=x['wall_p90_ms'],
                speedup_vs_2step=record['original_2step']['wall_median_ms']/x['wall_median_ms'],
                latency_ratio_vs_original_1step=x['wall_median_ms']/record['original_1step']['wall_median_ms'],
                block_calls=len(route_indices(route)))
    summary=dict(rows=rows,paired_contrasts=contrasts,timing=speed,
                 sources={p.name:digest(p) for p in [root/'evaluation.json',root/'quality.json',root/'timing.json',root/'complete.json']},
                 analysis_source_sha256=digest(__file__),
                 scope='Fixed short2000-update adaptation, one training seed, n256 paired sequences; intervals condition on checkpoints. Equal updates but unequal training FLOPs. No quality-equivalence or general recurrent-depth claim. Timing is eager implementation on one allocation, not a production benchmark.')
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Fixed looped-quality pilot','',summary['scope'],'',
           '| Model | Agreement to2step | KL to2step | Clean GenPPL | Repeated bigrams |',
           '| --- | ---: | ---: | ---: | ---: |']
    for name,v in rows.items():
        lines.append(f"| {name} | {100*v['agreement']:.2f}% | {v['kl']:.4f} | {v['ppl']:.2f} | {v['repeat2']:.4f} |")
    lines+=['','## Same-allocation generation timing','',
            '| Batch | Route | Block calls | Median ms | p90 ms | Speedup vs2step |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for batch,record in speed.items():
        for route,v in record.items():
            lines.append(f"| {batch} | {route} | {v['block_calls']} | {v['median_ms']:.3f} | {v['p90_ms']:.3f} | {v['speedup_vs_2step']:.2f}x |")
    lines+=['','Fresh Gaussian input through argmax, including projections and head; no tokenizer, scorer or model loading. Raw wall and CUDA timing arrays are retained. Lower latency alone does not establish an equal-quality comparison.',
            '', 'Paired fidelity/KL/PPL/repetition contrasts and source hashes: [summary.json](summary.json).',
            'Historical parent token parity, independent sampler parity, actual repeated calls and gradients: [gates.json](gates.json).']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # Static scientific artifact, with the unconverged/training-free states explicit.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    names=['original_1step','original_2step','original_4step','trained_base','trained_middle','trained_late']
    palette=['black','gray','silver','#377eb8','#e41a1c','#4daf4a']
    for name,color in zip(names,palette):
        key=name.replace('trained_','loop_')
        ms=timing['batches']['8'][key]['wall_median_ms']
        ax.scatter(ms,rows[name]['ppl'],color=color,s=55)
        ax.annotate(name.replace('_',' '),(ms,rows[name]['ppl']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Generation latency per batch of8 (ms)',ylabel='Source-clean GenPPL (lower is not sufficient for quality)',
           title='Fixed2000-update recurrence pilot, n256')
    ax.grid(alpha=.2);fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(root/f'quality_latency.{ext}',dpi=170)
    print(json.dumps(dict(rows=rows,timing=speed),indent=2))


if __name__=='__main__':main()
