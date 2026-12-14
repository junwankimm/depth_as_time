"""Matched10k recurrence, within-checkpoint repeat count and quality-latency report."""
import argparse
import json
from pathlib import Path
import shutil
from depth_as_time.loop_quality import digest
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.summarize_native_attention import paired_difference


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();r=a.run
    d=json.loads((r/'evaluation.json').read_text());q=json.loads((r/'quality.json').read_text());t=json.loads((r/'timing.json').read_text())
    done=json.loads((r/'complete.json').read_text())
    assert done['status']=='complete' and done['checkpoints_unchanged'] and done['common_teacher_exact']
    assert d['args'] in [dict(n=1024,batch_size=8,seed=seed,step=10000) for seed in [202611071,202611091]]
    rows={}
    for name,m in d['models'].items():
        v=q['models'][name];desc=d['descriptions'][name]
        rows[name]={k:m[k] for k in ['agreement','kl','entropy']}
        rows[name].update(ppl=v['strict']['ppl'],repeat2=v['mean_repeated_bigram_fraction'],distinct2=v['corpus_distinct2'],
                         block_calls=desc['block_calls'],gate=desc.get('gate'),median_ms=t['methods'][name]['median_ms'])
    rows['original_2step']=dict(ppl=q['models']['teacher']['strict']['ppl'],repeat2=q['models']['teacher']['mean_repeated_bigram_fraction'],
         distinct2=q['models']['teacher']['corpus_distinct2'],agreement=1.,kl=0.,block_calls=24,gate=None,median_ms=t['methods']['original_2step']['median_ms'])
    pairs=[('trained_base','original_1step')]
    for arm in ['pre']+(['pre_fast'] if 'pre_fast_r1' in rows else []):
        for n in [0,1,2]:
            pairs.extend([(f'{arm}_r{n}','trained_base'),(f'{arm}_r{n}','original_1step')])
        pairs.extend([(f'{arm}_r1',f'{arm}_r0'),(f'{arm}_r2',f'{arm}_r1')])
    if 'pre_fast_r1' in rows:pairs.append(('pre_fast_r1','pre_r1'))
    contrasts={}
    for candidate,reference in pairs:
        contrasts[candidate+'_minus_'+reference]={
            'agreement':paired_difference(d['models'][candidate]['per_sequence_agreement'],d['models'][reference]['per_sequence_agreement']),
            'kl':paired_difference(d['models'][candidate]['per_sequence_kl'],d['models'][reference]['per_sequence_kl']),
            'ppl_ratio':paired_ppl_ratio(q['models'][candidate]['strict'],q['models'][reference]['strict']),
            'repeat2':paired_difference(q['models'][candidate]['per_sequence_repeated_bigram_fraction'],q['models'][reference]['per_sequence_repeated_bigram_fraction'])}
    for name,v in rows.items():v['speedup_vs_FMLM2']=rows['original_2step']['median_ms']/v['median_ms']
    summary=dict(rows=rows,paired_contrasts=contrasts,
      scope='Fresh1024 inputs, matched10000 total updates; original2step means distilled FMLM2, not undistilled FLM. Same-checkpoint r0/r2 are ablation/extrapolation of training at r1. Bootstrap intervals condition on checkpoints; multiple contrasts exploratory, no correction or convergence claim.',
      sources={p.name:digest(p) for p in [r/'evaluation.json',r/'quality.json',r/'timing.json',r/'complete.json',Path(__file__)]})
    (r/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');shutil.copy2(__file__,r/Path(__file__).name)
    lines=['# Longer recurrence study','',summary['scope'],'',
       '| Model | Block calls | Agreement toFMLM2 | KL | GenPPL | Repeat2 | Latency ms | Speedup vsFMLM2 |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,v in rows.items():lines.append(f"| {name} | {v['block_calls']} | {100*v['agreement']:.3f}% | {v['kl']:.5f} | {v['ppl']:.2f} | {v['repeat2']:.5f} | {v['median_ms']:.3f} | {v['speedup_vs_FMLM2']:.2f}x |")
    lines+=['','Repeating a checkpoint changes its computation, not its weights. Comparison to its r0 alone is insufficient: also compare to the separately trained12-call control and the unadapted original. Lower PPL alone does not establish quality if repetition/diversity worsens.',
             '', '[All paired contrasts and source hashes](summary.json).']
    (r/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.5))
    for arm,color in [('pre','#377eb8'),('pre_fast','#e41a1c')]:
        names=[f'{arm}_r{i}' for i in [0,1,2]]
        if names[0] not in rows:continue
        ax.plot([rows[n]['block_calls'] for n in names],[rows[n]['ppl'] for n in names],'-o',color=color,label=arm)
        bx.plot([rows[n]['median_ms'] for n in names],[rows[n]['ppl'] for n in names],'-o',color=color,label=arm)
    for name,color,linestyle in [('original_1step','black',':'),('trained_base','gray','--')]:
        ax.axhline(rows[name]['ppl'],color=color,linestyle=linestyle,label=name)
        bx.scatter(rows[name]['median_ms'],rows[name]['ppl'],color=color,marker='s',label=name)
    bx.scatter(rows['original_2step']['median_ms'],rows['original_2step']['ppl'],color='green',marker='*',s=90,label='FMLM2 target')
    ax.set(xlabel='Block calls, same checkpoint',ylabel='Source-clean GenPPL',xticks=[12,16,20],title='Effect of additional inference recurrence')
    bx.set(xlabel='Generation latency per batch8 (ms)',ylabel='Source-clean GenPPL',title='Quality and measured latency')
    for z in [ax,bx]:z.grid(alpha=.2);z.legend(fontsize=8)
    fig.suptitle('Fixed10k endpoint, fresh1024; lower PPL alone is insufficient');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(r/f'quality_latency.{ext}',dpi=160)
    print(json.dumps(dict(rows=rows,paired_contrasts=contrasts),indent=2))


if __name__=='__main__':main()
