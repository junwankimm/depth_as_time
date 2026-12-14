"""Fixed native-capacity recurrence pair; keep signed gate and scope explicit."""
import argparse
import json
from pathlib import Path
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.summarize_native_attention import paired_difference
from depth_as_time.loop_quality import digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();r=a.run
    d=json.loads((r/'evaluation.json').read_text());q=json.loads((r/'quality.json').read_text())
    t=json.loads((r/'timing.json').read_text());g=json.loads((r/'gates.json').read_text());done=json.loads((r/'complete.json').read_text())
    assert done['status']=='complete' and done['source_hashes_unchanged'] and done['identical_training_noise']
    gate=json.loads((r/'pre/completion.json').read_text())['gate']
    rows={}
    for name,row in d['models'].items():
        v=q['models'][name]
        rows[name]={k:row[k] for k in ['agreement','kl','entropy']}
        rows[name].update(ppl=v['strict']['ppl'],repeat2=v['mean_repeated_bigram_fraction'],distinct2=v['corpus_distinct2'])
    rows['original_2step']=dict(ppl=q['models']['teacher']['strict']['ppl'],agreement=1.,kl=0.,
        repeat2=q['models']['teacher']['mean_repeated_bigram_fraction'],distinct2=q['models']['teacher']['corpus_distinct2'])
    contrasts={}
    for candidate,reference in [('trained_pre','trained_base'),('trained_pre','initial'),('trained_base','initial')]:
        contrasts[candidate+'_minus_'+reference]={k:paired_difference(d['models'][candidate]['per_sequence_'+k],d['models'][reference]['per_sequence_'+k]) for k in ['agreement','kl']}
        contrasts[candidate+'_minus_'+reference].update(ppl_ratio=paired_ppl_ratio(q['models'][candidate]['strict'],q['models'][reference]['strict']),
             repeat2=paired_difference(q['models'][candidate]['per_sequence_repeated_bigram_fraction'],q['models'][reference]['per_sequence_repeated_bigram_fraction']))
    speed={b:{'pre_vs_2step_speedup':v['original_2step']['median_ms']/v['pre']['median_ms'],
              'pre_vs_original1_latency_ratio':v['pre']['median_ms']/v['original_1step']['median_ms'],
              'pre_vs_base_latency_ratio':v['pre']['median_ms']/v['base']['median_ms']} for b,v in t['batches'].items()}
    summary=dict(rows=rows,paired_contrasts=contrasts,learned_repeat_gate=gate,parameters=g['parameters'],timing=t,speed=speed,
        gate_interpretation='Positive residual revisit' if gate>0 else 'Negative residual correction: not an additional forward-time step',
        scope='Two fixed2000-update native-capacity arms, identical initial function, seed20261106, n256. One additional scalar parameter. Equal updates but unequal FLOPs. All intervals condition on fitted checkpoints; PPL is not distributional equivalence.',
        source_hashes={p.name:digest(p) for p in [r/'evaluation.json',r/'quality.json',r/'timing.json',r/'gates.json',r/'complete.json',Path(__file__)]})
    (r/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Native-capacity recurrence pair','',summary['scope'],'',f'Learned effective repeat gate: **{gate:.6f}**. {summary["gate_interpretation"]}.','',
           '| Model | Agreement to2step | KL to2step | Clean GenPPL | Repeated bigrams |',
           '| --- | ---: | ---: | ---: | ---: |']
    for name,v in rows.items():lines.append(f"| {name} | {100*v['agreement']:.3f}% | {v['kl']:.5f} | {v['ppl']:.2f} | {v['repeat2']:.5f} |")
    lines+=['','| Batch | Native12 ms | Gated16 ms | Original2step ms | Speedup vs2step |',
            '| --- | ---: | ---: | ---: | ---: |']
    for b,v in t['batches'].items():lines.append(f"| {b} | {v['base']['median_ms']:.3f} | {v['pre']['median_ms']:.3f} | {v['original_2step']['median_ms']:.3f} | {speed[b]['pre_vs_2step_speedup']:.2f}x |")
    lines+=['','Timing includes fresh Gaussian input through argmax; eager implementation, no loading/tokenizer/scorer. Both initial model outputs were bitwise identical to the original, all256 original and target tokens matched the prior pilot, frozen boundaries had no gradients, and training noise exposure matched.',
            '', 'The repeated route is0–5,2–5,6–11; slots6 and11 execute once. The scalar gate allows a signed residual correction; it is not proof of teacher-time progression or inference-depth extrapolation.',
            '', '[Paired contrasts, counts, timings and provenance](summary.json).']
    (r/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    offsets={'initial':(0,-22),'trained_base':(0,17),'trained_pre':(7,7),'original_2step':(-95,8)}
    for name,key,color in [('initial','original_1step','black'),('trained_base','base','#377eb8'),('trained_pre','pre','#e41a1c'),('original_2step','original_2step','gray')]:
        x=t['batches']['8'][key]['median_ms'];y=rows[name]['ppl']
        ax.scatter(x,y,color=color,s=55);ax.annotate(name.replace('_',' '),(x,y),xytext=offsets[name],textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.5,color=color))
    ax.set(xlabel='Generation latency per batch of8 (ms)',ylabel='Source-clean GenPPL',title=f'Native-capacity pair;2000updates; gate={gate:.4f}')
    ax.margins(x=.2,y=.25);ax.grid(alpha=.2);fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(r/f'quality_latency.{ext}',dpi=170)
    print(json.dumps(dict(rows=rows,contrasts=contrasts,gate=gate,speed=speed),indent=2))


if __name__=='__main__':main()
