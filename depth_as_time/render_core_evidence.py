"""Render fixed audited scientific summaries; no fitting, resampling, or GPU work."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('depth_as_time/results/continuation_20261103')

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def collect():
 sources={};verified={}
 def read(path,verify_manifest=False):
  p=Path(path);d=json.loads(p.read_text());sources[str(p)]=digest(p)
  if verify_manifest:
   for ref,h in d.get('source_sha256',{}).items():
    if Path(ref).suffix in ('.json','.npz'):
     assert digest(ref)==h,ref;verified[ref]=h
  return d
 lm=read(ROOT/'factorial_10000_summary.json',True)
 ow=read(ROOT/'owt_identification_summary.json',True)
 cf=read(ROOT/'matched_fidelity_confirm_seed20261219/confirmation_summary.json',True)
 no=read(ROOT/'no_exception_summary.json')
 imp=read(ROOT/'native_attention_importance_analysis/summary.json',True)
 nei=read(ROOT/'native_attention_neighbor_matched_10000.json')
 ten,=[x for x in no['results'] if x['step']==10000]
 for ref,h in ten['source_sha256'].items():assert digest(ref)==h,ref;verified[ref]=h
 assert ten['n']==256 and ten['evaluation_seed']==20261117 and ten['training_seed']==1
 assert nei['args']['n']==256 and nei['args']['seed']==20261117
 lmcells=[[lm['cells'][f'slot{slot}_source{source}']['agreement'] for slot in [6,7]] for source in [6,7]]
 q=ow['quality']
 owcells=[[q['owt_quality_seed0_3000']['models']['anchor4']['agreement'],q['owt_source4_slot5_seed0_3000']['models']['anchor5']['agreement']],
          [q['owt_source5_slot4_seed0_3000']['models']['anchor4']['agreement'],q['owt_quality_seed0_3000']['models']['anchor5']['agreement']]]
 assert all(x['parameters']['whole_model']==59087930 and x['step']==10000 for x in lm['cells'].values())
 for stem,name,source in [('owt_quality_seed0_3000','anchor4',None),('owt_quality_seed0_3000','anchor5',None),('owt_source4_slot5_seed0_3000','anchor5',4),('owt_source5_slot4_seed0_3000','anchor4',5)]:
  row=q[stem]['models'][name];assert row['step']==3000 and row['parameters']['whole_model']==89422162 and row['anchor_source']==source
 rows={name:ten['rows'][name] for name in ['shared_mlp5','mlp_anchor6']}
 rows['mlp_anchor0']=imp['cells']['10000']['rows']['mlp_anchor0'];rows['mlp_anchor7']=nei['models']['mlp_anchor7']
 assert rows['mlp_anchor6']['agreement']==nei['models']['mlp_anchor6']['agreement']==imp['cells']['10000']['rows']['mlp_anchor6']['agreement']
 for name,row in rows.items():assert row['parameters']['whole_model']==(80317754 if name=='shared_mlp5' else 85040186)
 confirmation={}
 for dataset,row in cf['models'].items():
  metas=[]
  for suffix in ['first','second']:
   d=read(ROOT/f'matched_fidelity_confirm_seed20261219/{dataset}_{suffix}.json');assert d['args']['seed']==20261219
   model,=d['models'].values();metas.append({'training_seed':model['training_seed'],'step':model['step'],'parameters':model['parameters']})
  confirmation[dataset]={'n':row['n'],'variants':row['variants'],'steps':row['steps'],'checkpoint_metadata':metas,'overall_agreement_difference':row['overall_agreement_difference'],'overall_agreement_ci95':row['overall_agreement_ci95'],'adjusted_retention_contrast':row['primary']['contrast'],'adjusted_retention_ci95':row['primary']['contrast_ci95'],'transition_coverage':row['primary']['transition_coverage'],'neighbor_coverage':row['primary']['neighbor_coverage'],'effective_tokens_per_group':row['primary']['effective_tokens_per_group']}
 return {'protocol':'Display existing audited point estimates and intervals only. No new statistics, selection, training or GPU computation. Block/source indices zero-based.','panels':{'A':{'dataset':'LM1B','steps':10000,'training_seed':0,'evaluation_seed':20261111,'n':256,'whole_parameters':59087930,'sources':[6,7],'slots':[6,7],'agreement_rows_source_columns_slot':lmcells,'interaction':lm['contrasts']['slot_source_interaction']},'B':{'dataset':'OWT','steps':3000,'training_seed':0,'evaluation_seed':20261117,'n':256,'whole_parameters':89422162,'sources':[4,5],'slots':[4,5],'agreement_rows_source_columns_slot':owcells,'interaction':ow['factorial']['interaction']},'C':{'evaluation_seed':20261219,'models':confirmation,'protocol':cf['protocol']},'D':{'dataset':'LM1B','steps':10000,'training_seed':1,'evaluation_seed':20261117,'n':256,'rows':{name:{'agreement':x['agreement'],'whole_parameters':x['parameters']['whole_model']} for name,x in rows.items()},'individual_intervals_displayed':False,'note':'All12 native attention sets; shared donor5 MLP with zero or one native exception. Noexception has fewer parameters. Point estimates only; no intervals recomputed.'}},'input_sha256':sources,'verified_upstream_data_sha256':verified}

def render(d,out):
 plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,axes=plt.subplots(2,2,figsize=(13.6,10.8),gridspec_kw={'height_ratios':[1,1.15]})
 fig.subplots_adjust(left=.16,right=.94,bottom=.24,top=.84,wspace=.42,hspace=.73)
 cmap=plt.get_cmap('Blues');vmin,vmax=40,65
 for key,ax in zip(['A','B'],axes[0]):
  p=d['panels'][key];values=100*np.array(p['agreement_rows_source_columns_slot']);im=ax.imshow(values,vmin=vmin,vmax=vmax,cmap=cmap,aspect='auto')
  ax.set_xticks([0,1],[f"Slot {x}" for x in p['slots']]);ax.set_yticks([0,1],[f"MLP {x}" for x in p['sources']]);ax.set_xlabel('Recipient block');ax.set_ylabel('Inherited source')
  for i in range(2):
   for j in range(2):ax.text(j,i,f'{values[i,j]:.2f}%',ha='center',va='center',fontsize=19,fontweight='bold',color='white' if values[i,j]>54 else '#173b50')
  ax.set_title(f"{key}   {p['dataset']}: source × recipient",loc='left',fontweight='bold',fontsize=12,pad=39)
  ax.text(0,1.055,f"{p['steps']//1000}k updates · train seed 0 · {p['whole_parameters']/1e6:.2f}M parameters",transform=ax.transAxes,fontsize=9.5)
  c=p['interaction'];lo,hi=c.get('ci95',c.get('sequence_bootstrap_ci95'));ax.text(.5,-.33,f"Interaction: {100*c['mean']:.2f} pp [{100*lo:.2f}, {100*hi:.2f}]",transform=ax.transAxes,ha='center',fontsize=10)
 pos=axes[0,1].get_position();cbax=fig.add_axes([.953,pos.y0,.012,pos.height]);cb=fig.colorbar(im,cax=cbax);cb.set_label('Teacher-token fidelity (%)',fontsize=9);cb.ax.tick_params(labelsize=9)
 ax=axes[1,0];p=d['panels']['C'];color={'overall':'#777777','adjusted':'#28758a'};ticks=[];labels=[]
 for dataset,base in [('lm1b',3),('owt',1)]:
  row=p['models'][dataset]
  for kind,y,pointkey,cikey in [('overall',base,'overall_agreement_difference','overall_agreement_ci95'),('adjusted',base-.55,'adjusted_retention_contrast','adjusted_retention_ci95')]:
   point=100*row[pointkey];lo,hi=np.array(row[cikey])*100;ax.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',ms=6,capsize=4,color=color[kind]);ticks.append(y);labels.append(('LM1B' if dataset=='lm1b' else 'OWT')+' · '+('overall' if kind=='overall' else 'adjusted retention'))
   ax.text(hi+.7,y,f'{point:+.2f}',va='center',fontsize=9,color=color[kind])
 ax.axvline(0,color='#999999',ls=':',lw=1);ax.set_xlim(-2.5,24);ax.set_ylim(0,3.5);ax.set_yticks(ticks,labels);ax.tick_params(axis='y',labelsize=9);ax.set_xlabel('Transition-preserving minus comparator\n(percentage points)');ax.set_title('C   Selectivity at near-matched mean fidelity',loc='left',fontweight='bold',fontsize=11.5,pad=39)
 ax.text(0,1.045,'Fresh inputs; fixed checkpoint pairs; unequal training budgets',transform=ax.transAxes,fontsize=9)
 ax.text(0,-.43,'LM1B: native6@10k − native7@60k; n=1,024, train seed 1\nOWT: native4@3k − native5@10k; n=256, train seed 0',transform=ax.transAxes,fontsize=9)
 ax=axes[1,1];p=d['panels']['D'];names=['shared_mlp5','mlp_anchor0','mlp_anchor7','mlp_anchor6'];labels=['No exception\n80.32M','Own0: largest-KL rival\n85.04M','Own7: neighbor\n85.04M','Own6: selected\n85.04M'];colors=['#777777','#b37b32','#75a9b5','#28758a']
 for i,(name,col) in enumerate(zip(names,colors)):
  value=p['rows'][name]['agreement']*100;ax.plot(value,3-i,'o',color=col,ms=8);ax.text(value+.5,3-i,f'{value:.2f}%',va='center',fontsize=10,color=col)
 ax.set_yticks([3,2,1,0],labels);ax.tick_params(axis='y',labelsize=9);ax.set_xlim(54,76);ax.set_ylim(-.5,3.5);ax.set_xlabel('Teacher-token fidelity (%)');ax.set_title('D   Exception choice with native attention',loc='left',fontweight='bold',fontsize=11.5,pad=39)
 ax.text(0,1.045,'LM1B · 10k updates · train seed 1 · n=256',transform=ax.transAxes,fontsize=9.5)
 ax.text(0,-.43,'All 12 attention sets native; donor5 MLP shared.\nNo-exception model has 4.72M fewer parameters.',transform=ax.transAxes,fontsize=9)
 fig.suptitle('Native-source compatibility and selective preservation',fontsize=18,x=.54,y=.975)
 fig.text(.16,.925,'Fixed comparisons from audited archives; inherited component and recipient are both relevant.',fontsize=11)
 fig.text(.04,.055,'A/B: shared attention and two MLPs, equal capacity within each factorial; indices are zero-based. C: confidence × frequency adjusted\ntransition-versus-neighbor retention; fresh evaluation seed 20261219. Intervals are existing 95% sequence intervals conditional on checkpoints.\nA/B/D evaluation seeds: 20261111 / 20261117 / 20261117. Fidelity is not quality equivalence; these results do not establish a causal phase.',fontsize=9,linespacing=1.5)
 for ext in ['pdf','png','svg']:fig.savefig(out/f'core_evidence.{ext}',dpi=200)
 plt.close(fig)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'core_evidence_figure_v1');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 d=collect();d['renderer_sha256']=digest(__file__);(a.out/'display.json').write_text(json.dumps(d,indent=2,allow_nan=False));render(d,a.out);shutil.copy2(__file__,a.out/Path(__file__).name)
 (a.out/'caption.txt').write_text('Native-source compatibility and selective preservation.\n\n'+d['protocol']+'\n\nA: LM1B source6/7 × recipient6/7 at10k updates, seed0, shared donor5, B8, n256 evaluationseed20261111, 59,087,930 parameters. B: OWT source4/5 × recipient4/5 at3k, seed0, shared donor3, B2, n256 evaluationseed20261117, 89,422,162 parameters. Every heatmap cell comes directly from an audited measured cell; no value is inferred from a contrast. Both color scales are40–65% fidelity. Interaction is the existing difference of recipient effects across sources.\n\nC: Fixed cross-budget near-matched-fidelity pairs, selected on earlier inputs and confirmed on fresh seed20261219. LM1B native6@10k minus native7@60k, trainingseed1, n1024. OWT native4@3k minus native5@10k, trainingseed0, n256. Grey is overall token-fidelity difference; blue is the confidence×frequency-overlap-adjusted transition-versus-neighbor retention difference. Adjustment has partial support (LM transition/neighbor coverage31.99%/82.52%, OWT36.82%/97.48%); it is not full conditional control. Intervals are archived whole-sequence95% intervals, conditional on checkpoints/calibration, not training-run intervals, formal fidelity equivalence or causal mediation.\n\nD: LM1B seed1, B8,10k, same n256 evaluationseed20261117. All12 native attention sets; MLP5 shared except a declared native exception at0,7 or6. Whole parameters80,317,754 without an exception versus85,040,186 for each exception. Point estimates only; no new intervals computed. Equal-capacity placement comparisons and the smaller no-exception baseline must remain distinct.\n\nNo new statistics, checkpoint selection, training or GPU computation. Fidelity does not establish quality equivalence; the figure supports finite-budget inherited compatibility and selective preservation, not an intrinsic universally necessary layer or causal generative phase. Full exact inputs, counts, intervals and upstream hashes are in display.json.\n')
 manifest={str(x.name):digest(x) for x in a.out.iterdir() if x.is_file()};(a.out/'sha256.json').write_text(json.dumps(manifest,indent=2));print(a.out)
if __name__=='__main__':main()
