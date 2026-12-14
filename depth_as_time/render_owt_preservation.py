"""Audit and display fixed native-length OWT original-preservation comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scores',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 score=json.loads(a.scores.read_text());features=json.loads(a.features.read_text());generation=json.loads(Path(features['generation']).read_text())
 if score['status']!='complete' or features['status']!='complete' or generation['status']!='complete':raise ValueError('All stages must be complete')
 if hashlib.sha256(a.features.read_bytes()).hexdigest()!=score['features_summary_sha256']:raise ValueError('Feature summary differs')
 rows={};ix=np.random.default_rng(20261231).integers(1024,size=(5000,1024))
 for metric in ['agreement','kl']:
  native=np.asarray(generation['metrics']['native_a'][metric]);phase=np.asarray(generation['metrics']['phase_a'][metric]);difference=phase-native
  if native.shape!=(1024,) or phase.shape!=(1024,):raise ValueError('Wrong fresh evaluation size')
  rows[metric]={'native':float(native.mean()),'phase':float(phase.mean()),'phase_minus_native':float(difference.mean()),'paired_sequence_bootstrap95':np.quantile(difference[ix].mean(1),[.025,.975]).tolist()}
 specials={}
 for key,r in features['feature_sets'].items():
  v=r['statistics'];specials[key]={'sequences':len(v['feature_lengths']),'mean_feature_length':float(np.mean(v['feature_lengths'])),
   'min_feature_length':int(min(v['feature_lengths'])),'max_feature_length':int(max(v['feature_lengths'])),
   'eos_removed':int(sum(v['eos_per_sequence'])),'pad_removed':int(sum(v['pad_per_sequence'])),'truncated_sequences':int(np.count_nonzero(v['truncated_tokens'])),'truncated_tokens':int(sum(v['truncated_tokens']))}
 result={'interpretation':'Original-generator preservation in fixed GPT2-large native1024 features; no real OWT reference and no equivalence claim.',
  'fresh_A_fidelity':rows,'specials_and_lengths':specials,'mmd':score['mmd'],'mauve':score['mauve'],
  'sources_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [a.scores,a.features,Path(features['generation']),Path(__file__)]}}
 a.out.mkdir(parents=True);(a.out/'display.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 names=['original_a','native_a','phase_a'];labels=['Original A\n(independent)','Native anchor 4\n10k','Phase 4\n10k'];colors=['#888888','#d88c3a','#287bb3']
 fig,axes=plt.subplots(1,2,figsize=(11,5.1));fig.subplots_adjust(bottom=.23,top=.80,wspace=.32)
 values=[score['mmd']['scores'][k]['mmd2_u'] for k in names]
 axes[0].bar(range(3),values,color=colors);
 for i,v in enumerate(values):axes[0].annotate(f'{v:.4g}',(i,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
 axes[0].set_ylim(min(0,min(values)*1.2),max(values)*1.18);axes[0].axhline(0,color='black',linewidth=.6);axes[0].set(xticks=range(3),xticklabels=labels,ylabel='Independent U-MMD² to original B (lower is closer)',title='Fixed independent calibration bandwidth')
 for i,k in enumerate(names):
  for seed,offset in [(25,0),(26,-.09),(27,.09)]:
   axes[1].scatter(i+offset,score['mauve'][k][str(seed)]['mauve'],c=[colors[i]] if seed==25 else 'none',edgecolors=colors[i],s=65 if seed==25 else 40,zorder=3)
 axes[1].set(xticks=range(3),xticklabels=labels,ylabel='MAUVE to original B (higher is closer)',ylim=(0,1.02),title='Filled: seed 25; hollow: seeds 26/27')
 for ax in axes:ax.tick_params(axis='x',labelsize=9)
 fig.suptitle('OWT 1,024-token preservation: common independent original reference, n=1,024',fontsize=12)
 fig.text(.5,.045,'MMD bandwidth uses separate original C (n=256). No null-distance CI. MAUVE seeds show algorithm variation, not confidence intervals.\nThis measures preservation of the original generator, not distance to held-out real text.',ha='center',fontsize=9)
 for ext in ['png','pdf']:fig.savefig(a.out/f'preservation.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
 contrast=score['mmd']['phase_minus_native']
 lines=[result['interpretation'],f"Fresh agreement: native {rows['agreement']['native']:.6f}, phase {rows['agreement']['phase']:.6f}; difference{rows['agreement']['phase_minus_native']:.6f}.",
  f"U-MMD²(original/native/phase to independent original B): {values}.",f"Phase−native MMD²:{contrast['mmd2_difference']:.8g}; paired jackknife SE conditional on B/C:{contrast['reference_conditional_paired_jackknife_se']:.8g}.",
  'MAUVE seed 25 (original/native/phase): '+str([score['mauve'][k]['25']['mauve'] for k in names]),
  'The independently sampled original baseline has the same n1024 as both compressed comparisons. Negative U-MMD estimates are retained. No near-null confidence interval or equivalence test is reported.',
  'Official auto buckets (102 at n1024) trigger FAISS training-size advice: 2048 joint samples versus3978 recommended. Defaults are unchanged; seeds26/27 report algorithm variation, not confidence intervals.',
  'Complete wrapped source chunks retain content after internal EOS; source EOS50256/PAD50257 are removed and counted. Feature padding is masked and last-valid-token features are selected. Full counts and lengths are in display.json.']
 (a.out/'report.txt').write_text('\n\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':main()
