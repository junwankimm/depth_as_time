"""Create finite-sample compact-model tables from all frozen comparison files."""
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent


def load(ds,stem):
    return json.loads((OUT/ds/(stem+'.json')).read_text())


def pp(v):
    return f"{v['mean']:+.2f} [{v['paired_sequence_ci95'][0]:+.2f}, {v['paired_sequence_ci95'][1]:+.2f}]"


def pct(v):
    return f"{100*v['mean']:.2f}"


def dual(a,b):
    return f"{pct(a)} / {pct(b)}"


rows={ds:{s:load(ds,s) for s in ['fit','results','constant','width_fit','width_results']} for ds in ['LM1B','OWT']}
def takeaway(ds):
    row=rows[ds]
    peak=row['fit']['export']['slot'];family=row['fit']['chosen_before_endpoint']
    paired=row['width_results']['confirmation']['results']['solver']['paired']
    d64=paired[f'peak_minus_{peak+1}_64_pp']['mean'];d256=paired[f'peak_minus_{peak+1}_256_pp']['mean']
    const=row['constant']['confirmation']['solver'][f'{peak}_constant']['width64_minus_this_pp']
    wr=row['width_results']['confirmation']['results']['solver']['agreements']
    winner='pruned GELU' if family.startswith('pruned') else 'affine'
    outcome='reversed which slot scored higher' if d64*d256<0 else 'preserved the ordering of the two slots'
    return (f'On {ds}, increasing the private GELU from 64 to 256 units {outcome}. '
            f'The commitment-selected slot {peak} scored {d64:+.2f} points relative to its successor at width 64 and {d256:+.2f} at width 256 against the 128-query solver. '
            f'The full private peak scored {pct(wr[f"{peak}_full"])}% agreement and its 256-unit substitute scored {pct(wr[f"{peak}_256"])}%. '
            f'The locally selected {winner} width-64 map gained {const["mean"]:.2f} points over its input-independent calibration mean.')

lines=['# How much private MLP does the commitment slot need?',
'',
takeaway('LM1B'),'',takeaway('OWT'),'',
'Each slot has its own seed-0 shared-attention scaffold, trained for 10,000 updates before compression. The width comparisons at a slot use the identical scaffold and calibration inputs. The discovery prefix suggested an LM1B width crossover. The table reports the disjoint solver confirmation suffix and a further independent native-only noise sample. Every difference is in percentage points with a paired whole-sequence 95% interval. Slot numbers are zero-indexed.',
'',
'| Dataset, reference | Peak minus successor at width 64 | Peak minus successor at width 256 | Difference of differences | Peak minus block 0 at width 256 |',
'|---|---:|---:|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot']
    for pop,ref,label in [('confirmation','solver','128-query solver'),('confirmation','native','native FMLM'),('fresh','native','fresh native FMLM')]:
        group=data['width_results'][pop]
        r=group['results'][ref]['paired'];n=group['end']-group['begin']
        keys=[f'peak_minus_{p+1}_64_pp',f'peak_minus_{p+1}_256_pp',f'peak_minus_{p+1}_width_interaction_pp','peak_minus_0_256_pp']
        lines.append('| '+f'{ds}, {label} (n={n}) | '+' | '.join(pp(r[k]) for k in keys)+' |')
lines+=['','### Absolute solver and native fidelity on confirmation inputs','',
        'Each cell gives native FMLM / original 128-query FLM agreement in percent. The two original references agree with one another on 50.35% of LM1B and 43.44% of OWT suffix tokens. Each full or re-tied comparison uses the corresponding separately trained 10k scaffold. The stored full private MLP has 4,722,432 parameters. The affine, shared-plus-affine-residual and pruned GELU modules have exactly 99,136 stored parameters at width 64 or 394,240 at width 256, including both biases. The shared MLP remains in every exported model, and is used at the private site too in the residual arm.',
        '', '| Dataset | Private slot | Re-tied | Full private | Pruned GELU 64 | Pruned GELU 256 |',
        '|---|---:|---:|---:|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot']
    g=data['width_results']['confirmation']['results']
    for site in [p,p+1,0]:
        vals=[dual(g['native']['agreements'][f'{site}_{suffix}'],g['solver']['agreements'][f'{site}_{suffix}']) for suffix in ['retied','full','64','256']]
        lines.append(f'| {ds} | {site} | '+' | '.join(vals)+' |')
lines+=['','### Fraction of the full private advantage restored at the peak','',
        'The restoration fraction divides the compact-minus-retied gain by the full-minus-retied gain on the same sequences. The final two columns show the remaining absolute gap to the full private scaffold. Conditional fractions can be large even with sizeable absolute fidelity losses.',
        '', '| Dataset | Family | Native restoration | Solver restoration | Native difference from full (pp) | Solver difference from full (pp) |',
        '|---|---|---:|---:|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot'];best=data['fit']['chosen_before_endpoint']
    scores=data['results']['confirmation']['metrics']
    v=[scores[r]['arms'][f'{p}_{best}'] for r in ('native','solver')]
    lines.append(f"| {ds} | {best} | {100*v[0]['fraction_of_full_minus_retied']:.1f}% | {100*v[1]['fraction_of_full_minus_retied']:.1f}% | {pp(v[0]['difference_from_full_pp'])} | {pp(v[1]['difference_from_full_pp'])} |")
    w=[data['width_results']['confirmation']['results'][r]['paired'] for r in ('native','solver')]
    lines.append(f"| {ds} | pruned_gelu_256 | {100*w[0][f'{p}_256_fraction_restored']['mean']:.1f}% | {100*w[1][f'{p}_256_fraction_restored']['mean']:.1f}% | {pp(w[0][f'{p}_256_minus_full_pp'])} | {pp(w[1][f'{p}_256_minus_full_pp'])} |")
lines+=['','### Does a constant private update suffice?','',
        'The fixed rank-64 deployment family was selected by local squared error before endpoint evaluation. The input-independent control emits the calibration mean private output at every position. It adds 768 values beyond the re-tied scaffold. The final columns compare the chosen 64-unit map against that constant on the independent solver suffix.',
        '', '| Dataset / slot | Chosen width-64 family | Constant native / solver (%) | Width64 native / solver (%) | Width64 minus constant, native (pp) | Width64 minus constant, solver (pp) |',
        '|---|---|---:|---:|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot'];best=data['fit']['chosen_before_endpoint']
    tab=data['constant']['confirmation']
    for site in [p,p+1]:
        con=f'{site}_constant';chosen=f'{site}_{best}'
        a,b=tab['native'],tab['solver']
        lines.append(f"| {ds} / {site} | {best} | {dual(a[con]['agreement'],b[con]['agreement'])} | {dual(a[chosen]['agreement'],b[chosen]['agreement'])} | {pp(a[con]['width64_minus_this_pp'])} | {pp(b[con]['width64_minus_this_pp'])} |")
lines+=['','On the screening prefix, adding the calibrated mean residual to the existing shared MLP also costs 768 parameters. Each entry gives native / solver agreement in percent.','',
        '| Dataset / slot | Constant alone | Shared MLP plus mean residual |','|---|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot']
    screen=data['constant']['screen']
    for site in (p,p+1):
        vals=[dual(screen['native'][f'{site}_{arm}']['agreement'],screen['solver'][f'{site}_{arm}']['agreement']) for arm in ('constant','shared_offset')]
        lines.append(f'| {ds} / {site} | '+' | '.join(vals)+' |')

lines += ['', '### Local family screen','',
          'All variants were fitted on the same 8,192 native-length activation positions per dataset, using real Gaussian generator inputs to the trained models and a forward hook on the private MLP. A separate 2,048 positions per corpus selected the peak width-64 family. The table shows all arms on the initial endpoint prefix (32 LM1B, 12 OWT); each cell gives native / solver agreement (%). Only the locally chosen family and the separately specified pruned-GELU width comparison have solver-suffix confirmation. A pruned-GELU width-256 value for slot 0 appears in the held-out table above.',
          '', '| Dataset / slot | Affine64 | Shared + residual64 | GELU64 | Affine256 | Shared + residual256 | GELU256 |',
          '|---|---:|---:|---:|---:|---:|---:|']
for ds,data in rows.items():
    p=data['fit']['export']['slot'];v=data['results']['screen']['metrics']
    for site in [p,p+1,0]:
        vals=[]
        for w in (64,256):
            for method in ('affine','shared_residual','pruned_gelu'):
                k=f'{site}_{method}_{w}'
                vals.append(dual(v['native']['arms'][k]['agreement'],v['solver']['arms'][k]['agreement']) if k in v['native']['arms'] else '—')
        lines.append(f'| {ds} / {site} | '+' | '.join(vals)+' |')
lines+=['',
'Width counts the retained hidden units. For the direct affine model it also bounds the rank of the fitted linear component. The affine model fits a centered, input-covariance-whitened reduced-rank ridge regression to the private pre-gate output. The residual version fits the private-minus-shared output at the same input. The pruned GELU retains incoming weights and biases of private channels ranked by their observed squared activation times squared outgoing weight norm, then refits the outgoing weights with centered ridge. The chosen rank-64 models leave 23.8% (LM1B) and 62.7% (OWT) of private output energy as squared error on local validation; relative to re-tying the same errors are 5.0% and 0.87%. The re-tied reference substitutes the local scaffold’s trained shared bank after training. A separately optimized all-shared model can score substantially higher. Family selection targeted local output MSE and can disagree with endpoint fidelity rankings, as the LM1B screening prefix shows. The slot also retains its original gate and skip path even when the local output is constant.',
'',
'### Standalone exports',
'',
'Each safetensors file contains all unique learned and frozen weights, 32 rotary buffer scalars, and an embedded DIT configuration. The loader constructs the folded 12-block architecture directly and installs the single trained shared MLP plus the compact site module. No original model, optimizer or historical checkpoint is loaded by the deployment path. These are FP32 stored weights with the project’s CPU BF16 native inference path. Each exported model reproduced an archived sample with alternative weight loaders disabled. A separate seed-61915 check ran the released DIT forward method for the LM1B peak256 and OWT peak64 exports and reproduced all 128 and 1,024 sampler tokens respectively. The table reports actual parameter and file counts.',
'',
'| Dataset | Family | Whole-model parameters | Peak file and actual size | Matched successor |',
'|---|---|---:|---|---|']
for ds,data in rows.items():
    f=data['fit'];p=f['export']['slot']
    for family,n,path,succ,bytes_ in [(f['chosen_before_endpoint'],f['export']['parameters'],'compact64.safetensors','compact64_successor.safetensors',f['artifact_bytes']),
                                      ('pruned_gelu_256',data['width_fit']['exports'][str(p)]['parameters'],'compact256_pruned_gelu.safetensors','compact256_pruned_gelu_successor.safetensors',data['width_fit']['exports'][str(p)]['bytes'])]:
        lines.append(f'| {ds} | {family} | {n:,} | [Peak]({ds}/{path}), {bytes_:,} bytes | [Successor]({ds}/{succ}) |')
lines+=['',
'Relative to the trained full-private architecture (59,087,930 LM1B or 89,422,162 OWT parameters), width 64 removes 4,623,296 parameters and width 256 removes 4,328,192. These correspond to 7.82% / 7.33% whole-model savings on LM1B and 5.17% / 4.84% on OWT. The shared MLP, lexical embeddings and output projection are included in those denominators.',
'',
'From the repository root, the sample command accepts a single exported file and writes one-step token IDs. It needs the CPU Torch environment, safetensors and the repository model code. Each numerical worker used two pinned CPU cores. The OWT width and constant controls ran concurrently on separate pairs.',
'',
'```bash',
'OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=1 python -m depth_as_time.compact_commitment_mlp sample \\',
'  depth_as_time/results/commitment_policy/compact_mlp/LM1B/compact256_pruned_gelu.safetensors \\',
'  --seed 61885 --n 1 --out /tmp/compact_lm1b_tokens.npz',
'```',
'',
'The original FMLM and FLM128 endpoints in the solver archives share initial noise (seed 61453). Every scored native original and primary full/re-tied model check matched its existing token archive. The width test used the untouched solver suffix for the 256 comparison and seed 61885 for an independent native-only replication. Two finite checkpoints and sequence-conditional intervals limit generalization. Local shrinking changes a previously trained scaffold; the comparisons do not identify the best architecture after full retraining, measure real-text likelihood, or establish a latency advantage.',
'',
'[Released DIT forward check](../public_forward.json) · [Initial protocol](PROTOCOL.md) · [Width follow-up protocol](WIDTH_PROTOCOL.md) · [Constant control protocol](CONSTANT_PROTOCOL.md) · [Artifact and fidelity audit](audit.json) · [LM1B guarded load checks](LM1B/deployment_check.json) · [OWT guarded load checks](OWT/deployment_check.json) · [LM1B width statistics](LM1B/width_results.json) · [OWT width statistics](OWT/width_results.json) · [LM1B complete family statistics](LM1B/results.json) · [OWT complete family statistics](OWT/results.json)']
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
