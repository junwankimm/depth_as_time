"""Render estimates directly from both matched precision experiments."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
data = {d:json.loads((OUT/(d+'_results.json')).read_text()) for d in ['LM1B','OWT']}


def estimate(value, interval):
    if value is None:
        return '—'
    return f'{value:+.2f} [{interval[0]:+.2f}, {interval[1]:+.2f}]'


lines = [
    '# Does transition precision rescue the same commitment group?',
    '',
    'Giving the transition MLP higher precision improves overall fidelity on both datasets. On LM1B all 13 original commitment-depth groups gain, including a larger point gain at depth 6 than at the transition output depth 7. OWT gains are smaller, with negative point estimates at depths 9 and 11. On both datasets the transition-versus-adjacent differential is unresolved by the unadjusted, historical frequency-adjusted, and exact-target analyses. Whole-sequence intervals admit effects in both directions. Precision placement transfers across these two checkpoints, while the selective token pattern seen in some learned-sharing comparisons has no clear replication here.',
    '',
    'Both generators use native, unshared attention and MLP weights. Both precision variants use Q4 matrix weights throughout except for the Q8 up- and down-projection matrices of one native MLP. That single MLP is at the native transition (LM1B block 6, OWT block 4) or immediately after it. Each pair has identical packed size. The evaluation compares the variants on the same Gaussian inputs, using the original uncompressed CPU model as the target. All 16,384 LM1B and 24,576 OWT archived original tokens reproduced exactly from seeds 60401 and 60402. A separate forward through the repository’s native DIT blocks and output head reproduced every commitment label and confidence bitwise on the first sequence of each dataset.',
    '',
    'A rescue counts when the transition-Q8 model recovers the original token and the neighbor-Q8 model misses it. A loss counts the reverse. The commitment depth is the first output depth at which the original model’s final token remains the argmax at every subsequent depth. Depth 0 reads the input embedding. The native transition output depths are 7 for LM1B and 5 for OWT.',
    '',
    '| Non-special commitment population (except overall row) | LM1B rescues / losses | LM1B gain in pp [95% CI] | OWT rescues / losses | OWT gain in pp [95% CI] |',
    '|---|---:|---:|---:|---:|',
]
for label,k in [('All positions, including specials','all_positions'),('Transition output depth','transition_output_depth'),
                ('Pooled adjacent output depths','adjacent_output_depths')]:
    r=[data[d]['groups'][k] for d in data]
    v=[f"{x['Q8_transition_rescues_vs_Q8_neighbor']:,} / {x['Q8_transition_losses_vs_Q8_neighbor']:,} | {estimate(x['gain_pp'],x['paired_sequence_ci95'])}" for x in r]
    lines.append(f'| {label} | '+ ' | '.join(v)+' |')
lines += ['', 'The contrast below subtracts the adjacent-depth gain from the transition-depth gain. A positive contrast means the precision intervention benefits transition-committing tokens more. Matching gives both groups the smaller count in every supported cell. Confidence quintiles use the original final softmax probability. Frequency uses a separate original-generator sample and the historical 0, 1–2, 3–10, and >10 count bins. Coverage is the equalized mass divided by all transition-group and adjacent-group tokens, respectively.',
          '', '| Matching | LM1B contrast in pp [95% CI] | LM1B coverage T / adjacent | OWT contrast in pp [95% CI] | OWT coverage T / adjacent |',
          '|---|---:|---:|---:|---:|']
for label,k in [('Unadjusted',None),('Frequency × confidence within sequence','frequency_confidence5_same_sequenceTrue'),
                ('Exact original token ID × confidence, pooled','ID_confidence5_same_sequenceFalse'),
                ('Exact original token ID × confidence within sequence','ID_confidence5_same_sequenceTrue')]:
    values = []
    for d,x in data.items():
        if k:
            m=x['overlap'][k]
            e=m['results']['selected_minus_neighbor_pp']
            values += [estimate(e['estimate'],e['ci95_normal']),f"{m['transition_coverage']*100:.1f}% / {m['neighbor_coverage']*100:.1f}%"]
        else:
            e=x['raw_transition_advantage_minus_neighbors_pp']
            values += [estimate(e['mean'],e['paired_bootstrap_ci95']), '100% / 100%']
    lines.append('| '+label+' | '+' | '.join(values)+' |')
lines += ['', '### All native output depths', '',
          '| Depth | LM1B positions | LM1B rescued / lost | LM1B gain in pp [95% CI] | OWT positions | OWT rescued / lost | OWT gain in pp [95% CI] |',
          '|---:|---:|---:|---:|---:|---:|---:|']
for depth in range(13):
    values=[]
    for x in data.values():
        r=x['depths'][str(depth)]
        values += [f"{r['n']:,}",f"{r['Q8_transition_rescues_vs_Q8_neighbor']} / {r['Q8_transition_losses_vs_Q8_neighbor']}",estimate(r['gain_pp'],r['paired_sequence_ci95'])]
    lines.append('| '+str(depth)+' | '+' | '.join(values)+' |')
lines += ['', 'Unadjusted intervals resample whole sequences within each evaluation-noise seed (4,000 replicates). Matched intervals use whole-sequence delete-one jackknife standard errors, recomputing the overlapping weights and applying the normal approximation. All intervals condition on these fitted checkpoints and fixed confidence bins. The JSON also provides whole-sequence percentile bootstrap intervals for the quintile adjustments, refitting the overlap weights in every resample. The OWT experiment has only 24 sequences. Rare groups and strata with little common support have limited precision. The exact-ID analysis compares positions whose original targets match, which changes the overlap population. The results describe a precision intervention on two frozen checkpoints and an original-generator fidelity endpoint.',
          '', 'The per-dataset JSON includes all depth counts, directions by input seed, each Q8 variant’s rescues and losses against uniform Q4, confidence balance, raw uncertainty, and sensitivity to one or ten confidence bins. The NPZ files preserve each original target ID, native permanent commitment depth, and final confidence. The inputs, teacher and analysis source hashes accompany the results. [LM1B](LM1B_results.json) · [OWT](OWT_results.json)',
          '', 'Run from the repository root with the project CPU Torch environment. Set PYTHONPATH to the repository root. Run collect.py and summarize.py once each per dataset, then run render.py.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
