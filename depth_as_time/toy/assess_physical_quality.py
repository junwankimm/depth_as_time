"""Apply the predeclared Gaussian quality thresholds to saved probe results."""
import argparse
import json
from pathlib import Path


def assess(maps, components):
    checks=[]
    for model in maps['models']:
        errors=[abs(q['slope_ratio']-1) for q in model['queries']
                if q['s']==q['t'] and q['s']>=.8]
        distinct=all(row['fraction_exactly_equal']<1 for row in model['adjacent_diagonal_condition_changes'][3:])
        modulation_distinct=all(row['fraction_exactly_equal']<1 for row in model['adjacent_actual_bf16_modulation_changes'][3:])
        checks.append({'tag':model['tag'],'stage':model['stage'],'max_late_diagonal_relative_error':max(errors),
                       'diagonal_pass':max(errors)<=.1+1e-12,'late_condition_distinct':distinct,
                       'late_modulation_distinct':modulation_distinct})
    variance=[]
    for cell in components['cells']:
        if cell['sigma']<=0:continue
        ratio=cell['endpoint_moments']['student']['mode_orthogonal_trace_ratio']
        variance.append({'tag':cell['tag'],'orthogonal_variance_ratio':ratio,'pass':.85<=ratio<=1.15,
                         'fit_summary':cell['fit_summary']})
    if len(checks)!=4 or len(variance)!=2:raise ValueError('Expected four continuous FLM/FMLM maps and two endpoint probes')
    map_pass=lambda items:all(x['diagonal_pass'] and x['late_condition_distinct'] and x['late_modulation_distinct'] for x in items)
    return {'map_checks':checks,'variance_checks':variance,'all_four_map_checks_pass':map_pass(checks),
            'fmlm_map_checks_pass':map_pass([x for x in checks if x['stage']=='fmlm']),
            'gaussian_variance_pass':all(x['pass'] for x in variance),
            'strict_predeclared_quality_pass':map_pass(checks) and all(x['pass'] for x in variance),
            'interpretation':'Passing these necessary Gaussian gates does not replace endpoint mode-fit reporting or establish a mechanism'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps',type=Path,required=True);p.add_argument('--components',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    result=assess(json.loads(args.maps.read_text()),json.loads(args.components.read_text()))
    with args.out.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
