"""Check abstention, independent readouts, native trace replay and result provenance."""
import json
from pathlib import Path

import numpy as np

from depth_as_time.select_commitment_slot import select_commitment_slot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def check():
    # Target ID 9 matches at the input, switches away, and returns at depth 2.
    frames = np.array([[9,1,2,5],[7,1,4,5],[9,6,4,5],[9,6,4,5]])
    result=select_commitment_slot(frames, special_ids=[5])
    p=result['non_special']
    assert p['commit_counts_by_output_depth']==[0,1,2,0] and p['peak_slot']==1
    assert p['adjacent_churn']['counts_by_block']==[2,2,0] and p['adjacent_churn']['status']=='tie'
    assert result['all_tokens']['commit_counts_by_output_depth']==[1,1,2,0]
    embedded=select_commitment_slot(np.zeros((3,2,7),int))['non_special']
    assert embedded['peak_depth']==0 and embedded['peak_slot'] is None
    assert embedded['adjacent_churn']['status']=='no_support'
    empty=select_commitment_slot(np.zeros((3,2,7),int),[0])
    assert empty['non_special']['status']=='no_support' and empty['non_special']['peak_slot'] is None
    tied=select_commitment_slot(np.array([[0,0],[1,0],[1,2]]))['non_special']
    assert tied['tied_depths']==[1,2] and tied['peak_slot'] is None
    for trace in [np.empty((1,1,3),int),np.empty((4,0,2),int),np.ones((2,2,2),float),-np.ones((2,1,1),int)]:
        try:
            select_commitment_slot(trace)
        except ValueError:
            pass
        else:
            raise AssertionError(trace)
    d=json.loads((HERE/'selector_stability.json').read_text())
    verified={}
    for ds in ('LM1B','OWT'):
        with np.load(HERE/f'selector_{ds}_replay.npz') as data:
            replay=data['traces']
        meta=d[ds]['sources']['cpu_trace']
        with np.load(ROOT/meta['path']) as data:
            original=data['s_tokens'][:2].swapaxes(0,1)
        np.testing.assert_array_equal(replay,original)
        first=json.loads((HERE/f'selector_{ds}_replay.json').read_text())
        result=select_commitment_slot(replay,first['special_ids_excluded'])
        assert result['non_special']==first['non_special'] and result['all_tokens']==first['all_tokens']
        h=ROOT/'continuation_20261103/horizon_transition_seed20261231/n256'/f'{ds.lower()}.json'
        cached=json.loads(h.read_text())['rulers']['full_denoiser']
        recomputed=d[ds]['full']['horizon_trace']['non_special']['permanent']
        assert recomputed['counts']==cached['counts'] and recomputed['peak_slot']==cached['peak_slot']
        verified[ds]={'replayed_argmax_ids':int(replay.size),'historical_13_depth_counts_exact':True,
                      'direct_output_equals_trace_output':True}
    return verified


if __name__=='__main__':
    print(json.dumps(check(),indent=2))
