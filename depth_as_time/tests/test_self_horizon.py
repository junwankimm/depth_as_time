import unittest
import numpy as np
from depth_as_time.probe_self_horizon import nested_sources, conditional_summary
from depth_as_time.probe_time_calibration import sequence_splits

class SelfHorizonTests(unittest.TestCase):
    def test_nested_controls_preserve_baseline_and_split_membership(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(16,3,2)).astype(np.float32)
        splits=sequence_splits(16,9)
        sources,meta=nested_sources({'answer':x,'layer_0':x+1,'layer_1':2*x+2},splits,19)
        for key in ('layer_1','shuffled_layer_1'):
            np.testing.assert_array_equal(sources[key][...,:4],sources['baseline'])
        mapping=np.array(meta['shuffle_sequence_ids'])
        for ids in splits.values():
            self.assertEqual(set(mapping[ids]),set(ids));self.assertTrue(np.all(mapping[ids]!=ids))
        altered={'answer':x.copy(),'layer_0':x+1,'layer_1':2*x+2}
        altered['answer'][splits['test']]+=9999
        _,after=nested_sources(altered,splits,19)
        self.assertEqual(meta['training_rms'],after['training_rms'])
    def test_selection_uses_validation_delta_and_excludes_endpoint(self):
        def rows(vals,tests):
            return {f'tau_{i}':{'validation_r2':v,'r2':t,'per_sequence_sse':[1-t]*3,'per_sequence_sst':[1]*3} for i,(v,t) in enumerate(zip(vals,tests))}
        base=rows([.1]*9,[.2]*9)
        aug=rows([.2,.4,.3,.2,.1,.1,.1,.1,.99],[.99,.3,.8,.1,.1,.1,.1,.1,1.])
        null=rows([.1]*9,[.1]*9)
        result=conditional_summary(base,aug,null,bootstrap=20)
        self.assertEqual(result['validation_selected_nonterminal_index'],1)
        self.assertAlmostEqual(result['selected_test_delta_r2'],.1)
        self.assertEqual(len(result['test_delta_r2_by_tau']),9)
    def test_linear_fixture_distinguishes_added_signal_from_shuffled_capacity(self):
        rng=np.random.default_rng(8);n,p,d=128,8,2;splits=sequence_splits(n,1)
        answer=rng.normal(size=(n,p,d)).astype(np.float32)
        h0=rng.normal(size=(n,p,d)).astype(np.float32)
        h=rng.normal(size=(n,p,d)).astype(np.float32)
        xs,_=nested_sources({'answer':answer,'layer_0':h0,'layer_1':h},splits,7)
        target=2*h+answer
        from depth_as_time.probe_time_calibration import center_positions,score_predictions
        y,_=center_positions(target,splits['train']);scores={}
        for name in ('baseline','layer_1','shuffled_layer_1'):
            x=xs[name];w=np.linalg.lstsq(x[splits['train']].reshape(-1,x.shape[-1]),y[splits['train']].reshape(-1,d),rcond=None)[0]
            scores[name]=score_predictions(y[splits['test']],x[splits['test']]@w)['r2']
        self.assertGreater(scores['layer_1'],.9999)
        self.assertLess(scores['baseline'],.4);self.assertLess(scores['shuffled_layer_1'],.4)

if __name__=='__main__':unittest.main()
