import unittest
import numpy as np
from depth_as_time.conditional_residual import fit_baseline, fit_addition, train_projection

class ConditionalResidualTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(61)
        b=rng.normal(size=(32,5,4));h=rng.normal(size=(32,5,2))
        y=b@rng.normal(size=(4,3))+h@rng.normal(size=(2,3))
        splits={'train':np.arange(20),'val':np.arange(20,26),'test':np.arange(26,32)}
        return b,h,{'target':y},splits
    def test_arbitrary_in_span_map_cannot_reweight_baseline(self):
        b,h,y,s=self.fixture();base=fit_baseline(b,y,s,[.0001,.1,10])
        for added in (b,b[...,:2],b@np.array([[1.,0.],[0.,3.],[2.,1.],[-1.,2.]])):
            result=fit_addition(base,added,y,s,[.0001,.1,10])
            self.assertTrue(result['projection']['numerical_zero'])
            self.assertEqual(result['fits'],base['fits'])
            np.testing.assert_array_equal(result['predictions']['target'],base['predictions']['target'])
    def test_magnified_weak_baseline_direction_is_still_in_span(self):
        b,h,y,s=self.fixture();b=b[...,:2].copy();b[...,1]*=1e-7
        added=b[...,1:]/1e-7;y={'target':b[...,:1]+added}
        base=fit_baseline(b,y,s,[.0001,.1,10]);result=fit_addition(base,added,y,s,[.0001,.1,10])
        self.assertEqual(result['projection']['rank'],2)
        self.assertTrue(result['projection']['numerical_zero'])
        np.testing.assert_array_equal(result['predictions']['target'],base['predictions']['target'])
    def test_float32_linear_span_rounding_is_not_amplified(self):
        b,h,y,s=self.fixture();b=b.astype(np.float32)
        added=b@np.array([[1.,0.],[0.,3.],[2.,1.],[-1.,2.]],np.float32)
        base=fit_baseline(b,y,s,[.0001,.1,10]);result=fit_addition(base,added,y,s,[.0001,.1,10])
        self.assertTrue(result['projection']['numerical_zero'])
        self.assertEqual(result['fits'],base['fits'])
    def test_independent_signal_improves_without_changing_baseline(self):
        b,h,y,s=self.fixture();base=fit_baseline(b,y,s,[.0001,.01,1]);old=base['predictions']['target'].copy()
        result=fit_addition(base,h,y,s,[.0001,.01,1])
        self.assertGreater(result['fits']['target']['r2'],.99)
        self.assertGreater(result['fits']['target']['r2']-base['fits']['target']['r2'],.15)
        np.testing.assert_array_equal(base['predictions']['target'],old)
    def test_projection_uses_only_training_rows_and_handles_rank_deficiency(self):
        b,h,y,s=self.fixture();b=np.concatenate([b,b[...,:1]],-1)
        r,meta=train_projection(b,h,s['train']);changed=h.copy();changed[s['test']]+=100
        r2,meta2=train_projection(b,changed,s['train'])
        np.testing.assert_allclose(r[s['train']],r2[s['train']],atol=1e-12)
        self.assertEqual(meta['rank'],4)
        bt=b[s['train']].reshape(-1,5);rt=r[s['train']].reshape(-1,2)
        np.testing.assert_allclose(bt.T@rt,0,atol=1e-11)
    def test_zero_augmentation_validation_candidate_is_available(self):
        b,h,y,s=self.fixture();y={'target':b[...,:2]};base=fit_baseline(b,y,s,[.0001])
        h[s['val']]*=1e16
        result=fit_addition(base,h,y,s,[.0001])
        self.assertEqual(result['fits']['target']['lambda'],'no_addition')
        np.testing.assert_array_equal(result['predictions']['target'],base['predictions']['target'])

if __name__=='__main__':unittest.main()
