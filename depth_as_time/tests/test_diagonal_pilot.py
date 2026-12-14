import unittest
from types import SimpleNamespace
import numpy as np
from depth_as_time.probe_diagonal_rollout import euler_update, query_hidden, ruler_distances

class DiagonalPilotTests(unittest.TestCase):
    def test_explicit_diagonal_arguments_are_both_present(self):
        calls=[];lens=SimpleNamespace(hidden_states=lambda *args:calls.append(args))
        query_hidden(lens,'model','state',.5,True)
        query_hidden(lens,'model','state',.5,False)
        self.assertEqual(calls,[('model','state',.5,.5),('model','state',.5)])
    def test_constant_denoiser_euler_has_known_linear_flow(self):
        z=np.array([[-1.,2.]]);p=np.array([[.3,.7]]);x=z.copy()
        times=[0.,.1,.45,.8,.95]
        for s,t in zip(times[:-1],times[1:]):
            x=euler_update(x,p,s,t,eps=0)
            np.testing.assert_allclose(x,(1-t)*z+t*p,rtol=1e-14,atol=1e-14)
    def test_ruler_reports_stable_distinct_times_and_retains_unstable_mismatch(self):
        rng=np.random.default_rng(19);x=rng.normal(size=(8,4,3,2)).astype(np.float32)
        r=ruler_distances(x,x.copy())
        self.assertEqual(r['nonzero_query_matching_fraction'],1.)
        self.assertEqual(r['mean_same_time_mse'],0.)
        moved=np.roll(x,1,axis=0)
        r=ruler_distances(x,moved)
        self.assertLess(r['nonzero_query_matching_fraction'],.2)
        self.assertGreater(r['mean_same_time_mse'],0.)

if __name__=='__main__':unittest.main()
