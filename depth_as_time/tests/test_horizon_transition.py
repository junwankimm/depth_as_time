import unittest
import numpy as np
from depth_as_time.probe_horizon_transition import interval_hidden, transition_summary, shift_eligibility
class HorizonTransitionTests(unittest.TestCase):
    def test_explicit_two_argument_query(self):
        class Lens:
            def hidden_states(self,*args):return args
        self.assertEqual(interval_hidden(Lens(),'model','z',.5),('model','z',0.,.5))
    def test_earliest_permanent_match_uses_own_final_and_excludes_specials(self):
        # token0 settles at2; token1 settles at1; token2 is special at final.
        x=np.array([[[1,3,8]],[[2,4,7]],[[5,4,8]],[[5,4,9]]])
        x=np.repeat(x,6,axis=1)
        m,c=transition_summary(x,[9],bootstrap=100)
        np.testing.assert_array_equal(c[0],[2,1,3]);self.assertEqual(m['counts'],[0,6,6,0])
        self.assertFalse(m['unique_peak']);self.assertEqual(m['valid_tokens'],12)
    def test_sequence_bootstrap_not_independent_tokens(self):
        x=np.zeros((4,8,10),int);x[2:]=1
        m,c=transition_summary(x,[],bootstrap=100)
        self.assertEqual(m['peak_depth'],2);self.assertEqual(m['bootstrap_strict_winner_frequency'],1.)
        self.assertEqual(m['count_percentiles95'][2],[80.,80.])
    def test_eligibility_requires_known_full_peak_and_reliable_different_short_peak(self):
        f={'peak_depth':7,'unique_peak':True};s={'peak_depth':5,'unique_peak':True,'bootstrap_strict_winner_frequency':.96}
        self.assertTrue(shift_eligibility(f,s,6)['eligible'])
        self.assertFalse(shift_eligibility(f,{**s,'bootstrap_strict_winner_frequency':.94},6)['eligible'])
        self.assertFalse(shift_eligibility(f,{**s,'peak_depth':7},6)['eligible'])
        self.assertFalse(shift_eligibility(f,s,4)['eligible'])
if __name__=='__main__':unittest.main()
