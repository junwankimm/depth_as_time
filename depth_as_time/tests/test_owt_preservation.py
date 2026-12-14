import unittest
import numpy as np
from depth_as_time import owt_preservation as P

class OWTPreservationTests(unittest.TestCase):
    def test_source_specials_remove_all_boundaries_preserve_remaining_chunk(self):
        ids=np.full((2,1024),7,dtype=np.int64);ids[0,:5]=[50256,8,50256,9,50257]
        kept,counts=P.clean_source_ids(ids)
        self.assertEqual(kept[0][:3],[8,9,7]);self.assertEqual(counts['eos_per_sequence'],[2,0]);self.assertEqual(counts['pad_per_sequence'],[1,0])
        self.assertEqual(counts['clean_source_lengths'],[1021,1024])
    def test_empty_and_out_of_vocabulary_sequences_fail_without_dropping(self):
        for ids in [np.full((1,1024),50256),np.full((1,1024),50258),np.full((1,128),7)]:
            with self.assertRaises(ValueError):P.clean_source_ids(ids)
    def test_last_valid_index_uses_mask_not_eos_token_id(self):
        mask=np.array([[1,1,1,0],[1,1,0,0]])
        np.testing.assert_array_equal(P.last_valid_indices(mask),[2,1])
        for bad in [np.array([[0,0]]),np.array([[1,0,1]])]:
            with self.assertRaises(ValueError):P.last_valid_indices(bad)
    def test_independent_mmd_and_paired_contrast_use_shared_reference(self):
        rng=np.random.default_rng(8);f={k:rng.normal(size=(8,3)) for k in P.SETS};f['calibration_c']=rng.normal(size=(5,3))
        out=P.mmd_scores(f)
        from depth_as_time.probe_real_reference import independent_mmd,conditional_contrast_se
        from depth_as_time.probe_generation_distribution import squared_distances
        s=out['sigma2'];kernel=lambda x,y:np.exp(-squared_distances(x,y)/(2*s));r=f['original_b'];rr=kernel(r,r)
        for key in P.CANDIDATES:self.assertAlmostEqual(out['scores'][key]['mmd2_u'],independent_mmd(kernel(f[key],f[key]),rr,kernel(f[key],r)))
        self.assertNotIn('ci95',out['scores']['original_a'])
        d=out['phase_minus_native'];self.assertAlmostEqual(d['mmd2_difference'],out['scores']['phase_a']['mmd2_u']-out['scores']['native_a']['mmd2_u'])
    def test_set_protocol_rejects_reused_noise_or_wrong_shapes(self):
        m={'sets':{k:{'seed':P.SEEDS[k],'n':256 if k=='calibration_c' else 1024,'shape':[256 if k=='calibration_c' else 1024,1024]} for k in P.SETS}}
        P.validate_sets(m)
        m['sets']['original_b']['seed']=P.SEEDS['original_a']
        with self.assertRaises(ValueError):P.validate_sets(m)

if __name__=='__main__':unittest.main()
