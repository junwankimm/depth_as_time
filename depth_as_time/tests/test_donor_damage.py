from types import SimpleNamespace
import unittest
import numpy as np
from depth_as_time.probe_donor_damage import substitute_mlp_projection,summarize_ranking

class DonorDamageTests(unittest.TestCase):
    def test_projection_only_and_exception_restoration(self):
        blocks=[SimpleNamespace(mlp=object(),norm2=object(),adaLN_modulation=object()) for _ in range(3)]
        model=SimpleNamespace(blocks=blocks);original=blocks[1].mlp;norm=blocks[1].norm2;mod=blocks[1].adaLN_modulation
        with self.assertRaises(RuntimeError):
            with substitute_mlp_projection(model,1,0):
                self.assertIs(blocks[1].mlp,blocks[0].mlp);self.assertIs(blocks[1].norm2,norm);self.assertIs(blocks[1].adaLN_modulation,mod)
                raise RuntimeError('deliberate')
        self.assertIs(blocks[1].mlp,original)
    def test_primary_kl_rank_excludes_self_and_ignores_token_ranking(self):
        kl=np.array([[0.,1.,2.]]*8);damage=np.array([[0.,.9,.1]]*8);jump=np.zeros_like(kl)
        result=summarize_ranking(kl,damage,jump,0,1)
        self.assertEqual(result['ranking'],[2,1]);self.assertEqual(result['rows'][2]['bootstrap_top_frequency'],1.)
        self.assertEqual(result['top_vs_transition']['mean'],1.)
    def test_self_nonzero_rejected(self):
        with self.assertRaises(ValueError):summarize_ranking(np.ones((4,3)),np.zeros((4,3)),np.zeros((4,3)),0,1)

if __name__=='__main__':unittest.main()
