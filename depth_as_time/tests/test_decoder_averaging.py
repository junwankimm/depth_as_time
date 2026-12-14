import importlib.util
import unittest
import numpy as np


class DecoderAveragingTests(unittest.TestCase):
    def test_stream_averages_probabilities_not_logits(self):
        from depth_as_time.elf.probe_decoder_averaging import accumulate_probability_mean
        p, q = np.array([[.9, .1]]), np.array([[.6, .4]])
        total = accumulate_probability_mean(None, np.log(p), 2)
        total = accumulate_probability_mean(total, np.log(q), 2)
        np.testing.assert_allclose(total, [[.75, .25]])
        geometric = np.sqrt(p*q); geometric /= geometric.sum(-1, keepdims=True)
        self.assertGreater(np.max(abs(total-geometric)), .02)

    def test_js_analytic_bounds_and_same_decoder_identity(self):
        from depth_as_time.elf.probe_decoder_averaging import probability_js, token_scores
        p, q = np.array([[1., 0.]]), np.array([[0., 1.]])
        np.testing.assert_allclose(probability_js(p, q), [np.log(2)])
        np.testing.assert_array_equal(probability_js(p, p), [0.])
        p = np.array([[[.8, .2], [.3, .7]]])
        score = token_scores(p, np.log(p))
        np.testing.assert_allclose(score['jsd'], 0, atol=1e-15)
        np.testing.assert_allclose(score['kl'], 0, atol=1e-15)
        np.testing.assert_array_equal(score['agreement'], 1.)

    def test_grid_variation_is_separate_from_decode_mean_gap(self):
        from depth_as_time.elf.probe_decoder_averaging import entropy, probability_js
        p, q = np.array([[1., 0.]]), np.array([[0., 1.]])
        mixture = (p+q)/2
        variation = entropy(mixture) - (entropy(p)+entropy(q))/2
        np.testing.assert_allclose(variation, [np.log(2)])
        np.testing.assert_array_equal(probability_js(mixture, mixture), [0.])

    def test_two_by_two_signed_contrasts_retain_interaction(self):
        from depth_as_time.elf.probe_decoder_averaging import factorial_contrasts
        cells = {k: np.array([v]) for k,v in [('mean_teacher',1),('mean_student',3),('student_teacher',4),('student_student',9)]}
        result = factorial_contrasts(cells)
        self.assertEqual(result['decoder_at_mean'], 2)
        self.assertEqual(result['decoder_at_student'], 5)
        self.assertEqual(result['latent_under_teacher'], 3)
        self.assertEqual(result['latent_under_student'], 6)
        self.assertEqual(result['interaction'], 3)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch unavailable on login node')
    def test_torch_probability_metrics_match_cpu_formulas(self):
        import torch
        from depth_as_time.elf.probe_decoder_averaging import accumulate_probability_mean, token_scores
        p = np.array([[[.7,.2,.1],[.1,.3,.6]]])
        q = np.array([[[.4,.4,.2],[.3,.5,.2]]])
        expected = token_scores(p, np.log(q))
        got = token_scores(torch.tensor(p), torch.tensor(np.log(q)), exp=torch.exp, log=torch.log)
        for key in expected:
            np.testing.assert_allclose(got[key].numpy(), expected[key], atol=1e-14)
        mean = accumulate_probability_mean(None, torch.tensor(np.log(p)), 2, exp=torch.exp)
        mean = accumulate_probability_mean(mean, torch.tensor(np.log(q)), 2, exp=torch.exp)
        np.testing.assert_allclose(mean.numpy(), (p+q)/2)


if __name__ == '__main__':
    unittest.main()
