import unittest
import numpy as np

from depth_as_time.toy.probe_matched_components import target_variance, mse_transition_slot, sensitivity_contrast, endpoint_moments, center_span_projector, deformation_parts


class MatchedComponentTests(unittest.TestCase):
    def test_variance_normalization_is_shared_by_matched_marginals(self):
        self.assertEqual(target_variance([[0,0],[1,1]],2,0), .5)
        self.assertEqual(target_variance([[0,0],[1,1]],2,.25), .625)
        self.assertEqual(target_variance([[0,0],[0,1]],2,0), .25)

    def test_endpoint_moments_use_unbiased_covariance_and_analytic_target(self):
        samples=np.array([[[1.,0.]],[[0.,1.]]])
        result=endpoint_moments(samples,[[0],[1]],2,.25)
        self.assertEqual(result['mean_trace_covariance'],1.)
        self.assertEqual(result['analytic_mean_trace_covariance'],.625)
        self.assertEqual(result['trace_covariance_ratio'],1.6)
        self.assertEqual(result['mean_squared_mean_error'],0.)
        self.assertEqual(result['mode_orthogonal_dimension_by_position'],[1])
        self.assertAlmostEqual(result['mode_orthogonal_trace_by_position'][0],0.)
        self.assertEqual(result['analytic_mode_orthogonal_trace_by_position'],[.0625])
        # Add variability purely orthogonal to the two centers' difference.
        noise_only=np.array([[[1.,1.]],[[0.,0.]]])
        noisy=endpoint_moments(noise_only,[[0],[1]],2,.25)
        self.assertAlmostEqual(noisy['mode_orthogonal_trace_by_position'][0],1.)
        self.assertAlmostEqual(noisy['mode_orthogonal_trace_ratio'],16.)
        self.assertLess(result['normalized_mean_squared_mean_error_debiased'],0.)
        with self.assertRaises(ValueError): endpoint_moments(samples[:1],[[0],[1]],2,0.)

    def test_intervention_projection_is_orthogonal_and_preserves_total_energy(self):
        projector=center_span_projector([[0,0],[1,0],[1,1]],3)
        np.testing.assert_allclose(projector@projector,projector,atol=1e-14)
        np.testing.assert_allclose(projector,projector.transpose(0,2,1),atol=1e-14)
        delta=np.random.default_rng(10).normal(size=(7,2,3))
        parallel=np.einsum('blv,lvw->blw',delta,projector)
        perpendicular=delta-parallel
        np.testing.assert_allclose((parallel**2+perpendicular**2).sum((1,2)),(delta**2).sum((1,2)),atol=1e-14)
        center_difference=np.eye(3)[[0,0]]-np.eye(3)[[1,1]]
        np.testing.assert_allclose(np.einsum('lv,lvw->lw',center_difference,projector),center_difference,atol=1e-14)

    def test_output_deformation_separates_mean_shift_from_variation(self):
        result=deformation_parts([1.,9.],np.array([[4.,0.]]))
        self.assertEqual(result['total_mse'],5.)
        self.assertEqual(result['mean_shift_mse'],4.)
        self.assertEqual(result['sample_varying_mse'],1.)
        self.assertEqual(result['mean_shift_fraction'],.8)
        with self.assertRaises(ValueError):deformation_parts([0.,0.],np.array([[4.,0.]]))

    def test_progress_uses_error_reduction_before_interventions(self):
        self.assertEqual(mse_transition_slot([.5,.4,.1,.09,0]),1)

    def test_mse_contrast_sign_means_more_mlp_disruption(self):
        rows=[]
        for r in range(5):
            for d in range(5):
                for c in ('attention','mlp'):
                    error = .1 if c=='attention' else (.8 if r==2 else .3)
                    if d in (1,2,3): error=20
                    rows.append({'recipient':r,'donor':d,'component':c,'oracle_norm_matching':True,
                                 'normalized_output_mse':[error,error], 'token_agreement':[1-error,1-error]})
        result=sensitivity_contrast(rows,5,2,'normalized_output_mse')
        np.testing.assert_allclose(result['per_sequence'],[.5,.5])
        self.assertEqual(result['donors'],[0,4])
        agreement=sensitivity_contrast(rows,5,2,'token_agreement')
        np.testing.assert_allclose(agreement['per_sequence'],[.5,.5])


if __name__=='__main__': unittest.main()
