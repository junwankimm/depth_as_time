import unittest
import numpy as np
from depth_as_time.toy.diagnose_gaussian_semigroup import exact_delta_coefficient, gaussian_variance


class GaussianSemigroupTests(unittest.TestCase):
    def test_endpoint_and_diagonal_match_analytic_gaussian(self):
        self.assertAlmostEqual(float(exact_delta_coefficient(0.,1.)),.25)
        t=np.linspace(0,.999,200)
        np.testing.assert_allclose(exact_delta_coefficient(t,t),t*.25**2/gaussian_variance(t),rtol=1e-14,atol=1e-14)

    def test_two_time_coefficient_recovers_exact_flow_for_all_intervals(self):
        rng=np.random.default_rng(19)
        s=rng.uniform(0,.999,10000);t=s+rng.random(len(s))*(1-s)
        coefficient=exact_delta_coefficient(s,t)
        flow=(1-t)/(1-s)+(t-s)/(1-s)*coefficient
        np.testing.assert_allclose(flow,np.sqrt(gaussian_variance(t)/gaussian_variance(s)),rtol=1e-12,atol=1e-12)


if __name__=='__main__':unittest.main()
