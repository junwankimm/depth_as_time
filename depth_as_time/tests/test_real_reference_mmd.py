import unittest
import numpy as np


class RealMMDTests(unittest.TestCase):
    def test_independent_cross_uses_every_pair_with_unequal_sizes(self):
        from depth_as_time.probe_real_reference import independent_mmd
        xx = np.array([[1., .3], [.3, 1.]])
        rr = np.eye(3) + .2 * (1-np.eye(3))
        xr = np.array([[.1, .4, .6], [.3, .2, .8]])
        self.assertAlmostEqual(independent_mmd(xx, rr, xr), .3+.2-2*xr.mean())

    def test_paired_reference_conditional_jackknife_matches_brute_force(self):
        from depth_as_time.probe_real_reference import independent_mmd, conditional_contrast_se
        a = np.array([[1., .3, .7], [.3, 1., .8], [.7, .8, 1.]])
        b = np.array([[1., .4, .2], [.4, 1., .6], [.2, .6, 1.]])
        ar = np.array([[.1, .7], [.4, .5], [.3, .2]])
        br = np.array([[.3, .5], [.2, .4], [.6, .4]])
        rr = np.eye(2)
        deleted = []
        for i in range(3):
            take = np.arange(3) != i
            deleted.append(independent_mmd(a[np.ix_(take, take)], rr, ar[take])-
                           independent_mmd(b[np.ix_(take, take)], rr, br[take]))
        expected = np.sqrt(2/3*np.sum((deleted-np.mean(deleted))**2))
        self.assertAlmostEqual(conditional_contrast_se(a, b, ar.mean(1), br.mean(1)), expected)


if __name__ == '__main__': unittest.main()
