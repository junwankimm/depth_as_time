import unittest
import numpy as np
from depth_as_time.elf.summarize_endpoint_error import decompose, scalar_fit


class EndpointErrorTest(unittest.TestCase):
    def test_hand_derived_two_grid_decomposition(self):
        student = np.array([[[2., 2.]]])
        targets = np.array([[[[1., 1.]]], [[[3., 5.]]]])
        mean, d = decompose(student, targets)
        np.testing.assert_array_equal(mean, [[[2., 3.]]])
        np.testing.assert_array_equal(d['student_vs_random_grid_mse'], [3.])
        np.testing.assert_array_equal(d['student_vs_finite_grid_mean_mse'], [.5])
        np.testing.assert_array_equal(d['finite_grid_target_variance'], [2.5])
        np.testing.assert_array_equal(d['estimated_infinite_grid_mean_mse'], [-2.])
        self.assertEqual(scalar_fit(student, mean), 1.25)

    def test_exact_scaling_and_invalid_grid_axis(self):
        x = np.array([[[1., 2.]], [[3., 4.]]])
        self.assertEqual(scalar_fit(x, 3*x), 3.)
        with self.assertRaises(ValueError):
            decompose(x, x[None])


if __name__ == '__main__':
    unittest.main()
