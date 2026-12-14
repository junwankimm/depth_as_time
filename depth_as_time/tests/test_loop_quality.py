import unittest

from depth_as_time.loop_quality import route_indices, flow_update


class LoopQualityTests(unittest.TestCase):
    def test_routes_preserve_order_and_actual_recurrence(self):
        self.assertEqual(route_indices('base'), list(range(12)))
        middle = route_indices('middle')
        self.assertEqual(middle, list(range(8)) + list(range(4, 8)) + list(range(8, 12)))
        late = route_indices('late')
        self.assertEqual(late, list(range(12)) + list(range(8, 12)))
        self.assertEqual(len(middle), len(late))
        self.assertEqual([middle.count(i) for i in range(12)], [1]*4+[2]*4+[1]*4)
        with self.assertRaises(ValueError):
            route_indices('unknown')

    def test_flow_update_identity_endpoint_and_known_interpolation(self):
        self.assertEqual(flow_update(2., 8., .2, .2), 2.)
        self.assertEqual(flow_update(2., 8., .2, 1.), 8.)
        self.assertAlmostEqual(flow_update(2., 8., .2, .6), 5.)


if __name__ == '__main__':
    unittest.main()
