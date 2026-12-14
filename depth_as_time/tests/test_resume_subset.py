import unittest
from depth_as_time import component_share as cs


class ResumeSubsetTests(unittest.TestCase):
    def test_resume_subset_preserves_invariants_and_rejects_new_variants(self):
        self.assertTrue(hasattr(cs, 'validate_run_resume'))
        saved = {'variants': 'anchor3,anchor4,anchor5', 'seed': 0, 'donor': 3, 'lr': 1e-4}
        cs.validate_run_resume(saved, dict(saved, variants='anchor4'))
        self.assertEqual(saved['variants'], 'anchor3,anchor4,anchor5')
        for change in [{'variants': 'anchor6'}, {'variants': 'anchor4,anchor4'},
                       {'variants': 'anchor4', 'seed': 1}, {'variants': 'anchor4', 'donor': 5}]:
            with self.assertRaises(ValueError):
                cs.validate_run_resume(saved, dict(saved, **change))


if __name__ == '__main__':
    unittest.main()
