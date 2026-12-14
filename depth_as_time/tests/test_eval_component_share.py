import unittest
from depth_as_time import eval_component_share as ev


class EvaluationMetadataTests(unittest.TestCase):
    def test_manifest_and_checkpoint_must_describe_same_experiment(self):
        self.assertTrue(hasattr(ev, 'checked_metadata'))
        manifest = {'teacher': 'model_a', 'donor': 5, 'variant': 'anchor7'}
        actual = dict(manifest, anchor_init='own', anchor_source=None)
        self.assertEqual(ev.checked_metadata(manifest, actual), actual)
        for key, value in [('teacher', 'model_b'), ('donor', 0),
                           ('anchor_init', 'shared'), ('anchor_source', 6)]:
            with self.assertRaisesRegex(ValueError, key):
                ev.checked_metadata(manifest, dict(actual, **{key: value}))


if __name__ == '__main__':
    unittest.main()
