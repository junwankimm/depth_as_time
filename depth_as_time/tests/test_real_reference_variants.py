import unittest
from depth_as_time.probe_real_reference import model_variants


class ModelVariantsTest(unittest.TestCase):
    def test_single_capacity_reference_and_pair_contrast(self):
        self.assertEqual(model_variants({'attention_only': {'source_model': {}}, 'contrast': {'mmd': 0}}), ['attention_only'])
        self.assertEqual(model_variants({'anchor6': {'source_model': {}}, 'anchor7': {'source_model': {}},
                         'anchor6_minus_anchor7': {'n1024': {}}}), ['anchor6', 'anchor7'])

    def test_no_model_rows_rejected(self):
        with self.assertRaises(ValueError): model_variants({'contrast': {'mmd': 0}})


if __name__ == '__main__': unittest.main()
