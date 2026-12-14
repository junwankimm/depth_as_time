import unittest
from pathlib import Path
import numpy as np


class RealReferenceTests(unittest.TestCase):
    def test_literal_special_encoding_and_map_remainder(self):
        from depth_as_time.prepare_lm1b_reference import pack_batch, load_repository_preprocessing
        detok, group = load_repository_preprocessing(Path('dataloader.py'))
        class Tokenizer:
            bos_token, eos_token = '[CLS]', '[SEP]'
            bos_token_id, eos_token_id = 101, 102
            def encode(self, text): return [101, 102, 102] if text == self.eos_token else [101, 101, 102]
            def __call__(self, texts, **kwargs):
                self.assertions = kwargs
                return {'input_ids': [[int(x) for x in text.split()] for text in texts]}
        tokenizer = Tokenizer()
        # Actual dataloader appends101 per sentence and wraps with101 at both ends.
        ids, dropped = pack_batch(['5 6', '7 8'], tokenizer, detok, group, length=6)
        np.testing.assert_array_equal(ids, [[101, 5, 6, 101, 7, 101]])
        self.assertEqual(dropped, 2)
        self.assertFalse(tokenizer.assertions['add_special_tokens'])
        # Remainders from separate map batches must never spill into another batch.
        a, _ = pack_batch(['5 6'], tokenizer, detok, group, length=6)
        b, _ = pack_batch(['7 8'], tokenizer, detok, group, length=6)
        self.assertEqual(len(a) + len(b), 0)


if __name__ == '__main__': unittest.main()
