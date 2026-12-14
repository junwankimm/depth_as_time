import tempfile
import unittest
from pathlib import Path
import numpy as np
from depth_as_time.probe_diagonal_rollout import verify_repeat_arrays

class DiagonalRepeatTests(unittest.TestCase):
    def test_repeat_checks_exact_tokens_and_hidden_not_only_histogram(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);name='self_diagonal_256';h=np.ones((2,3,4),np.float32);t=np.array([[1,2],[2,1]])
            np.save(root/(name+'_query_hidden.npy'),h);np.savez(root/'endpoint_tokens.npz',**{name:t})
            self.assertTrue(verify_repeat_arrays({name:h},{name:t},root,['self_diagonal'],256))
            with self.assertRaises(RuntimeError):verify_repeat_arrays({name:h},{name:t[:,::-1]},root,['self_diagonal'],256)
            changed=h.copy();changed[0,0,0]=np.nextafter(changed[0,0,0],np.float32(2))
            with self.assertRaises(RuntimeError):verify_repeat_arrays({name:changed},{name:t},root,['self_diagonal'],256)

if __name__=='__main__':unittest.main()
