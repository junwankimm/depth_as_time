import unittest
import numpy as np
from depth_as_time.probe_no_exception_features import verify_generation_arrays

class FeatureGenerationTests(unittest.TestCase):
 def test_both_student_prefix_and_full_teacher_are_required(self):
  original=np.arange(1024*128).reshape(1024,128)%30522;student=(original+1)%30522
  full={'teacher_tokens':original,'student_tokens':student};prefix={k:v[:256].copy() for k,v in full.items()}
  self.assertTrue(verify_generation_arrays(full,prefix,original)['n256_prefix_teacher_and_student_exact'])
  bad={k:v.copy() for k,v in prefix.items()};bad['student_tokens'][0,0]+=1
  with self.assertRaises(AssertionError):verify_generation_arrays(full,bad,original)
  bad=original.copy();bad[900,0]+=1
  with self.assertRaises(AssertionError):verify_generation_arrays(full,prefix,bad)

if __name__=='__main__':unittest.main()
