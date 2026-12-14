import unittest
import numpy as np
from depth_as_time.prepare_no_exception_audit import audit_metadata

class AuditSchemaTests(unittest.TestCase):
 def test_teacher_metadata_added_without_modifying_scientific_rows(self):
  original={'args':{'n':2},'models':{'shared_mlp5':{'agreement':.5}},'actual_teacher_tokens_exact':True}
  got=audit_metadata(original,np.array([[1,1,2,2],[3,3,3,3]]))
  self.assertEqual(got['models'],original['models']);self.assertNotIn('teacher',original)
  self.assertAlmostEqual(got['teacher']['entropy'],np.log(2)/2)
  with self.assertRaises(ValueError):audit_metadata(original,np.zeros((1,4),dtype=int))

if __name__=='__main__':unittest.main()
