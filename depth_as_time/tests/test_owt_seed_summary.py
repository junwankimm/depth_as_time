import unittest
import numpy as np
from depth_as_time.summarize_owt_training_seeds import validate_cell,paired_summary
class ReplicationSummaryTests(unittest.TestCase):
    def data(self):
        y=np.array([[1,2],[3,4]])
        common={'step':10000,'training_seed':1,'teacher':'FMLM-B-OWT','donor':3,'anchor_init':'own','anchor_source':None,'fold_batch_size':2,'parameters':{'whole_model':89422162,'blocks':11877888,'trainable':11877888}}
        rows={'anchor4':dict(common,per_sequence_agreement=[1.,.5],agreement=.75,per_sequence_kl=[1.,2.],kl=1.5),'anchor5':dict(common,per_sequence_agreement=[.5,0.],agreement=.25,per_sequence_kl=[2.,3.],kl=2.5)}
        arrays={'anchor4':{'teacher_tokens':y,'student_tokens':np.array([[1,2],[3,0]])},'anchor5':{'teacher_tokens':y,'student_tokens':np.array([[1,0],[0,0]])}}
        return rows,arrays,y
    def test_pair_mean_and_sequence_bootstrap(self):
        out=paired_summary([1.,2.],[2.,3.]);self.assertEqual(out['difference'],-1.);self.assertEqual(out['sequence_bootstrap95'],[-1.,-1.])
    def test_reconstructs_agreement_and_rejects_wrong_checkpoint(self):
        rows,arrays,y=self.data();validate_cell(rows,arrays,y,1,10000)
        rows['anchor4']['step']=3000
        with self.assertRaises(ValueError):validate_cell(rows,arrays,y,1,10000)
    def test_rejects_teacher_and_reported_metric_mismatch(self):
        rows,arrays,y=self.data();arrays['anchor4']['teacher_tokens']=y+1
        with self.assertRaises(ValueError):validate_cell(rows,arrays,y,1,10000)
        rows,arrays,y=self.data();rows['anchor4']['agreement']=.8
        with self.assertRaises(ValueError):validate_cell(rows,arrays,y,1,10000)
if __name__=='__main__':unittest.main()
