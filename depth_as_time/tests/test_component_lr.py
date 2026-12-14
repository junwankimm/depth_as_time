import copy
import importlib
import unittest

class ForkTests(unittest.TestCase):
 def test_only_learning_rate_changes_and_source_is_immutable(self):
  m=importlib.import_module('depth_as_time.fork_component_lr')
  source={'metadata':{'lr':1e-4,'hidden_weight':1.},'trainable':{'w':[1.,2.]},'optimizer':{'state':{0:{'step':100000,'exp_avg':[.2],'exp_avg_sq':[.3]}},'param_groups':[{'lr':1e-4,'betas':(.9,.999),'params':[0]},{'lr':1e-4,'params':[1]}]},'generator':[1,2],'step':100000,'curve':[{'loss':1.}]}
  before=copy.deepcopy(source);result=m.fork_payload(source,1e-5)
  self.assertEqual(source,before)
  self.assertEqual(result['metadata']['lr'],1e-5)
  self.assertEqual([g['lr'] for g in result['optimizer']['param_groups']],[1e-5,1e-5])
  result['metadata']['lr']=1e-4
  for g in result['optimizer']['param_groups']:g['lr']=1e-4
  self.assertEqual(result,before)
 def test_invalid_learning_rates_and_evaluation_exports_rejected(self):
  m=importlib.import_module('depth_as_time.fork_component_lr')
  for rate in (0,-1,float('nan'),float('inf')):
   with self.assertRaises(ValueError):m.fork_payload({},rate)
  with self.assertRaisesRegex(ValueError,'evaluation'):
   m.fork_payload({'metadata':{'evaluation_only':True}},1e-5)
 def test_source_metadata_optimizer_disagreement_rejected(self):
  m=importlib.import_module('depth_as_time.fork_component_lr')
  source={'metadata':{'lr':1e-4},'optimizer':{'param_groups':[{'lr':1e-5}],'state':{}},'trainable':{},'generator':[], 'step':1,'curve':[]}
  with self.assertRaisesRegex(ValueError,'learning rate'):m.fork_payload(source,1e-5)

if __name__=='__main__':unittest.main()
