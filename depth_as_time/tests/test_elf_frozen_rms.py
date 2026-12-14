import unittest
import numpy as np
from depth_as_time.elf.probe_frozen_rms import rms_reference, prepare_designs

class FrozenRMSTests(unittest.TestCase):
 def test_actual_weight_and_epsilon_are_used_without_centering(self):
  x=np.array([[[3.,4.],[0.,0.]]]);w=np.array([2.,-3.]);eps=.25
  got=rms_reference(x,w,eps)
  np.testing.assert_allclose(got,x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*w)
  self.assertTrue(np.isfinite(got).all())
  self.assertNotEqual(float(got[0,0].mean()),0.)
 def test_primary_and_sensitivity_use_only_training_normalization(self):
  rng=np.random.default_rng(8);raw={k:rng.normal(size=(8,3,4)) for k in ['answer','layer_0','layer_3','layer_12']}
  norm={k:rms_reference(raw[k],np.arange(1,5),1e-6) for k in ['layer_0','layer_3','layer_12']}
  splits={'train':np.arange(4),'val':np.arange(4,6),'test':np.arange(6,8)}
  a=prepare_designs(raw,norm,splits);altered={k:v.copy() for k,v in raw.items()};altered['layer_3'][6:]+=100
  b=prepare_designs(altered,norm,splits)
  np.testing.assert_array_equal(a['features']['raw_layer_3'][:4],b['features']['raw_layer_3'][:4])
  np.testing.assert_array_equal(a['baselines']['answer_raw_h0'][...,:4],a['features']['answer'])
  np.testing.assert_array_equal(a['baselines']['answer_rms_h0'][...,4:],a['features']['rms_layer_0'])
  for v in a['features'].values():
   np.testing.assert_allclose(v[:4].mean(0),0,atol=1e-14)
   self.assertAlmostEqual(float(np.square(v[:4]).mean()),1.)

if __name__=='__main__':unittest.main()
