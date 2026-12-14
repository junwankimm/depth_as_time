import copy,importlib,unittest
from depth_as_time import component_share as cs

class MetadataTests(unittest.TestCase):
 def test_fixed_pair_metadata_excludes_other_slots_and_two_mlp_loader(self):
  m=importlib.import_module('depth_as_time.native_attention_repair')
  for extra in [0,11]:
   meta=m.architecture_metadata(extra);m.validate_phase_metadata(meta)
   self.assertEqual(meta['mlp_assignment'].count(5),10);self.assertEqual(meta['mlp_assignment'].count(6),1);self.assertEqual(meta['mlp_assignment'].count(extra),1)
   with self.assertRaises(ValueError):m.validate_phase_metadata(dict(meta,extra_slot=7))
   with self.assertRaises(ValueError):cs.parse_variants(meta['variant'])
  with self.assertRaises(ValueError):m.architecture_metadata(7)

@unittest.skipIf(cs.torch is None,'Torch runs in Slurm')
class TensorTests(unittest.TestCase):
 def test_pair_has_equal_capacity_exact_sources_and_trainable_extra(self):
  m=importlib.import_module('depth_as_time.native_attention_repair')
  from depth_as_time.tests.test_component_share import TensorTests as Base
  from depth_as_time.refine_component_ema import assert_exact
  teacher=Base().make_teacher();teacher.blocks.extend([copy.deepcopy(teacher.blocks[0]) for _ in range(4)]);before=copy.deepcopy(teacher.state_dict());models=[]
  for extra in [0,11]:
   model=m.NativeAttentionRepair(teacher,extra,2);gate=m.initialization_gate(model,teacher)
   self.assertEqual(gate['unique_mlps'],3);self.assertEqual(gate['mlp_occurrences'],{'shared':10,'native6':1,'extra':1});self.assertEqual(gate['unique_attention_sets'],12)
   self.assertTrue(all(p.requires_grad for p in model.backbone.blocks[extra].mlp.parameters()));models.append(model)
  self.assertEqual(cs.parameter_counts(models[0]),cs.parameter_counts(models[1]))
  for a,b in zip(models[0].backbone.blocks,models[1].backbone.blocks):
   for name in ['attn_qkv','attn_out','norm1','norm2','adaLN_modulation']:assert_exact(getattr(a,name).state_dict(),getattr(b,name).state_dict())
  assert_exact(models[0].backbone.blocks[5].mlp.state_dict(),models[1].backbone.blocks[5].mlp.state_dict());assert_exact(models[0].backbone.blocks[6].mlp.state_dict(),models[1].backbone.blocks[6].mlp.state_dict());assert_exact(teacher.state_dict(),before)

if __name__=='__main__':unittest.main()
