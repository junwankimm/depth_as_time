import copy
from types import SimpleNamespace
import unittest
from depth_as_time.native_attention_gaussian import validate_architecture, identity_gate

class NativeAttentionGaussianTests(unittest.TestCase):
 def fixture(self):
  metadata={'architecture':'native_attention_mlp_anchor_v1','variant':'mlp_anchor6','teacher':'FMLM-B-LM1B','cut':6,'donor':5,'depth':12,'fold_batch_size':8,'attention_assignment':list(range(12)),'mlp_assignment':[5]*6+[6]+[5]*5}
  architecture={'component_shared':True,'variant':'mlp_anchor6','donor':5,'fold_batch_size':8,'vocab_size':30522,'config':{'algo':{'name':'fmlm','causal_attention':False,'double_temb':True},'model':{'hidden_size':768,'n_blocks':12,'length':128}}}
  return architecture,{'native_attention_metadata':metadata,'checkpoint_step':60000,'checkpoint_sha256':'a'*64}
 def test_exact_cell_metadata_is_required_not_ordinary_anchor_alias(self):
  a,p=self.fixture();validate_architecture(a,p)
  for field,value in [('variant','anchor6'),('donor',4),('fold_batch_size',1)]:
   bad=copy.deepcopy(a);bad[field]=value
   with self.assertRaises(ValueError):validate_architecture(bad,p)
  bad=copy.deepcopy(p);bad['native_attention_metadata']['attention_assignment']=[5]*12
  with self.assertRaises(ValueError):validate_architecture(a,bad)
  bad=copy.deepcopy(p);bad['checkpoint_step']=30000
  with self.assertRaises(ValueError):validate_architecture(a,bad)
 def test_alias_gate_detects_both_attention_tying_and_mlp_untying(self):
  common,anchor=object(),object()
  blocks=[SimpleNamespace(attn_qkv=object(),attn_out=object(),mlp=anchor if j==6 else common,norm1=object(),norm2=object(),adaLN_modulation=object()) for j in range(12)]
  model=SimpleNamespace(backbone=SimpleNamespace(blocks=blocks));identity_gate(model)
  old=blocks[1].attn_qkv;blocks[1].attn_qkv=blocks[0].attn_qkv
  with self.assertRaises(ValueError):identity_gate(model)
  blocks[1].attn_qkv=old;blocks[1].mlp=object()
  with self.assertRaises(ValueError):identity_gate(model)

if __name__=='__main__':unittest.main()
