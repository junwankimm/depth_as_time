import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
try:
    import torch
except ImportError:
    torch=None
from depth_as_time.toy.train_psd_quality_fork import save_state,restore_state,cpu_tree

@unittest.skipIf(torch is None,'Torch required')
class ForkResumeTests(unittest.TestCase):
    def make(self):
        model=torch.nn.Linear(3,2)
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:min(1.,(step+1)/10))
        ema=SimpleNamespace(shadow={k:v.detach().clone() for k,v in model.state_dict().items()})
        smooth=torch.Generator().manual_seed(17)
        return model,ema,opt,scheduler,smooth
    def step(self,parts):
        model,ema,opt,scheduler,smooth=parts
        x=torch.randn(8,3);y=torch.randn(8,2,generator=smooth)
        loss=(model(x)-y).square().mean();opt.zero_grad();loss.backward();opt.step();scheduler.step()
        for k,v in model.state_dict().items():ema.shadow[k].mul_(.9).add_(v,alpha=.1)
        return float(loss.detach())
    def assert_tree_equal(self,a,b):
        if torch.is_tensor(a):self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a:self.assert_tree_equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_tree_equal(x,y)
        else:self.assertEqual(a,b)
    def test_resumes_online_ema_adam_scheduler_and_both_noise_streams(self):
        torch.manual_seed(12);parts=self.make();self.step(parts);self.step(parts)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt';provenance={'parent':'verified','seed':12}
            save_state(path,*parts,2,provenance,[{'step':2}],1.)
            expected_loss=self.step(parts)
            expected=[cpu_tree(parts[0].state_dict()),cpu_tree(parts[1].shadow),cpu_tree(parts[2].state_dict()),parts[3].state_dict()]
            next_main=torch.randn(3);next_smooth=torch.randn(3,generator=parts[4])
            restored=self.make();payload=restore_state(path,*restored,provenance)
            self.assertEqual(payload['step'],2)
            self.assertEqual(self.step(restored),expected_loss)
            actual=[cpu_tree(restored[0].state_dict()),cpu_tree(restored[1].shadow),cpu_tree(restored[2].state_dict()),restored[3].state_dict()]
            self.assert_tree_equal(actual,expected)
            self.assertTrue(torch.equal(torch.randn(3),next_main))
            self.assertTrue(torch.equal(torch.randn(3,generator=restored[4]),next_smooth))
    def test_wrong_parent_provenance_and_checkpoint_overwrite_rejected(self):
        parts=self.make()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt';save_state(path,*parts,0,{'parent':'a'},[],0.)
            with self.assertRaises(ValueError):restore_state(path,*parts,{'parent':'b'})
            with self.assertRaises(FileExistsError):save_state(path,*parts,0,{'parent':'a'},[],0.)

if __name__=='__main__':unittest.main()
