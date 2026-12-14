"""Dedicated Gaussian-input artifact for native-attention6 LM1B at60k.

Known Gaussian projection law; practical parameter storage, not a speedup or
same-seed vocabulary/hidden-noise equivalence claim. No training support.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path('depth_as_time/results/continuation_20261103')
CHECKPOINT=ROOT/'native_attention_seed1/mlp_anchor6/checkpoint_step60000.pt'
EXPECTED_STORAGE={'parameter_scalars':61599290,'persistent_buffer_scalars':589856,
                  'parameter_plus_buffer_scalars':62189146,'unique_tensor_bytes':248756584}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def tensor_digest(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def write(path,data):
    p=Path(path);tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(p)

def validate_architecture(architecture,provenance):
    expected={'component_shared':True,'variant':'mlp_anchor6','donor':5,'fold_batch_size':8,'vocab_size':30522}
    if any(architecture.get(k)!=v for k,v in expected.items()):raise ValueError('Expected dedicated native-attention6 artifact')
    config=architecture['config'];algo=config['algo'];model=config['model']
    if algo.get('name')!='fmlm' or algo.get('causal_attention') or not algo.get('double_temb'):raise ValueError('Only fixed two-time noncausal FMLM')
    if any(model.get(k)!=v for k,v in {'hidden_size':768,'n_blocks':12,'length':128}.items()):raise ValueError('Wrong LM1B model geometry')
    metadata=provenance['native_attention_metadata']
    expected={'architecture':'native_attention_mlp_anchor_v1','variant':'mlp_anchor6','teacher':'FMLM-B-LM1B','cut':6,'donor':5,'depth':12,'fold_batch_size':8,
              'attention_assignment':list(range(12)),'mlp_assignment':[5]*6+[6]+[5]*5}
    if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Native-attention assignment provenance mismatch')
    if provenance.get('checkpoint_step')!=60000 or len(provenance.get('checkpoint_sha256',''))!=64:raise ValueError('Expected immutable60k provenance')

def identity_gate(model):
    blocks=model.backbone.blocks
    if len(blocks)!=12:raise ValueError('Expected12 blocks')
    for name in ['attn_qkv','attn_out','norm1','norm2','adaLN_modulation']:
        if len({id(getattr(b,name)) for b in blocks})!=12:raise ValueError('Unexpected tying: '+name)
    if len({id(b.mlp) for b in blocks})!=2:raise ValueError('Expected exactly2 MLP identities')
    for j,b in enumerate(blocks):
        if b.mlp is not blocks[6 if j==6 else 5].mlp:raise ValueError('Wrong donor/exception MLP identity')
    return {'attention_sets':12,'mlp_sets':2,'recipient_norm_and_adaln_sets':12,'native_exception':6,'donor':5}

def state_alias_gate(model):
    """The state dict must retain shared storage, not only equal tensor values."""
    state=model.state_dict();prefix='backbone.blocks.'
    for suffix in model.backbone.blocks[5].mlp.state_dict():
        key=prefix+'5.mlp.'+suffix
        for j in range(12):
            if j==6:continue
            if state[prefix+str(j)+'.mlp.'+suffix].untyped_storage().data_ptr()!=state[key].untyped_storage().data_ptr():raise ValueError('Shared MLP storage duplicated')
    for name in ['attn_qkv','attn_out']:
        if len({state[prefix+str(j)+'.'+name+'.weight'].untyped_storage().data_ptr() for j in range(12)})!=12:raise ValueError('Attention tensor storage unexpectedly tied')
    return True

def load_generator(path,device='cuda'):
    import torch
    from omegaconf import OmegaConf
    from models.dit import DIT
    from depth_as_time.native_attention_share import NativeAttentionShared
    from depth_as_time.gaussian_input import GaussianInputGenerator,storage_counts
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload['schema_version']!=1 or payload['task']!=[0.,1.]:raise ValueError('Unsupported export schema/task')
    arch=payload['architecture'];validate_architecture(arch,payload['provenance'])
    if payload['storage']!=EXPECTED_STORAGE:raise ValueError('Unexpected artifact storage count')
    source=DIT(OmegaConf.create(arch['config']),arch['vocab_size']).to(device).eval().requires_grad_(False)
    source=NativeAttentionShared(source,cut=6,donor=5,fold_batch_size=8)
    generator=GaussianInputGenerator(source,factor=payload['state_dict']['factor'].numpy(),factor_metadata=payload['factor_metadata'])
    generator.load_state_dict(payload['state_dict'],strict=True)
    state=generator.state_dict()
    for key,value in state.items():
        if not torch.equal(value.detach().cpu(),payload['state_dict'][key]):raise ValueError('State mismatch: '+key)
    if any('vocab_embed.embedding' in key for key in state):raise ValueError('Input embedding retained')
    identity_gate(generator.model);state_alias_gate(generator.model)
    if storage_counts(generator)!=EXPECTED_STORAGE:raise ValueError('Reconstructed storage count differs')
    return generator.eval(),payload

def run_export(out):
    import torch
    from depth_as_time import lens,component_share as C,native_attention_share as N
    from depth_as_time.refine_component_ema import unique_trainable
    from depth_as_time.eval_component_share import checked_metadata
    from depth_as_time.gaussian_input import GaussianInputGenerator,gaussian_factor,storage_counts,export_generator
    if out.exists():raise FileExistsError(out)
    started=time.monotonic();checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=False);metadata=json.loads((CHECKPOINT.parent/'metadata.json').read_text())
    checked_metadata(metadata,checkpoint['metadata']);N.validate_phase_metadata(metadata)
    if checkpoint['step']!=60000:raise ValueError('Wrong checkpoint step')
    for path,value in metadata['source_sha256'].items():
        if digest(path)!=value:raise ValueError('Source changed: '+path)
    teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
    model=N.NativeAttentionShared(teacher,6,5,8);parameters=unique_trainable(model)
    if parameters.keys()!=checkpoint['trainable'].keys():raise ValueError('Checkpoint keys differ')
    for key,p in parameters.items():
        p.copy_(checkpoint['trainable'][key]);assert torch.equal(p.cpu(),checkpoint['trainable'][key])
    if C.parameter_counts(model)['whole_model']!=85040186:raise ValueError('Wrong native parameter count')
    identity_gate(model);state_alias_gate(model)
    frozen={k:v for k,v in model.backbone.named_parameters() if not v.requires_grad};original=dict(teacher.named_parameters())
    for key,value in frozen.items():
        if not torch.equal(value,original[key]):raise ValueError('Frozen boundary changed: '+key)
    factor,factor_metadata=gaussian_factor(model.backbone.vocab_embed.embedding.cpu().numpy())
    generator=GaussianInputGenerator(model,factor=factor,factor_metadata=factor_metadata)
    identity_gate(generator.model);state_alias_gate(generator.model)
    if storage_counts(generator)!=EXPECTED_STORAGE:raise ValueError('Unexpected exact scalar/byte count')
    g=torch.Generator(device='cuda').manual_seed(20261301)
    z=torch.randn(8,128,30522,device='cuda',generator=g);hidden=model.backbone.vocab_embed(z);expected=model(z);actual=generator.forward_hidden(hidden)
    if not torch.equal(expected,actual):raise ValueError('Common-hidden full outputs not bitwise exact')
    lower=torch.as_tensor(factor,device='cuda',dtype=torch.float64)
    u=torch.linalg.solve_triangular(lower,hidden.double().reshape(-1,768).T,upper=False).T.reshape(hidden.shape).float()
    recovered=u@generator.factor.T;coupled=generator(u)
    if not torch.isfinite(coupled).all():raise ValueError('Nonfinite coupled output')
    diagnostics={'common_hidden_logprobs_bitwise_exact':True,'common_hidden_output_sha256':tensor_digest(actual),
        'coupled_input_max_abs':float((recovered-hidden).abs().max()),'coupled_input_relative_l2':float((recovered-hidden).norm()/hidden.norm()),
        'coupled_logprob_max_abs':float((coupled-expected).abs().max()),'coupled_logprob_mean_abs':float((coupled-expected).abs().mean()),
        'coupled_argmax_agreement':float((coupled.argmax(-1)==expected.argmax(-1)).float().mean()),'coupled_mean_kl':float((expected.exp()*(expected-coupled)).sum(-1).mean())}
    out.mkdir();artifact=out/'native_attention6_step60000_gaussian.pt'
    provenance={'native_attention_metadata':metadata,'checkpoint_step':60000,'checkpoint':str(CHECKPOINT.resolve()),'checkpoint_sha256':digest(CHECKPOINT),
                'dedicated_loader_sha256':digest(__file__),'interpretation':'Known Gaussian law / practical storage artifact; no novelty, same-seed equivalence or speedup claim.'}
    stored=export_generator(generator,artifact,provenance=provenance)
    payload=torch.load(artifact,map_location='cpu',weights_only=True);validate_architecture(payload['architecture'],payload['provenance'])
    for key,value in generator.state_dict().items():
        if not torch.equal(value.cpu(),payload['state_dict'][key]):raise ValueError('Serialized state changed')
    noise=torch.randn(8,128,768,device='cuda',generator=g);output=generator(noise)
    if not torch.isfinite(output).all():raise ValueError('Nonfinite hidden-noise output')
    np.savez_compressed(out/'reload_reference.npz',noise=noise.cpu().numpy(),logp_sha256=np.asarray(tensor_digest(output)))
    result={'status':'exported_pending_isolated_reload','artifact':str(artifact.resolve()),'artifact_sha256':digest(artifact),'serialized_bytes':artifact.stat().st_size,
            'storage':stored,'native_storage':storage_counts(model),'factor':factor_metadata,'identities':identity_gate(generator.model),'state_storage_aliases_exact':True,
            'diagnostics':diagnostics,'source_checkpoint_sha256':provenance['checkpoint_sha256'],'source_sha256':digest(__file__),'seconds':time.monotonic()-started,'job_id':os.environ['SLURM_JOB_ID']}
    write(out/'export_summary.json',result);print(json.dumps(result),flush=True)

def run_reload(out):
    import torch
    from unittest.mock import patch
    from models.dit import DIT
    from depth_as_time import lens
    started=time.monotonic();report=json.loads((out/'export_summary.json').read_text());artifact=Path(report['artifact'])
    if digest(artifact)!=report['artifact_sha256']:raise ValueError('Artifact changed')
    with patch.object(DIT,'from_pretrained',side_effect=AssertionError('Pretrained loading forbidden')),patch.object(lens,'load_backbone',side_effect=AssertionError('Original weights forbidden')):
        generator,payload=load_generator(artifact)
        with np.load(out/'reload_reference.npz') as data:noise=torch.as_tensor(data['noise'],device='cuda');expected=str(data['logp_sha256'])
        output=generator(noise);got=tensor_digest(output)
        if got!=expected:raise ValueError('Fresh-process hidden-noise outputs not bitwise exact')
    report.update(status='complete',fresh_process_reload_bitwise_exact=True,pretrained_weight_loaders_disabled=True,reload_logprob_sha256=got,reload_seconds=time.monotonic()-started)
    write(out/'summary.json',report);print('Isolated reload passed',got,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['export','reload']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm GPU allocation required')
    import torch
    torch.set_grad_enabled(False);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    (run_export if a.command=='export' else run_reload)(a.out)

if __name__=='__main__':main()
