"""Train-only linear residual features around a fixed validated baseline.

Adding an in-span feature cannot change the baseline's ridge penalty. Projection
uses FP64 SVD with numerical rank tolerance eps×max(training matrix shape); residual energy at most
1e-12 of the original training-feature energy is treated as numerical zero.
These tolerances suppress float32 representation rounding, not choose a result.
"""
import copy
import numpy as np
from depth_as_time.probe_time_calibration import score_predictions


class Algebra:
    def __init__(self,torch=None):self.torch=torch
    def mm(self,a,b):
        if self.torch is None:return a@b
        t=self.torch
        return (t.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=t.float64)@t.as_tensor(np.ascontiguousarray(b),device='cuda',dtype=t.float64)).cpu().numpy()
    def svd(self,a):
        if self.torch is None:return np.linalg.svd(a,full_matrices=False)
        t=self.torch;u,s,v=t.linalg.svd(t.as_tensor(a,device='cuda',dtype=t.float64),full_matrices=False);return u.cpu().numpy(),s.cpu().numpy(),v.cpu().numpy()
    def eigh(self,a):
        if self.torch is None:return np.linalg.eigh(a)
        t=self.torch;v,q=t.linalg.eigh(t.as_tensor(a,device='cuda',dtype=t.float64));return v.cpu().numpy(),q.cpu().numpy()


def _design(x,train,algebra):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or not np.isfinite(x).all():raise ValueError('Finite sequence×position×feature array required')
    xt=x[train].reshape(-1,x.shape[-1]);gram=algebra.mm(xt.T,xt);ev,q=algebra.eigh(gram)
    return x,xt,ev,q,max(float(np.trace(gram)/len(gram)),1e-30)


def _projector(bt,algebra,rcond=None):
    u,s,v=algebra.svd(bt)
    cutoff=np.finfo(np.float64).eps*max(bt.shape) if rcond is None else rcond
    keep=s>max(float(s[0]),1e-30)*cutoff
    return algebra.mm(v[keep].T/s[keep],u[:,keep].T),{'rank':int(keep.sum()),
        'relative_singular_cutoff':float(cutoff),'singular_values':s.tolist(),
        'retained_condition_number':float(s[0]/s[keep][-1]) if keep.any() else 0.}


def _project(b,h,train,design,algebra,rcond,zero_energy,projector=None):
    b=np.asarray(b,dtype=np.float64);h=np.asarray(h,dtype=np.float64)
    if b.shape[:2]!=h.shape[:2] or not np.isfinite(h).all():raise ValueError('Mismatched/nonfinite added features')
    _,bt,ev,q,_=design;ht=h[train].reshape(-1,h.shape[-1])
    pinv,spectrum=_projector(bt,algebra,rcond) if projector is None else projector
    coef=algebra.mm(pinv,ht)
    residual=h-algebra.mm(b.reshape(-1,b.shape[-1]),coef).reshape(h.shape)
    energy=float(np.square(ht).sum());ratio=float(np.square(residual[train]).sum()/max(energy,1e-30))
    zero=ratio<=zero_energy
    if zero:residual=np.zeros_like(h)
    rt=residual[train].reshape(-1,h.shape[-1])
    orthogonality=float(np.linalg.norm(algebra.mm(bt.T,rt))/max(np.linalg.norm(bt)*np.linalg.norm(rt),1e-30)) if not zero else 0.
    return residual,{**spectrum,'baseline_dim':b.shape[-1],
        'training_residual_energy_fraction':ratio,'training_orthogonality_relative_frobenius':orthogonality,'numerical_zero_energy_cutoff':zero_energy,'numerical_zero':zero}


def train_projection(b,h,train,rcond=None,zero_energy=1e-12,algebra=None):
    algebra=algebra or Algebra()
    return _project(b,h,train,_design(b,train,algebra),algebra,rcond,zero_energy)


def _fit(design,targets,splits,lambdas,algebra,offsets=None):
    x,xt,ev,q,scale=design;rows={};predictions={}
    for name,target in targets.items():
        y=np.asarray(target,dtype=np.float64);offset=np.zeros_like(y) if offsets is None else offsets[name]
        yt=(y-offset)[splits['train']].reshape(-1,y.shape[-1]);rhs=algebra.mm(q.T,algebra.mm(xt.T,yt))
        candidates=[];scores=[]
        # A zero-addition candidate is considered only for residual augmentation.
        if offsets is not None:
            candidates.append(None);scores.append(score_predictions(y[splits['val']],offset[splits['val']])['r2'])
        xv=x[splits['val']].reshape(-1,x.shape[-1]);xvq=algebra.mm(xv,q)
        for lam in lambdas:
            weight=rhs/(np.maximum(ev,0)[:,None]+lam*scale)
            pv=offset[splits['val']]+algebra.mm(xvq,weight).reshape(y[splits['val']].shape)
            candidates.append(weight);scores.append(score_predictions(y[splits['val']],pv)['r2'])
        choice=int(np.argmax(scores));weight=candidates[choice]
        prediction=offset.copy() if weight is None else offset+algebra.mm(x.reshape(-1,x.shape[-1]),algebra.mm(q,weight)).reshape(y.shape)
        row=score_predictions(y[splits['test']],prediction[splits['test']]);row.update(
            validation_r2=float(scores[choice]),lambda_='no_addition' if weight is None else float(lambdas[choice-(offsets is not None)]),
            validation_r2_by_candidate=[float(s) for s in scores])
        row['lambda']=row.pop('lambda_');rows[name]=row;predictions[name]=prediction
    return rows,predictions


def fit_baseline(baseline,targets,splits,lambdas,algebra=None):
    algebra=algebra or Algebra();design=_design(baseline,splits['train'],algebra)
    rows,predictions=_fit(design,targets,splits,lambdas,algebra)
    return {'fits':rows,'predictions':predictions,'design':design,'algebra':algebra,'projector':_projector(design[1],algebra)}


def fit_addition(baseline,addition,targets,splits,lambdas):
    algebra=baseline['algebra'];design=baseline['design']
    residual,projection=_project(design[0],addition,splits['train'],design,algebra,None,1e-12,baseline['projector'])
    if projection['numerical_zero']:
        rows=copy.deepcopy(baseline['fits']);predictions={k:v.copy() for k,v in baseline['predictions'].items()}
    else:
        rows,predictions=_fit(_design(residual,splits['train'],algebra),targets,splits,lambdas,algebra,baseline['predictions'])
    return {'fits':rows,'predictions':predictions,'projection':projection}
