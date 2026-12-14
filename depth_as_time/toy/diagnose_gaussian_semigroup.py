"""CPU analytic audit of the actual PSD weights and categorical time sampler.

Loads only the repository's two NumPy LUT functions through AST, avoiding Torch
on a login node. Does not train or alter any source/checkpoint.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.interpolate import CubicSpline
from scipy.special import log_ndtr


def gaussian_variance(t,sigma=.25):return (1-t)**2+(sigma*t)**2


def exact_delta_coefficient(s,t,sigma=.25):
    # Stable rationalization of ((1-s)*sqrt(vt/vs)-(1-t))/(t-s).
    ratio=np.sqrt(gaussian_variance(t,sigma)/gaussian_variance(s,sigma))
    return sigma**2*(s*(1-t)+t*(1-s))/(gaussian_variance(s,sigma)*((1-s)*ratio+(1-t)))


def audit(n=200000):
    source=Path(__file__).resolve().parents[2]/'utils.py'
    tree=ast.parse(source.read_text())
    selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('compute_alpha_exact','build_luts')]
    scope={'np':np,'hermgauss':hermgauss,'CubicSpline':CubicSpline,'log_ndtr':log_ndtr}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),scope)
    inverse,_=scope['build_luts'](16)
    taugrid=np.linspace(0,1,20001,dtype=np.float32)
    physical=np.clip(inverse(taugrid),0,1).astype(np.float32)
    physical[0]=0;physical[-1]=1;physical=np.maximum.accumulate(physical)
    def lut(tau):
        index=np.clip(tau,0,1)*(len(taugrid)-1)
        lo=np.minimum(np.floor(index).astype(int),len(taugrid)-2);weight=index-lo
        return physical[lo]*(1-weight)+physical[lo+1]*weight
    rng=np.random.default_rng(24)
    tau_d=rng.random(n);tau_s=rng.random(n)*(1-tau_d);tau_t=tau_s+tau_d
    s,u,t=map(lut,[tau_s,.5*(tau_s+tau_t),tau_t])
    def residual(s,u,t,epsilon):
        dsu=exact_delta_coefficient(s,u);dut=exact_delta_coefficient(u,t)
        flow=(1-u)/(1-s+epsilon)+(u-s)/(1-s+epsilon)*dsu
        weight=(1-t)*(u-s)/((1-u)*(t-s)+epsilon)
        composed=weight*dsu+(1-weight)*dut*flow
        expected=exact_delta_coefficient(s,t)
        return composed-expected,composed
    records={}
    for name,(ss,uu,tt) in {'sampled_off_diagonal':(s,u,t),'boundary_0_to_1':(np.array([0.]),lut(np.array([.5])),np.array([1.]))}.items():
        records[name]={}
        for epsilon in (0.,1e-8):
            error,composed=residual(ss,uu,tt,epsilon)
            records[name][str(epsilon)]={'maximum_absolute_error':float(np.max(np.abs(error))),
                'rms_error':float(np.sqrt(np.mean(error**2))),
                'absolute_error_quantiles':np.quantile(np.abs(error),[.5,.9,.99,.999]).tolist()}
            if name=='boundary_0_to_1':records[name][str(epsilon)]['sigma_effective_over_true_sigma']=float(composed[0]/.25)
    thresholds=[.7,.8,.85,.9,.95,.99]
    probability={str(v):float(1-np.interp(v,physical,taugrid)) for v in thresholds}
    return {'utils_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'sample_count':n,
            'training_teacher':'Exact analytic diagonal denoiser; stop-gradient current-network semigroup off diagonal; no Euler target integration',
            'boundary_physical_midpoint':float(lut(np.array([.5]))[0]),'semigroup':records,
            'probability_physical_time_above_threshold_under_uniform_tau':probability,
            'expected_diagonal_examples_in_10k_steps_batch1024':{k:v*10000*512 for k,v in probability.items()},
            'physical_times_at_tau_quantiles':{str(t):float(lut(np.array([t]))[0]) for t in [.5,.9,.99,.999,.9999,.99995,1.]},
            'conclusion':'Exact Gaussian flow is a fixed point of actual PSD algebra; categorical tau sampling heavily undersamples late physical-time Gaussian expansion. This diagnoses sampling coverage, not proves the cause of learned shrinkage.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    result=audit()
    with args.out.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
