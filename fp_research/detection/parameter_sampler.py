"""参数分析专用的同一序贯采样器；原模型文件不改写，额外显式传入ESS比例。"""
import numpy as np
from scipy.special import softmax,logsumexp

from .model import validate,prior_table,levels,conditional_likelihood,risks


def infer(e,particles=256,points=9,sparsity=1.5,seed=42,sweeps=2,ess_ratio=.8):
    validate(e)
    if (not isinstance(particles,(int,np.integer)) or isinstance(particles,(bool,np.bool_))
            or particles<1 or sweeps<1 or not 0<ess_ratio<1):
        raise ValueError('粒子数须为正整数、更新至少1轮、ESS比例严格介于0和1')
    rng=np.random.default_rng(seed)
    g=e.execution.shape[1]
    prior=prior_table(e,points,sparsity)
    q=levels(points)
    logs=np.log1p(-q)
    epsilon=1/(float(e.passed.sum()+e.failed.sum())+1)
    states=np.zeros((particles,g),dtype=np.int16)
    for j in range(g):states[:,j]=rng.choice(points+1,size=particles,p=np.exp(prior[j]))
    failing=e.failed>0
    a=e.execution[failing].astype(float)
    failed=e.failed[failing]
    passed_hits=e.execution.T@e.passed
    passed_log=np.log1p(-epsilon)*e.passed.sum()+logs[states]@passed_hits
    survival=np.log1p(-epsilon)+logs[states]@a.T
    ll=passed_log+np.log(-np.expm1(survival))@failed
    beta=0.;logz=0.;trace=[]
    while beta<1-1e-12:
        if len(trace)>=256:raise RuntimeError('退火步数超限，不得将未完成输出视为完成')
        def ess(delta):
            w=softmax(delta*ll)
            return 1/np.sum(w*w)
        hi=1-beta
        if ess(hi)>=ess_ratio*particles:delta=hi
        else:
            lo=0.
            for _ in range(35):
                mid=(lo+hi)/2
                if ess(mid)<ess_ratio*particles:hi=mid
                else:lo=mid
            delta=lo
        if delta<=1e-12:raise RuntimeError('退火无法前进')
        w=softmax(delta*ll)
        logz+=float(logsumexp(delta*ll)-np.log(particles))
        ids=np.searchsorted(np.cumsum(w),(rng.random()+np.arange(particles))/particles)
        ids=np.minimum(ids,particles-1)
        states=states[ids].copy();survival=survival[ids].copy();ll=ll[ids].copy();passed_log=passed_log[ids].copy()
        beta=min(1.,beta+delta)
        swaps=0
        for _ in range(sweeps):
            for j in rng.permutation(g):
                base=survival-logs[states[:,j,None]]*a[None,:,j]
                conditional=conditional_likelihood(base,a[:,j],None,failed,logs,passing_count=passed_hits[j])
                proposed=ll[:,None]+conditional-conditional[np.arange(particles),states[:,j],None]
                probabilities=softmax(beta*conditional+prior[j],axis=1)
                draw=(rng.random((particles,1))>np.cumsum(probabilities,axis=1)).sum(axis=1)
                draw=np.minimum(draw,points)
                passed_log+=(logs[draw]-logs[states[:,j]])*passed_hits[j]
                states[:,j]=draw
                survival=base+logs[draw,None]*a[None,:,j]
                ll=proposed[np.arange(particles),draw]
            if g>1:
                j=rng.integers(g,size=particles)
                k=(j+rng.integers(1,g,size=particles))%g
                row=np.arange(particles)
                sj=states[row,j].copy();sk=states[row,k].copy()
                prop=survival+(logs[sk]-logs[sj])[:,None]*(a[:,j]-a[:,k]).T
                ppassed=passed_log+(logs[sk]-logs[sj])*(passed_hits[j]-passed_hits[k])
                pll=ppassed+np.log(-np.expm1(prop))@failed
                ratio=beta*(pll-ll)+prior[j,sk]+prior[k,sj]-prior[j,sj]-prior[k,sk]
                accepted=np.log(rng.random(particles))<ratio
                r=row[accepted]
                states[r,j[accepted]]=sk[accepted];states[r,k[accepted]]=sj[accepted]
                survival[accepted]=prop[accepted];ll[accepted]=pll[accepted];passed_log[accepted]=ppassed[accepted]
                swaps+=int(accepted.sum())
        trace.append(dict(beta=beta,ess=float(1/np.sum(w*w)),unique=int(len(np.unique(states,axis=0))),swaps=swaps))
    return dict(**risks(states,e),log_evidence=logz,trace=trace,states=states,
        epsilon=epsilon,seed=seed,particles=particles,points=points,sparsity=sparsity,
        sweeps=sweeps,ess_ratio=ess_ratio)
