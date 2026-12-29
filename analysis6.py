"""Paired repeated allocations with frozen models. Local raw data in argv[1]."""
from pathlib import Path
import json,sys
import numpy as np
from inputs3 import private
from study3 import dataset,dump
from risk4 import CUTS,aggregates
from rules6 import grid,correlation,gain,score_boundary,hcp_threshold
from tests5 import GOALS,ceiling

def load(root,name):
    if name=='writers':
        with np.load(root/'writer6.npz',allow_pickle=False) as z:
            return z['g'],z['score'].astype(float),z['error'],np.ones(len(z['g'])),json.loads(str(z['info']))
    if name=='japan':
        from jp6 import dataset as image_dataset
        d=image_dataset(root)
    elif name=='portugal':d=dataset(root,'paddle')
    else:raise ValueError(name)
    train=np.array([d.rows[i][0]=='train' for i in d.ids])
    assert not set(d.g[train])&set(d.g[~train])
    pred=d.take(d.fit(train.astype(float),False)[0])[~train]
    info=dict(train_groups=len(np.unique(d.g[train])),train_pages=int(train.sum()))
    np.savez(root/(name+'6.npz'),g=d.g[~train],prediction=pred,gold=d.gold[~train])
    return d.g[~train],pred[:,0],pred[:,1].astype(int),d.gold[~train],info

def summary(obs,q):
    x=np.asarray(obs,float)
    c=x[:,1];e=x[:,2]
    valid=c>0
    risk=e[valid]/c[valid]
    exc=int((risk>q+1e-12).sum())
    return dict(issued=int(x[:,0].sum()),mean_coverage=float(c.mean()),nonempty=len(risk),
        exceeded=exc,exceed_fraction=exc/len(risk) if len(risk) else None,
        median_risk=float(np.median(risk)) if len(risk) else None,
        mean_check_risk=float(risk.mean()) if len(risk) else None)
def contrast(obs,x,y):
    diff=np.array(obs[x])[:,1]-np.array(obs[y])[:,1]
    return dict(mean=float(diff.mean()),allocation_range=np.quantile(diff,[.025,.975]).tolist(),
                wins=int(sum(diff>1e-12)),losses=int(sum(diff< -1e-12)))

def analyse(name,groups,score,err,gold,info,reps=1000):
    groups=np.unique(groups,return_inverse=True)[1].ravel()
    n,A,E=aggregates(groups,score,err)
    M=len(n)
    nc=4*M//5 if name=='portugal' else 65*M//100
    seed={'portugal':41207,'japan':50173,'writers':61004}[name]
    G=np.bincount(groups,gold)/n
    if np.any((err==0)&~gold.astype(bool)):raise ValueError('Candidate mismatch')
    res=dict(info,groups=M,pages=len(score),cal=nc,check=M-nc,singletons=int(sum(n==1)),
        max_group=int(max(n)),group_median=float(np.median(n)),feasible=int(np.isfinite(score).sum()),
        available=int(gold.sum()),right=int(sum(err==0)),group_recall=float(G.mean()),repetitions=reps,
        dependence={},main={},repeated={})
    for j in [0,-1]:
        res['dependence'][str(CUTS[j])]=dict(pair=correlation(A[:,j],E[:,j]),gain=gain(n,A[:,j],E[:,j]))
    sort=np.argsort(groups,kind='stable');starts=n.cumsum()-n
    # HCP nonconformity on a true label. Empty predictions are never acted on.
    losses=np.where(np.isfinite(score)&(err>0),score,0.)
    order=np.argsort(losses);L=losses[order];idx=groups[order]
    rng=np.random.default_rng(61005)
    draws=np.random.default_rng(61006)
    obs={q:{} for q in GOALS}
    for rep in range(reps+1):
        perm=(rng if rep else np.random.default_rng(seed)).permutation(M)
        c,t=perm[:nc],perm[nc:]
        if not rep:
            sample=np.random.default_rng(5050)
            j=np.array([sample.choice(sort[starts[k]:starts[k]+n[k]]) for k in c])
            res.update(check_pages=int(n[t].sum()),check_singletons=int(sum(n[t]==1)),check_g=float(G[t].mean()))
        else:
            j=sort[starts[c]+(draws.random(nc)*n[c]).astype(int)]
        U=(score[j,None]>=CUTS).astype(int);V=U*err[j,None]
        weight=np.zeros(M);weight[c]=1/n[c]
        cutoff=hcp_threshold(L,weight[idx],nc,.10)
        extra={'hcp':cutoff,'score':score_boundary(score[j],err[j],.10)}
        test_w=np.zeros(M);test_w[t]=1/n[t]/len(t)
        check_cov=test_w@A;check_joint=test_w@E
        test_page=test_w[groups]
        for q in GOALS:
            decisions=grid(n[c],A[c],E[c],U,V,q)
            if q==.10:decisions.update({k:None for k in extra})
            if not rep:
                cap=ceiling(res['check_g'],q)
                res['main'][str(q)]=dict(ceiling=cap,rules={})
            for key,k in decisions.items():
                if k is None:
                    valid=score>extra[key]
                    w=test_page*valid
                    cov=w.sum();joint=(w*err).sum()
                    issued=bool(extra[key]<np.inf)
                    if not rep:
                        sel=valid&(test_page>0)
                        accepted=int(sel.sum());wrong=int(err[sel].sum())
                else:
                    issued=k>=0
                    cov=check_cov[k] if issued else 0.
                    joint=check_joint[k] if issued else 0.
                    if not rep:
                        accepted=int(A[t,k].sum()) if issued else 0
                        wrong=int(E[t,k].sum()) if issued else 0
                if rep:obs[q].setdefault(key,[]).append((issued,float(cov),float(joint)))
                else:
                    assert cov-joint<=res['check_g']+1e-10
                    res['main'][str(q)]['rules'][key]=dict(issued=issued,coverage=float(cov),joint=float(joint),
                        risk=float(joint/cov) if cov>0 else None,share=float(cov/cap) if cap else None,
                        cut=float(CUTS[k]) if k is not None and issued else None,accepted=accepted,wrong=wrong)
        if rep%200==0:print(name,rep,flush=True)
    for q in GOALS:
        res['repeated'][str(q)]={'rules':{k:summary(v,q) for k,v in obs[q].items()},
            'adaptive_minus_one':contrast(obs[q],'adaptive','one'),
            'fixed_all_minus_one':contrast(obs[q],'fixed_all','fixed_one')}
    return res
def run(root,out,name):
    out.mkdir(exist_ok=True,parents=True)
    dump(out/(name+'.json'),analyse(name,*load(root,name)))
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]),sys.argv[3])
