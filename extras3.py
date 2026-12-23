"""Small-panel sensitivity analyses. All output is aggregate and exploratory."""
import sys,json
from pathlib import Path
import numpy as np
from cv2study import Data,ranked
from study3 import dump
from v2data import cohort,subset,words
from areas3 import grounded
from amounts2 import candidates
from vision3 import features

def draws(groups,b=2000):
    ix=np.unique(groups,return_inverse=True)[1].ravel()
    rng=np.random.default_rng(219875)
    n=int(ix.max()+1)
    yield np.ones(len(groups),int)
    for _ in range(b):
        w=rng.multinomial(n,np.full(n,1/n))
        yield w[ix]

def summary(a):
    return list(map(float,[a[0],*np.quantile(a[1:],[.025,.975])]))

def generation(outcomes,conf,groups,b=2000):
    # Every output, including an unparsable answer, is in the ranking.
    labels=['invalid','supported_wrong','unsupported_wrong']
    flags=np.array([[o==t for t in labels] for o in outcomes],int)
    if not all(o in labels+['supported_correct','unsupported_correct'] for o in outcomes):
        raise ValueError("Unrecognized outcome")
    all_draws=list(draws(groups,b))
    result={}
    for m in ('token','verbal','consistency'):
        available=sum(z[m] is not None for z in conf)
        if not available:
            result[m]={'scored':0}
            continue
        ids=np.array(sorted(range(len(flags)),key=lambda i:-conf[i][m] if conf[i][m] is not None else 1))
        rows=[]
        for w in all_draws:
            ix=np.repeat(ids,w[ids])
            n=len(ix)
            a=flags[ix].cumsum(0)
            u=(a/np.arange(1,n+1)[:,None]).mean(0)
            v=(a.sum(0)-a[-1]/2)/n**2
            y=a[max(1,n//2)-1]/max(1,n//2)
            rows.append([u,v,y])
        q=np.array(rows)
        z={'scored':available}
        for j,key in enumerate(('aurc','augrc','half')):
            z[key]={k:summary(q[:,j,i]) for i,k in enumerate(labels)}
            z[key]['risk']=summary(q[:,j].sum(1))
        result[m]=z
    return result

def generative(root,out,model):
    ids=subset(root,16 if model=='smol' else 219)
    truth=cohort(root)
    labels=[];probs=[]
    for j,i in enumerate(ids):
        obj=json.loads((root/('generation-'+model)/f'{j:04}.json').read_text(encoding='utf8'))
        if obj.get('index')!=j:raise ValueError('Unexpected trial index')
        y,c=features(obj)
        labels.append(grounded(y,truth[i][2],candidates(words(root,i,'paddle'))[0]))
        probs.append(c)
    g=[truth[i][1] for i in ids]
    result=dict(sellers=len(set(g)),n=len(g),bootstrap=2000,areas=generation(labels,probs,g))
    dump(out/('areas-'+model+'.json'),result)

def modern(root,out):
    # The same choice coefficients learned from PP4 are applied without modification to all three engines.
    rows=cohort(root)
    ids=subset(root,64)
    tr={i:(s,g,y,words(root,i,'paddle')) for i,(s,g,y) in rows.items() if s=='train'}
    groups=[rows[i][1] for i in ids]
    W=list(draws(groups))
    result=dict(n=len(ids),sellers=len(set(groups)),bootstrap=2000,train=len(tr))
    estimates={}
    for engine in ('ocr','paddle','pp5'):
        panel={i:(*rows[i],words(root,i,engine)) for i in ids}
        d=Data(None,{**tr,**panel})
        fit=np.array([i in tr for i in d.ids],float)
        sel=np.array([d.ids.index(i) for i in ids])
        if set(d.g[sel])&set(d.g[fit>0]):raise ValueError('Seller overlap')
        p,_=d.fit(fit,False)
        answers=d.take(p)[sel]
        gold=d.gold[sel]
        M=[]
        for w in W:
            k=max(1,int(w.sum())//2)
            take=ranked(answers,w)[:k]
            if len(take)<k:raise ValueError('Infeasible budget')
            M.append([w@gold/w.sum(),answers[take,1].mean()])
        estimates[engine]=np.array(M)
    estimates['pp5_minus_paddle']=estimates['pp5']-estimates['paddle']
    for k,arr in estimates.items():
        result[k]=dict(availability=summary(arr[:,0]),half_error=summary(arr[:,1]))
    dump(out/'modern-transfer.json',result)

if __name__=='__main__':
    root=Path(sys.argv[1]);out=Path(sys.argv[2])
    if len(sys.argv)==3:modern(root,out)
    generative(root,out,sys.argv[3] if len(sys.argv)>3 else 'smol')
