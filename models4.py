"""Nested seller folds, six-way searches, and out-of-seller lexical features."""
import json,sys,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from study3 import dataset,inner,objective,dump
from policy import norm
from v2data import words
from inputs3 import private
PEN=[.0003,.0007,.0015,.003,.006,.012]
LEAVES=[4,6,8,12,16,24]
def lexicon(root,d,engine):
    ids={};rr=[];cc=[]
    for j,i in enumerate(d.ids):
        ws=words(root,i,engine)
        cues=defaultdict(set)
        for text,box,conf,line in ws:
            term=norm(text)
            if term.isalpha() and 2<=len(term)<=24:cues[line].add(term)
        for k in range(d.starts[j],d.starts[j+1]):
            bag=set()
            for pos in d.words[k]:bag.update(cues[ws[pos][3]])
            for token in sorted(bag):
                rr.append(k);cc.append(ids.setdefault(token,len(ids)))
    rr,cc=np.array(rr,int),np.array(cc,int)
    g=d.g[d.map[rr]]
    _,local=np.unique(g*len(ids)+cc,return_inverse=True)
    return rr,cc,local.ravel()
def design(d,lex,weights):
    # Train-only vocabulary via zero contribution from unseen terms. Exclude own seller on fitting rows.
    i,j,local=lex
    w=weights[d.map[i]]
    def count(v):return np.bincount(j,v)[j]-np.bincount(local,v)[local]
    n=count(w);hits=count(w*d.Y[i])
    val=np.where(n>=3,(hits+1)/(n+2),0)
    x=d.X.copy()
    x[:,6:12]=0
    np.maximum.at(x[:,6],i,val)
    np.maximum.at(x[:,7],i,np.where(n>=3,1-val,0))
    def sums(z):return np.bincount(i,z,minlength=len(x))
    size=sums(n>=3)
    x[:,8]=sums(val)/np.maximum(1,size)
    x[:,9]=np.minimum(4,size)/4
    x[:,10]=sums(val>=.5)/np.maximum(1,size)
    np.maximum.at(x[:,11],i,np.log1p(n)/10)
    return x
def topm(d,p,m):
    # Sort stably by descending score within each page.
    idx=np.lexsort((-p,d.map))
    rank=np.arange(len(idx))-d.starts[d.map[idx]]
    hit=(rank<m)&(d.Y[idx]>0)
    return np.bincount(d.map[idx],hit,minlength=d.n)>0
def fit_models(root,out,engine):
    d=dataset(root,engine)
    xx=d.X
    zero=xx.copy();zero[:,6:12]=0
    lex=lexicon(root,d,engine)
    arr={};hits={m:np.zeros((2,d.n),bool) for m in [1,2,3,5]}
    with np.load(root/(engine+'-v3.npz')) as z:
        for name in ['adapted','frozen','rule','ocr']:arr[name]=z[name].copy()
    for name in ['choice','tree','lex','stripped','margin','numeric']:
        arr[name]=np.zeros((2,d.n,2))
    config=[]
    for rep,part in enumerate(d.folds):
        for f in range(5):
            test=part==f
            train=~test
            losses=np.zeros((4,len(PEN)))
            for fit,val in inner(d,train,31200+10*rep+f):
                w=fit.astype(int);v=val.astype(int)
                for j,x in enumerate([xx,zero,design(d,lex,w)]):
                    d.X=x
                    for k,(pen,leaves) in enumerate(zip(PEN,LEAVES)):
                        res=d.fit(w,j==0,pen,leaves)
                        losses[j,k]+=objective(d.take(res[0]),v)
                        if j==0:losses[3,k]+=objective(d.take(res[2]),v)
            cfg=losses.argmin(1)
            config.append(cfg.tolist())
            w=train.astype(int)
            for j,x in enumerate([xx,zero,design(d,lex,w)]):
                d.X=x
                res=d.fit(w,j==0,PEN[cfg[j]],LEAVES[cfg[3]])
                p,q=res[:2]
                arr[['choice','stripped','lex'][j]][rep,test]=d.take(p)[test]
                if j==0:
                    arr['tree'][rep,test]=d.take(res[2])[test]
                    for key in ['numeric','margin']:arr[key][rep,test]=d.take(p,q,key)[test]
                    for m in hits:hits[m][rep,test]=topm(d,p,m)[test]
            d.X=xx
            print(engine,rep,f,cfg,flush=True)
    assert np.array_equal(hits[1],arr['choice'][:,:,1]==0)
    np.savez(root/(engine+'-v4.npz'),**arr,**{'top'+str(m):v for m,v in hits.items()})
    dump(out/(engine+'-grid.json'),{'order':['choice','stripped','lex','tree'],'penalties':PEN,'leaves':LEAVES,'settings':config})
if __name__=='__main__':
    root=private(Path(sys.argv[1]));out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    for engine in sys.argv[3:] or ['paddle','ocr']:fit_models(root,out,engine)
