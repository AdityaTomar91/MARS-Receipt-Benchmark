"""Repeated grouped evaluation. Store page-level results ONLY in the private directory."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import sys,json,csv,pickle
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest
import lightgbm as lgb
from v2data import cohort,words,folds
from amounts2 import candidates
from policy import conformal_quantile
SEEDS=(2601,2602)

class Data:
    def __init__(self,root,custom=None):
        rows=cohort(root) if custom is None else {i:v[:3] for i,v in custom.items()}
        self.ids=sorted(rows)
        self.n=len(rows)
        self.rows=rows
        self.g=np.unique([rows[i][1] for i in self.ids],return_inverse=True)[1].ravel()
        self.ng=max(self.g)+1
        self.folds=[folds(rows,s) for s in SEEDS]
        self.examples=[]
        self.map=[]
        self.Y=[]
        self.X=[]
        self.words=[]
        self.deterministic=defaultdict(list)
        for j,i in enumerate(self.ids):
            ws=words(root,i) if custom is None else custom[i][3]
            ex=candidates(ws)
            self.examples.append(ex)
            vals,F,grp,idx=ex
            y=rows[i][2]
            if not vals:
                for m in ['rule','ocr']:self.deterministic[m].append([-np.inf,1])
                continue
            rule=4*F[:,6]+F[:,7]-3*F[:,8]-2*F[:,9]+F[:,3]+F[:,2]
            win=int(rule.argmax())
            for m,s in [('rule',rule[win]),('ocr',F[win,1])]:
                self.deterministic[m].append([s,int(vals[grp[win]]!=y)])
            for v,k in enumerate(vals):
                mask=np.where(np.array(grp)==v)[0]
                self.map.append(j)
                self.Y.append(int(y==k))
                self.X.append(F[mask].max(axis=0))
                self.words.append([idx[q] for q in mask])
        self.X=np.array(self.X)
        self.Y=np.array(self.Y)
        self.map=np.array(self.map)
        self.gold=np.bincount(self.map,self.Y,minlength=self.n)>0
        self.any=np.bincount(self.map,minlength=self.n)>0
        self.starts=np.searchsorted(self.map,np.arange(self.n+1))
        self.D={k:np.array(v) for k,v in self.deterministic.items()}
    def scores(self,s):
        # Proposal for each document. Missing-option logit equals zero.
        v=np.exp(np.clip(s,-50,50))
        denom=1+np.bincount(self.map,v,minlength=self.n)
        return v/denom[self.map],1/denom
    def fit(self,weight,tree=True,penalty=.0015,leaves=12):
        k=weight[self.map]
        def loss(w):
            s=self.X@w
            exp=np.exp(np.clip(s,-50,50))
            z=1+np.bincount(self.map,exp,minlength=self.n)
            y=self.Y*k
            loss=(weight@np.log(z)-s@y)/weight.sum()+penalty*(w@w)
            grad=(self.X.T@((exp/z[self.map]-self.Y)*k))/weight.sum()+2*penalty*w
            return loss,grad
        opt=minimize(loss,np.zeros(17),jac=True,method="L-BFGS-B",options={"maxiter":120,"ftol":1e-9})
        if not opt.success:raise ValueError(str(opt.message))
        p,other=self.scores(self.X@opt.x)
        if not tree:return p,other
        good=k>0
        dataset=lgb.Dataset(self.X[good],label=self.Y[good],weight=k[good].astype(float))
        model=lgb.train(dict(objective="binary",learning_rate=.08,num_leaves=leaves,
               min_data_in_leaf=20,verbosity=-1,num_threads=1,seed=239,force_col_wise=True,
               deterministic=True),dataset,num_boost_round=50)
        return p,other,model.predict(self.X,num_threads=1)
    def take(self,scores,other=None,style=None):
        out=np.column_stack([np.full(self.n,-np.inf),np.ones(self.n)])
        # Candidate rows are sorted by page then ascending value.
        mx=np.full(self.n,-np.inf)
        np.maximum.at(mx,self.map,scores)
        pos=np.where(scores==mx[self.map])[0]
        hits,first=np.unique(self.map[pos],return_index=True)
        win=pos[first]
        out[hits,0]=scores[win]
        out[hits,1]=1-self.Y[win]
        if style=="margin":
            nxt=other.copy()
            vals=scores.copy()
            vals[win]=-np.inf
            np.maximum.at(nxt,self.map,vals)
            out[hits,0]-=nxt[hits]
        if style=="numeric":
            out[hits,0]/=np.maximum(1e-15,1-other[hits])
        return out

def cross(d,part,weights,extended=False):
    result={}
    sets=[]
    for fold in range(5):
        test=(part==fold)
        train=weights*(~test)
        p,q,z=d.fit(train)
        out={"choice":d.take(p),"tree":d.take(z)}
        if extended:
            out.update(margin=d.take(p,q,"margin"),numeric=d.take(p,q,"numeric"))
            cal=part==((fold+1)%5)
            pp,other=d.fit(train*(~cal),False)
            assigned=np.bincount(d.map,pp*d.Y,minlength=d.n)+other*(~d.gold)
            scores=1-assigned
            for mode in ('page','seller'):
                values=scores[cal] if mode=='page' else [max(scores[d.g==g]) for g in np.unique(d.g[cal])]
                cut=conformal_quantile(values)
                select=(1-pp<=cut)
                singles=(np.bincount(d.map,select,minlength=d.n)==1)&(1-other>cut)&test
                err=singles&(np.bincount(d.map,select*d.Y,minlength=d.n)==0)
                hit=scores<=cut
                sets.append(dict(mode=mode,fold=fold,cut=float(cut),accepted=int(sum(singles)),errors=int(sum(err)),
                    sellers=int(len(np.unique(d.g[test]))),fully_covered=int(sum(all(hit[d.g==g]) for g in np.unique(d.g[test]))),
                    page_inclusion=int(sum(hit[test]))))
        for name,array in out.items():
            result.setdefault(name,np.empty((d.n,2)))[test]=array[test]
    return result,sets

def ranked(a,weights):
    ix=np.where(np.isfinite(a[:,0]))[0]
    ix=ix[np.argsort(-a[ix,0],kind="stable")]
    return np.repeat(ix,weights[ix].astype(int))

def risk(a,w,k):
    ids=ranked(a,w)[:k]
    return float(a[ids,1].mean())

def curve(d,a):
    ids=ranked(a,np.ones(d.n))
    k=np.arange(1,len(ids)+1)
    errors=a[ids,1].cumsum()
    missing=(~d.gold[ids]).cumsum()
    floor=np.maximum(0,k-d.gold.sum())
    values=np.stack((k/d.n,errors/k,floor/k,(missing-floor)/k,(errors-missing)/k),axis=1)
    assert np.allclose(values[:,1],values[:,2:].sum(axis=1))
    assert (values>=0).all()
    return values

def report(d,outputs,root,out):
    results={}
    with (out/"curves.csv").open("w",newline="") as f,(root/"scores-local.csv").open("w",newline="") as af:
        writer=csv.writer(f)
        writer.writerow(["method","accepted","coverage","risk","floor","selection","ranking"])
        aw=csv.writer(af)
        aw.writerow(["page_index","repeat","method","score","error","available"])
        for m,aa in outputs.items():
            c=np.mean([curve(d,a) for a in aa],axis=0)
            for j,row in enumerate(c):writer.writerow([m,j+1,*np.round(row,8)])
            for r,a in enumerate(aa):
                for i,(s,e) in enumerate(a):
                    aw.writerow([i+1,r+1,m,float(s) if np.isfinite(s) else "",int(e) if np.isfinite(s) else "",int(d.gold[i])])
            result=dict(aurc=float(c[:,1].mean()),area_parts=c[:,2:].mean(axis=0).tolist(),max_k=len(c),budget={})
            rng=np.random.default_rng(817)
            wt=rng.multinomial(d.ng,np.ones(d.ng)/d.ng,size=2000)[:,d.g]
            sizes=wt.sum(axis=1)
            for pct in (10,25,50,75):
                k=d.n*pct//100
                if k>len(c):continue
                estimates=[]
                for a in aa:
                    ids=ranked(a,np.ones(d.n))
                    mul=wt[:,ids]
                    taken=np.minimum((sizes*pct//100)[:,None],mul.cumsum(axis=1))
                    estimates.append((np.diff(taken,axis=1,prepend=0)@a[ids,1])/taken[:,-1])
                result['budget'][str(pct)]=dict(k=k,risk=float(c[k-1,1]),interval=np.quantile(np.mean(estimates,axis=0),[.025,.975]).tolist())
            results[m]=result
    return results

def refit(d,B,root):
    rng=np.random.default_rng(9240)
    file=root/"refit-draws.jsonl"
    prior=file.read_text().splitlines() if file.exists() else []
    diffs=[]
    for i in range(B):
        weights=rng.multinomial(d.ng,np.ones(d.ng)/d.ng)[d.g]
        fi=folds(d.rows,30000+i)
        if i<len(prior):diffs.append(float(prior[i]));continue
        res,_=cross(d,fi,weights)
        k=int(sum(weights)//2)
        delta=risk(res['tree'],weights,k)-risk(res['choice'],weights,k)
        diffs.append(delta)
        with file.open("a") as f:print(delta,file=f)
        if i%10==0:print("refit",i,flush=True)
    return dict(B=B,interval=np.quantile(diffs,[.025,.975]).tolist())

def run(root,out,B):
    d=Data(root)
    print("pages, candidate rows",d.n,len(d.X),flush=True)
    outputs=defaultdict(list)
    sets=[]
    for rep,part in enumerate(d.folds):
        result,conf=cross(d,part,np.ones(d.n),True)
        for method,a in {**d.D,**result}.items():outputs[method].append(a)
        sets.append(conf)
    a,b=outputs['tree'][0],outputs['choice'][0]
    def bad(o):
        mask=np.zeros(d.n,bool)
        index=ranked(o,np.ones(d.n))[:d.n//2]
        mask[index]=o[index,1]>0
        return mask
    x,y=bad(a),bad(b)
    u=int(sum(x&~y));v=int(sum(y&~x))
    stats=dict(n=d.n,sellers=int(d.ng),available=int(sum(d.gold)),
              mcnemar=dict(only_tree_wrong=u,only_choice_wrong=v,p=binomtest(u,u+v).pvalue if u+v else 1.),
              conformal=sets)
    np.savez(root/"base_scores.npz",**{k:np.array(v) for k,v in outputs.items()})
    stats["metrics"]=report(d,outputs,root,out)
    print("base results done",flush=True)
    stats["refit"]=refit(d,B,root)
    delta=stats["metrics"]["tree"]["budget"]["50"]["risk"]-stats["metrics"]["choice"]["budget"]["50"]["risk"]
    stats["refit"]["observed"]=delta
    draws=np.array([float(t) for t in (root/"refit-draws.jsonl").read_text().splitlines()][:B])
    stats["refit"]["centered_p"]=float((1+np.sum(abs(draws-delta)>=abs(delta)))/(B+1))
    (out/"cross_validation.json").write_text(json.dumps(stats,indent=2)+"\n")
if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
