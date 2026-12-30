"""Grouped sampling, pilot design and monitored tests. All arrays of individuals stay local."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import bdtr
from tests5 import bet
from inputs3 import private
from study3 import dump
LOG=np.log(20.);LOG40=np.log(40.)
PRIMARY={'retail':.10,'portugal':.10,'writers':.02,'tesseract':.10,'pp5':.10}
def goals(name):
    return {'writers':[.01,.02,.03],'retail':[.10]}.get(name,[.05,.1,.2])

def load(root,name):
    if name=='pp5' and not (root/'pp7.npz').exists():
        import jp6
        d=jp6.dataset(root,'jp7')
        tr=np.array([d.rows[i][0]=='train' for i in d.ids])
        assert not set(d.g[tr])&set(d.g[~tr])
        pred=d.take(d.fit(tr.astype(float),False)[0])[~tr]
        np.savez(root/'pp7.npz',g=d.g[~tr],prediction=pred,gold=d.gold[~tr])
    source={'tesseract':'japan6','pp5':'pp7','portugal':'portugal6','writers':'writer6','retail':'retail7'}[name]
    with np.load(root/(source+'.npz'),allow_pickle=False) as z:
        if 'prediction' in z:
            score,err=z['prediction'].T;gold=z['gold']
        else:
            score,err=z['score'],z['error'];gold=np.ones(len(err),bool)
        info=json.loads(str(z['info'])) if 'info' in z else {}
        g,idx=np.unique(z['g'],return_inverse=True);idx=idx.ravel()
        if name=='retail':
            pilot,c,t=[np.searchsorted(g,z[k]) for k in ('pilot','cal','check')]
        else:
            p=np.random.default_rng(71002).permutation(len(g))
            m=len(g)//5
            pilot,c,t=np.split(p,[m,m+(len(g)-m)*7//10])
        assert np.array_equal(np.sort(np.r_[pilot,c,t]),np.arange(len(g)))
    return Study(idx,score.astype(float),err.astype(int),gold,pilot,c,t,info)
def grid(score,w):
    ok=np.isfinite(score)
    if not ok.any():return np.array([0.])
    ii=np.flatnonzero(ok);ii=ii[np.argsort(-score[ii],kind='stable')]
    cw=w[ii].cumsum()
    j=np.searchsorted(cw,np.arange(1,41)/40*cw[-1]-1e-12)
    return np.unique(np.r_[score[ii[np.minimum(j,len(ii)-1)]],0.])[::-1]

def factors(a,e,q):
    # log capital increments of both components. An all-wrong group kills the unit stake.
    x=np.maximum(-1.,(q*a-e)/(1-q))
    with np.errstate(divide='ignore'):
        return np.log1p(.8*x),np.log1p(x)
def mixpath(a,e,q,axis=0):
    u,v=factors(a,e,q)
    return np.logaddexp(u.cumsum(axis),v.cumsum(axis))-np.log(2.)
def prefix(ok):
    return np.cumprod(ok,axis=-1).sum(-1)-1
def tails(n,x,q):
    return (n>0)&(bdtr(x.astype(int),n.astype(int),q)<=.05)
def choose(a,e,A,E,u,v,q):
    path=mixpath(a,e,q)
    return {k:int(prefix(z)) for k,z in dict(
        monitored=path.max(0)>=LOG,terminal=path[-1]>=LOG,
        exact=tails(u.sum(0),v.sum(0),q),
        matched=mixpath(u,v,q).max(0)>=LOG,
        adaptive=bet(a,e,q).max(0)>=LOG,
        pooled=tails(A.sum(0),E.sum(0),q)).items()}

class Study:
    def __init__(self,g,s,y,gold,pilot,c,t,info):
        self.g,self.s,self.y,self.gold=g,s,y,gold
        self.pilot,self.c,self.t=pilot,c,t
        self.pool=np.sort(np.r_[c,t])
        self.n=np.bincount(g);self.start=self.n.cumsum()-self.n
        self.idx=np.argsort(g,kind='stable')
        keep=np.isin(g,pilot)
        self.cuts=grid(s[keep],1/self.n[g[keep]])
        self.hit=(s[:,None]>=self.cuts).astype(np.int8)
        self.bad=self.hit*y[:,None]
        self.A,self.E=self.count(self.hit),self.count(self.bad)
        self.a,self.e=self.A/self.n[:,None],self.E/self.n[:,None]
        self.info=info
    def count(self,z):
        return np.add.reduceat(z[self.idx],self.start,axis=0)
    def path(self,q):
        f=factors(self.a[self.pilot],self.e[self.pilot],q)[0].mean(0)
        return slice(int(np.argmax(f)),None)
    def sample(self,c,rng):
        return self.idx[self.start[c]+(rng.random(c.shape)*self.n[c]).astype(int)]
    def run(self,c,t,j,q):
        path=self.path(q)
        decisions=choose(self.a[c,path],self.e[c,path],self.A[c,path],self.E[c,path],
                         self.hit[j,path],self.bad[j,path],q)
        C=self.a[t,path].mean(0);J=self.e[t,path].mean(0)
        out={}
        for label,k in decisions.items():
            coverage=float(C[k]) if k>=0 else 0.
            joint=float(J[k]) if k>=0 else 0.
            out[label]=dict(index=k,coverage=coverage,joint=joint,risk=joint/coverage if coverage else None)
        return out
    def primary(self,q,j):
        c,t=self.c,self.t
        dec=self.run(c,t,j,q);path=self.path(q)
        res={}
        for key,values in dec.items():
            k=values['index'];issued=k>=0
            res[key]=dict(values,accepted=int(self.A[t,path][:,k].sum()) if issued else 0,
                          wrong=int(self.E[t,path][:,k].sum()) if issued else 0)
        def rates(k):
            i=dec[k]['index']
            return self.a[t,path][:,i] if i>=0 else np.zeros(len(t))
        diff=rates('monitored')-rates('exact')
        rng=np.random.default_rng(71005)
        boot=np.concatenate([diff[rng.integers(len(t),size=(100,len(t)))].mean(1) for _ in range(20)])
        return dict(rules=res,delta=float(diff.mean()),conditional_ci=np.quantile(boot,[.025,.975]).tolist(),
                    grid_points=len(self.cuts),entry_rank=path.start,sequence=len(self.cuts[path]),
                    initial_eligible_groups=int(sum(self.A[c,path.start]>0)),
                    pilot_coverage=float(self.a[self.pilot,path.start].mean()))
    def describe(self):
        return dict(self.info,groups=len(self.n),units=len(self.g),pilot=len(self.pilot),
                    calibration=len(self.c),check=len(self.t),check_units=int(self.n[self.t].sum()),
                    available=int(self.gold.sum()),correct=int(sum(self.y==0)),
                    feasible=int(np.isfinite(self.s).sum()),singletons=int(sum(self.n[self.pool]==1)),
                    max_size=int(max(self.n[self.pool])),population_groups=len(self.pool),
                    population_units=int(self.n[self.pool].sum()))
def first(root,out,name):
    data=load(root,name);out.mkdir(exist_ok=True,parents=True)
    j=data.sample(data.c,np.random.default_rng(71004))
    r=dict(cohort=data.describe(),first={str(q):data.primary(q,j) for q in goals(name)})
    dump(out/(name+'-first.json'),r)
    print(name,r['cohort'],r['first'][str(PRIMARY[name])],flush=True)
if __name__=='__main__':first(private(Path(sys.argv[1])),Path(sys.argv[2]),sys.argv[3])
