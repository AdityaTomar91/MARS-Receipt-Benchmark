"""Risk for a seller sampled uniformly followed by a uniform page from that seller.
Uses every page in each group. Fixed sequence of nonnegative mean-one tests.
"""
import sys,json,math
from pathlib import Path
import numpy as np
from study3 import dump
from risk3 import english
from v2data import words,cohort
from external3 import join
from cv2study import Data
from inputs3 import private
CUTS=np.array([.90,.80,.70,.60,.50,.40,.30,.20,.10,0.])
GOALS=[.05,.10,.20]
def log_e(a,e,t):
    """a and e contain accepted fractions and joint mistake fractions by seller.
    Mix two bets after multiplying within each bet. No tuning on calibration data."""
    if np.any((e<0)|(a<e)|(a>1)):raise ValueError('Inconsistent cluster fractions')
    x=(t*a-e)/(1-t)
    with np.errstate(divide='ignore'):
        b=np.log1p(np.maximum(-1,x)).sum(axis=-2)
        c=np.log1p(.8*x).sum(axis=-2)
    return np.logaddexp(b,c)-np.log(2)
def aggregates(gr,sc,er):
    g,inv=np.unique(gr,return_inverse=True)
    inv=inv.ravel()
    n=np.bincount(inv)
    hit=(sc[:,None]>=CUTS).astype(int)
    def counts(x):
        res=np.zeros((len(g),len(CUTS)),int)
        np.add.at(res,inv,x)
        return res
    return n,counts(hit),counts(hit*er[:,None])
def certify(n,A,E,cal,check,goal):
    if set(cal)&set(check):raise ValueError('Overlap')
    a=A/n[:,None];e=E/n[:,None]
    v=log_e(a[cal],e[cal],goal)
    k=int(np.cumprod(v>=np.log(20)).sum())-1
    npage=int(n[check].sum())
    r=dict(cut=None,accepted=0,errors=0,check_pages=npage,coverage=0.,risk=None,
        first_evalue=float(np.exp(v[0])),cal_accepted=int(A[cal,0].sum()),cal_errors=int(E[cal,0].sum()))
    if k<0:return r
    den=a[check,k].sum()
    r.update(cut=float(CUTS[k]),accepted=int(A[check,k].sum()),errors=int(E[check,k].sum()),
             coverage=float(den/len(check)),risk=float(e[check,k].sum()/den) if den else None)
    return r
def study(rows,train,reps=500):
    rows={i:v for i,v in rows.items() if v[1]}
    d=Data(None,{**train,**rows})
    mask=np.array([i in train for i in d.ids])
    if set(d.g[mask])&set(d.g[~mask]):raise ValueError('Training overlap')
    p,_=d.fit(mask.astype(float),False)
    proposal=d.take(p)[~mask]
    n,A,E=aggregates(d.g[~mask],proposal[:,0],proposal[:,1])
    nc=4*len(n)//5
    order=np.random.default_rng(41207).permutation(len(n))
    res={'sellers':len(n),'cal':nc,'test':len(n)-nc,'n':len(rows),'repetitions':reps,'targets':{}}
    for goal in GOALS:
        main=certify(n,A,E,order[:nc],order[nc:],goal)
        rng=np.random.default_rng(41208)
        obs=[]
        for s in range(reps):
            z=rng.permutation(len(n))
            obs.append(certify(n,A,E,z[:nc],z[nc:],goal))
        good=[x for x in obs if x['risk'] is not None]
        res['targets'][str(goal)]=dict(primary=main,certified=sum(x['cut'] is not None for x in obs),
            nonempty=len(good),mean_coverage=float(np.mean([x['coverage'] for x in obs])),
            check_exceed=sum(x['risk']>goal for x in good),median_risk=float(np.median([x['risk'] for x in good])) if good else None)
    return res
def power(reps=5000):
    rng=np.random.default_rng(410)
    out={}
    for t in GOALS:
        table=[]
        for n in [25,50,75,100,125,150,200,250,300,400,500,750,1000]:
            answers=[]
            for p in [t/4,t]:
                # Seller pages perfectly correlated, 60% sellers eligible, all-or-none errors.
                m=rng.binomial(n,.6,size=reps);u=rng.binomial(m,p)
                b=np.where(u==0,m*(-np.log1p(-t)),-np.inf)
                c=(m-u)*np.log1p(.8*t/(1-t))+u*np.log(.2)
                answers.append(float(np.mean(np.logaddexp(b,c)>=np.log(40))))
            table.append([n,*answers])
        out[str(t)]=table
    return out
def run(root,out):
    rows=cohort(root)
    tr={i:('train',g,y,words(root,i,'paddle')) for i,(s,g,y) in rows.items() if s=='train'}
    te={i:('test',g,y,words(root,i,'paddle')) for i,(s,g,y) in rows.items() if s!='train'}
    jp={'jp-'+str(i):('external','jp-'+g if g else '',y,z['paddle']) for i,y,_,g,z in join(root,'japan') if y is not None}
    res={}
    for name,group in [('Portugal',te),('SROIE626',english(root)),('Japan',jp)]:
        res[name]=study(group,tr)
        print(name,[r['certified'] for r in res[name]['targets'].values()],flush=True)
    dump(out/'seller.json',res)
    dump(out/'power.json',power())
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
