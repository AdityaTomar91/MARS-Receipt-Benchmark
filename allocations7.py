"""Assignment sensitivity. The check exceedance rate is not population validity."""
import json,sys
from pathlib import Path
import numpy as np
from design7 import load,goals,PRIMARY
from inputs3 import private
from study3 import dump

def summarize(x,q):
    issued,c,j=x.T
    keep=c>0
    r=j[keep]/c[keep]
    ex=int(sum(r>q+1e-12))
    return dict(issued=int(sum(issued)),coverage=float(c.mean()),sd=float(c.std()),
                allocation_quantiles=np.quantile(c,[.025,.25,.5,.75,.975]).tolist(),
                zero_coverage=int(sum(~keep)),nonempty=len(r),above=ex,
                check_exceedance=ex/len(r) if len(r) else None,
                safe35=int(sum((c>=.35-1e-12)&(j<=q*c+1e-12))),
                conditional_coverage=float(c[keep].mean()) if len(r) else None,
                risk_median=float(np.median(r)) if len(r) else None)
def repeated(data,qs,reps=1000):
    orders=np.random.default_rng(71003)
    draws=np.random.default_rng(71004)
    data.sample(data.c,draws) # initial draw in design7
    result={};store={q:{} for q in qs}
    for i in range(reps):
        ids=orders.permutation(data.pool);c,t=ids[:len(data.c)],ids[len(data.c):]
        j=data.sample(c,draws)
        for q in qs:
            dec=data.run(c,t,j,q)
            for name,r in dec.items():
                store[q].setdefault(name,[]).append([r['index']>=0,r['coverage'],r['joint']])
        if i%250==249:print('allocations',i+1,flush=True)
    for q,items in store.items():
        x={k:np.asarray(v,float) for k,v in items.items()}
        diff=x['monitored'][:,1]-x['exact'][:,1]
        result[str(q)]=dict(rules={k:summarize(v,q) for k,v in x.items()},
            delta=float(diff.mean()),paired_range=np.quantile(diff,[.025,.975]).tolist(),
            wins=int(sum(diff>1e-12)),losses=int(sum(diff< -1e-12)))
    return result
def run(root,out,name):
    if not (out/'retail-first.json').exists():raise ValueError('Complete fresh split first')
    d=load(root,name)
    frozen=json.loads((out/(name+'-first.json')).read_text())
    assert frozen['cohort']==d.describe()
    result=repeated(d,goals(name))
    if name=='pp5':
        old=load(root,'tesseract')
        assert np.array_equal(d.g,old.g) and np.array_equal(d.c,old.c)
        result['paired_candidate']=dict(both=int((d.gold&old.gold).sum()),tesseract_only=int((old.gold&~d.gold).sum()),
            pp5_only=int((d.gold&~old.gold).sum()),neither=int((~old.gold&~d.gold).sum()))
    dump(out/(name+'-allocations.json'),result)
if __name__=='__main__':
    for name in sys.argv[3:]:run(private(Path(sys.argv[1])),Path(sys.argv[2]),name)
