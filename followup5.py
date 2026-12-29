"""Secondary analyses. No selection of models or cutoffs from these results."""
import sys,json
from pathlib import Path
import numpy as np
from domains5 import japan,cord,split_fit,dataset,Data,dump,private
from risk4 import aggregates,CUTS
from tests5 import ceiling,evaluate
from study3 import dataset
from v2data import words,cohort

def primary(root,results):
    d,_=japan(root);tr,cal,check=split_fit(d,'Japan')
    p,_=d.fit(tr.astype(float),False);pred=d.take(p)[~tr]
    n,A,E=aggregates(d.g[~tr],pred[:,0],pred[:,1])
    cut=results['Japan']['targets']['0.1']['methods']['adaptive']['cut']
    if cut is None:return {'cut':None}
    k=np.where(CUTS==cut)[0][0]
    a=A[check,k]/n[check];e=E[check,k]/n[check]
    rng=np.random.default_rng(50411)
    counts=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=5000)
    denom=counts@a
    return dict(cut=cut,groups=len(a),singleton=int((n[check]==1).sum()),
        coverage=np.quantile(denom/len(a),[.025,.975]).tolist(),
        risk=np.quantile((counts@e)[denom>0]/denom[denom>0],[.025,.975]).tolist(),
        zero=int((denom==0).sum()))
def tess(root):
    d=dataset(root,'ocr')
    tr,cal,check=split_fit(d,'Portugal')
    p,_=d.fit(tr.astype(float),False)
    a=d.take(p)[~tr]
    return evaluate(d.g[~tr],a[:,0],a[:,1],d.gold[~tr],cal,check)
def field_predict(d,multi,ocr):
    tr,_,_=split_fit(d,'CORD')
    def compare(panel,train,idx):
        # Refit one model per field using only complete training triples.
        keys=[panel.ids[i] for i in idx if panel.ids[i] in multi and panel.any[i]]
        fit=[d.ids[i] for i in train if d.ids[i] in multi and d.any[i]]
        assert not {d.rows[i][1] for i in fit}&{panel.rows[i][1] for i in keys}
        data={}
        for ds,ids in [(d,fit),(panel,keys)]:
            for i in ids:
                j=ds.ids.index(i);s=slice(ds.starts[j],ds.starts[j+1])
                data[i]=(ds.examples[j][0],ds.X[s])
        # Use separate softmax likelihoods over the same amount lists.
        from scipy.optimize import minimize
        X=np.vstack([data[i][1] for i in fit])
        ids=np.repeat(np.arange(len(fit)),[len(data[i][0]) for i in fit])
        def model(field):
            y=np.array([v==multi[i][field] for i in fit for v in data[i][0]],float)
            def loss(w):
                z=X@w;ex=np.exp(np.clip(z,-50,50));den=1+np.bincount(ids,ex)
                return (np.log(den).sum()-z@y)/len(fit)+.0015*w@w, X.T@(ex/den[ids]-y)/len(fit)+.003*w
            opt=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':200})
            if not opt.success:raise RuntimeError(opt.message)
            return opt.x
        W=np.stack([model(k) for k in range(3)],axis=1)
        rows=[]
        for i in keys:
            vals,feat=data[i]
            z=feat@W;ex=np.exp(np.clip(z,-50,50))
            confidence=(ex.max(0)/(1+ex.sum(0))).min()
            missing=sum(x not in vals for x in multi[i])
            wrong=sum(vals[j]!=x for j,x in zip(z.argmax(0),multi[i]))
            rows.append((confidence,missing,wrong))
        rows.sort(key=lambda z:-z[0])
        risk={}
        for pct in [50,80,100]:
            k=len(rows)*pct//100
            r=sum(sorted(m for c,m,w in rows)[:k])
            missing=sum(m for c,m,w in rows[:k]);err=sum(w for c,m,w in rows[:k])
            risk[pct]=dict(n=k,floor=r,selection=missing-r,wrong=err-missing,errors=err)
        return dict(train=len(fit),test=len(keys),risk=risk)
    banned={v[1] for v in ocr.rows.values()}
    return dict(transcribed=compare(d,np.flatnonzero(tr),np.flatnonzero(~tr)),
        test_ocr=compare(ocr,[j for j,i in enumerate(d.ids) if d.rows[i][1] not in banned],range(ocr.n)))
if __name__=='__main__':
    root=private(Path(sys.argv[1]));out=Path(sys.argv[2])
    results=json.loads((out/'domains.json').read_text())
    t=tess(root)
    print('tess complete',flush=True)
    d,_,multi,ocr=cord(root)
    fields=field_predict(d,multi,ocr)
    print('fields',fields,flush=True)
    jp=primary(root,results)
    dump(out/'followup.json',dict(Japan=jp,Tesseract=t,fields=fields))
