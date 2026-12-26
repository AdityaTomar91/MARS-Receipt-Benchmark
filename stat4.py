"""Rebuild nested risk estimates and enumerate every policy pair using paired seller resampling."""
from pathlib import Path
import itertools,json,sys,csv
import numpy as np
from areas3 import scores,engines,one,summarize,seller_draws
from study3 import dump,dataset
from inputs3 import private
from cv2study import ranked
def holm(ps):
    x=np.asarray(ps)
    ix=np.argsort(x);y=np.zeros_like(x,dtype=float)
    y[ix]=np.minimum(1,np.maximum.accumulate(x[ix]*(len(ix)-np.arange(len(ix)))))
    return y.tolist()
def classify(x,tol=1e-10):
    return np.where(abs(x)<=tol,0,np.sign(x)).astype(int)
def pairs(names,cube):
    contrasts=[]
    for i,j in itertools.combinations(range(len(names)),2):
        z=cube[:,i]-cube[:,j]
        a,g,h=(classify(z[:,m]) for m in [0,4,8])
        r={'a':names[i],'b':names[j]}
        for key,m,n in [('A_half',a,h),('J_half',g,h),('A_J',a,g)]:
            r[key]=dict(opposite=bool(m[0]*n[0]==-1),tied=bool(m[0]*n[0]==0),
                        bootstrap=float(np.mean(m[1:]*n[1:]==-1)))
        contrasts.append(r)
    return contrasts
def run(root,out,B=2000):
    base={};methods={};values={};ps=[];tests=[]
    for engine in ('paddle','ocr'):
        d=base[engine]=dataset(root,engine)
        with np.load(root/(engine+'-v4.npz')) as z:
            M=methods[engine]={k:z[k] for k in z.files if not k.startswith('top')}
            top={k:z[k] for k in z.files if k.startswith('top')}
        draws=list(seller_draws(d,B))
        z={}
        for m,arr in M.items():
            if any(not np.array_equal(np.isfinite(a[:,0]),d.any) for a in arr):raise ValueError('Feasibility changed')
            z[m]=np.stack([one(d.gold,arr,w) for w in draws])
            print(engine,m,flush=True)
        values[engine]=z
        result={k:summarize(v[0],v[1:]) for k,v in z.items()}
        for k in z:
            if k=='choice':continue
            v=z[k]-z['choice']
            result[k+'-choice']=summarize(v[0],v[1:])
            for idx,metric in [(0,'aurc'),(4,'augrc'),(8,'half')]:
                # Exploratory centered bootstrap test, followed by Holm adjustment.
                ps.append(float((1+np.sum(abs(v[1:,idx]-v[0,idx])>=abs(v[0,idx])-1e-12))/(B+1)))
                tests.append(dict(engine=engine,comparator=k,metric=metric))
        count={}
        for k,v in top.items():
            def measure(w):
                h=int(w.sum())//2
                return [float((v@w).mean()/w.sum()),float(np.mean([1-v[j,ranked(x,w)[:h]].mean() for j,x in enumerate(M['choice'])]))]
            arr=np.array([measure(w) for w in draws])
            count[k]=[np.r_[arr[0,i],np.quantile(arr[1:,i],[.025,.975])].tolist() for i in [0,1]]
        P=pairs(list(z),np.stack(list(z.values()),axis=1))
        dump(out/(engine+'-estimates.json'),dict(n=int(d.n),groups=int(d.ng),attainable=int(d.any.sum()),available=int(d.gold.sum()),
             draws=B,estimates=result,topm=count,pairs=P))
    for v,p,q in zip(tests,ps,holm(ps)):v.update(raw=p,holm=q)
    dump(out/'holm.json',tests)
    dump(out/'engine.json',engines(base['paddle'],base['ocr'],methods['paddle']['choice'],methods['ocr']['choice'],B))
    with (root/'v4-private-scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['engine','method','repeat','page_index','score','error','available'])
        for e,M in methods.items():
            for k,arr in M.items():
                for j,a in enumerate(arr):
                    for i,(s,y) in enumerate(a):
                        writer.writerow([e,k,j+1,i+1,float(s) if np.isfinite(s) else '',int(y) if np.isfinite(s) else '',int(base[e].gold[i])])
    print('statistics complete',flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
