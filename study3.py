"""Two seller-disjoint five-fold repetitions with equally sized searches for learned rankers."""
from pathlib import Path
import sys,os,collections,json,csv,time
import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest
from safetensors import safe_open
from cv2study import Data,cross,ranked
from v2data import cohort,words
from areas3 import split_curve,scores,engines,one,summarize
from inputs3 import private

def dump(file,data):
    file.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def dataset(root,engine):
    return Data(root,{i:(s,g,y,words(root,i,engine)) for i,(s,g,y) in cohort(root).items()})
def read_vectors(root,engine,d):
    cache=root/("vectors" if engine=="ocr" else "vectors-"+engine)
    with safe_open(str(root/"lay-model.safetensors"),framework="np") as f:
        params=np.vstack((f.get_tensor("classifier.weight").T,f.get_tensor("classifier.bias")))
    x=np.zeros((len(d.map),len(params)),np.float32)
    frozen=np.zeros(len(x))
    for j,i in enumerate(d.ids):
        with np.load(cache/(i+'.npz')) as data:
            ids,z,prob=[data[k] for k in ('ids','x','prob')]
        for k in range(d.starts[j],d.starts[j+1]):
            ix=np.flatnonzero(np.isin(ids,d.words[k]))
            if len(ix):
                pos=ix[prob[ix].argmax()]
                x[k,:-1]=z[pos]
                x[k,-1]=1
                frozen[k]=prob[pos]
    return (x,params),d.take(frozen)

def head(d,v,train,seed,lr):
    x,params=v
    theta=params.copy()
    valid=x[:,-1]!=0
    rows=np.flatnonzero(valid & train[d.map])
    m=np.zeros_like(theta);s=m.copy()
    rng=np.random.default_rng(seed)
    t=0
    for epoch in range(5):
        rng.shuffle(rows)
        for first in range(0,len(rows),128):
            idx=rows[first:first+128]
            t+=1
            batch=x[idx]
            logits=batch@theta
            delta=softmax(logits,axis=1)
            delta[:,:7]-=(1-d.Y[idx,None])*softmax(logits[:,:7],axis=1)
            delta[:,7:]-=d.Y[idx,None]*softmax(logits[:,7:],axis=1)
            grad=batch.T@delta/len(idx)
            m=.9*m+.1*grad;s=.999*s+.001*grad**2
            theta-=lr*(m/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8)
    p=softmax(x@theta,axis=1)[:,7:].sum(1)
    p[~valid]=0
    return d.take(p)
def inner(d,train,seed):
    groups=np.unique(d.g[train])
    rng=np.random.default_rng(seed);rng.shuffle(groups)
    for j in range(3):
        val=np.isin(d.g,groups[j::3])
        if np.any(val&~train):raise ValueError('Inner seller leakage')
        yield train&~val,val
def objective(a,w):
    ix=ranked(a,w)
    if len(ix)==0:return 1.
    return float((a[ix,1].cumsum()/np.arange(1,len(ix)+1)).mean())
GRID=((.0015,12,.0007),(.006,6,.0002))
def fold_fit(d,train,w,seed,v=None):
    names=['choice','tree']+(['adapted'] if v is not None else [])
    loss=np.zeros((len(GRID),len(names)))
    for r,(fit,val) in enumerate(inner(d,train,seed)):
        for i,(pen,leaves,lr) in enumerate(GRID):
            p,q,z=d.fit(w*fit,penalty=pen,leaves=leaves)
            candidates=[d.take(p),d.take(z)]
            if v is not None:candidates.append(head(d,v,fit,seed+100+r,lr))
            loss[i]+=[objective(a,val*w) for a in candidates]
    pick=loss.argmin(0)
    p,q,z=d.fit(w*train,penalty=GRID[pick[0]][0],leaves=GRID[pick[1]][1])
    result=dict(choice=d.take(p),tree=d.take(z),margin=d.take(p,q,'margin'),numeric=d.take(p,q,'numeric'))
    if v is not None:result['adapted']=head(d,v,train,seed+500,GRID[pick[2]][2])
    return result,{k:int(i) for k,i in zip(names,pick)}
def nested(d,part,w,seed,v=None):
    out={};choices=[]
    for f in range(5):
        test=(part==f)
        train=(~test)&(w>0)
        if set(d.g[test])&set(d.g[train]):raise ValueError('Outer seller leakage')
        vals,pick=fold_fit(d,train,w,seed+f,v)
        for k,vv in vals.items():
            out.setdefault(k,np.zeros_like(vv))[test]=vv[test]
        choices.append(pick)
    return out,choices
def run_engine(root,out,engine,B):
    d=dataset(root,engine)
    v,base=read_vectors(root,engine,d)
    m=collections.defaultdict(list)
    selections=[];conformal=[]
    w=np.ones(d.n,dtype=int)
    for j,part in enumerate(d.folds):
        vals,picks=nested(d,part,w,31200+10*j,v)
        for k,x in {**d.D,'frozen':base,**vals}.items():m[k].append(x)
        selections.append(picks)
        _,sets=cross(d,part,w,True)
        conformal.append({mode:{key:sum(t[key] for t in sets if t['mode']==mode)
            for key in ('sellers','fully_covered','page_inclusion','accepted','errors')} for mode in ('seller','page')})
        print(engine,'nested',j+1,flush=True)
    np.savez(root/(engine+'-v3.npz'),gold=d.gold,**m)
    target=out/(engine+'-curve.csv')
    with target.open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['policy','accepted','coverage','risk','floor','selection','choice','generalized_risk'])
        for name,arr in m.items():
            c=np.mean([split_curve(d.gold,x,w) for x in arr],0)
            for k,row in enumerate(c,1):writer.writerow([name,k,k/d.n,*(row/k),row[0]/d.n])
    def bad(x):
        ret=np.zeros(d.n,bool)
        ix=ranked(x,w)[:d.n//2]
        ret[ix]=x[ix,1]>0
        return ret
    u=bad(m['tree'][0]);t=bad(m['choice'][0])
    b=int(sum(u&~t));c=int(sum(t&~u))
    stats=dict(n=d.n,sellers=int(d.ng),available=int(d.gold.sum()),feasible=int(d.any.sum()),
        unaligned=int(sum(v[0][:,-1]==0)),choices=selections,conformal_v2=conformal,
        only_tree_error=b,only_choice_error=c,paired_page_p=binomtest(b,b+c).pvalue if b+c else 1.,
        bootstrap=B,estimates=scores(d,m,B))
    dump(out/(engine+'-cv.json'),stats)
    return d,m

def run(root,out,B=2000):
    private(root);out.mkdir(parents=True,exist_ok=True)
    results={}
    for key in ('ocr','paddle'):
        if (out/(key+'-cv.json')).exists() and (root/(key+'-v3.npz')).exists():
            with np.load(root/(key+'-v3.npz')) as z:results[key]=(dataset(root,key),{k:z[k] for k in z.files if k!='gold'})
        else:results[key]=run_engine(root,out,key,B)
    d,a=results['paddle'];t,b=results['ocr']
    with (root/'scores-v3.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['engine','page_index','repeat','method','score','error','available'])
        for engine,(ds,methods) in results.items():
            for name,values in methods.items():
                for j,x in enumerate(values):
                    for i,(s,e) in enumerate(x):
                        writer.writerow([engine,i+1,j+1,name,float(s) if np.isfinite(s) else '',int(e) if np.isfinite(s) else '',int(ds.gold[i])])
    header=engines(d,t,a['choice'],b['choice'],B)
    header['gained']=int(sum(d.gold&~t.gold));header['lost']=int(sum(~d.gold&t.gold))
    delta=d.gold.astype(int)-t.gold.astype(int)
    from areas3 import seller_draws
    diff=[w@delta/w.sum() for w in seller_draws(d,B)]
    header['change']=[diff[0],*np.quantile(diff[1:],[.025,.975])]
    dump(out/'engine-contrast.json',header)
    print('Done',header['change'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
