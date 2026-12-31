"""Refit nested grouped choice and tree models on existing image OCR. No identifiers exported."""
import sys
from pathlib import Path
import numpy as np
from inputs3 import private
from study3 import dataset, inner, objective
from models4 import PEN, LEAVES
from domains5 import english
import jp6

STREAMS = ('portugal','sroie','japan','contrast')

def corpus(root,name):
    if name=='sroie':
        d,exc=english(root)
        if exc!={'duplicate':15,'ineligible':1}:raise ValueError('SROIE source changed')
    elif name=='japan':
        d=jp6.dataset(root,'jp7')
        if np.any(d.X[:,6:12]):raise ValueError('Expected cue-free model')
    elif name in ('portugal','contrast'):
        d=dataset(root,'paddle' if name=='portugal' else 'ocr')
    else:raise KeyError(name)
    return d

def alternatives(d,p):
    """Rank only within page. Return the posterior mass and hit flags for distinct ranks."""
    ix=np.lexsort((-p,d.map))
    group=d.map[ix]
    rank=np.arange(len(ix))-d.starts[group]
    def sums(x):return np.bincount(group,x,minlength=d.n)
    return sums(p[ix]*((rank==1)|(rank==2))),sums(d.Y[ix]*(rank<3)).astype(bool)

def fit(d):
    choice=np.zeros((2,d.n,2))
    tree=choice.copy()
    m=np.zeros((2,d.n));top=np.zeros_like(m,dtype=bool)
    settings=[]
    for rep,part in enumerate(d.folds):
        for f in range(5):
            test=part==f
            if np.intersect1d(d.g[test],d.g[~test]).size:raise ValueError('Outer leakage')
            losses=np.zeros((2,len(PEN)))
            for train,val in inner(d,~test,31200+10*rep+f):
                if np.intersect1d(d.g[train],d.g[val]).size:raise ValueError('Inner leakage')
                for j,(pen,leaves) in enumerate(zip(PEN,LEAVES)):
                    p,_,t=d.fit(train.astype(int),True,pen,leaves)
                    for a,pred in enumerate((p,t)):
                        losses[a,j]+=objective(d.take(pred),val.astype(int))
            i,j=losses.argmin(1)
            settings.append([int(i),int(j)])
            p,_,t=d.fit((~test).astype(int),True,PEN[i],LEAVES[j])
            choice[rep,test]=d.take(p)[test]
            tree[rep,test]=d.take(t)[test]
            alt,ok=alternatives(d,p)
            m[rep,test]=alt[test];top[rep,test]=ok[test]
            print('outer',rep+1,f+1,flush=True)
    assert not np.any(top&~d.gold)
    assert not np.any((choice[:,:,1]==0)&~top)
    assert np.all(m+choice[:,:,0]<=1+1e-10)
    return dict(choice=choice,tree=tree,mass=m,top=top,g=d.g,gold=d.gold,settings=np.array(settings))

def run(root,name):
    d=corpus(root,name)
    print(name,d.n,d.ng,flush=True)
    v=fit(d)
    if name in ('portugal','contrast'):
        path=root/('paddle-v4.npz' if name=='portugal' else 'ocr-v4.npz')
        with np.load(path,allow_pickle=False) as old:
            for key in ('choice','tree'):
                np.testing.assert_allclose(v[key],old[key],atol=1e-9)
            np.testing.assert_array_equal(v['top'],old['top3'])
    np.savez(private(root/'private9')/(name+'.npz'),**v)
    print('complete',name,flush=True)

if __name__=='__main__':
    for stream in sys.argv[2:] or STREAMS:
        run(private(Path(sys.argv[1])),stream)
