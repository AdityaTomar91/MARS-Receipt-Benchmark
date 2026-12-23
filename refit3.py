"""Separate prespecified refit sensitivity. Repartition whole sellers on each paired draw."""
import json,sys
from pathlib import Path
import numpy as np
from cv2study import cross
from study3 import dataset,nested,dump
from v2data import folds
from areas3 import one,summarize
from inputs3 import private

def run(root,out,B=1000,shard=0,parts=1,retune=False):
    if B<1000:raise ValueError('At least 1000 draws')
    private(root)
    path=private(root/('nested-refits' if retune else 'fixed-refits'))
    d=dataset(root,'paddle')
    def evaluate(part,w,seed):
        if retune:m,_=nested(d,part,w,seed)
        else:m,_=cross(d,part,w)
        return one(d.gold,[m['tree']],w)-one(d.gold,[m['choice']],w)
    for j in range(shard,B,parts):
        target=path/(str(j)+'.json')
        if target.is_file():continue
        rng=np.random.default_rng(291000+j)
        w=rng.multinomial(d.ng,np.ones(d.ng)/d.ng)[d.g]
        stat=evaluate(folds(d.rows,46000+j),w,500000+j*10)
        tmp=target.with_suffix('.tmp')
        dump(tmp,stat.tolist());tmp.replace(target)
        if j%20<parts:print(j,'of',B,flush=True)
    if not all((path/(str(j)+'.json')).is_file() for j in range(B)):return
    draws=np.array([json.loads((path/(str(j)+'.json')).read_text()) for j in range(B)])
    obs=np.mean([evaluate(p,np.ones(d.n,int),31200+10*j) for j,p in enumerate(d.folds)],axis=0)
    out.mkdir(exist_ok=True,parents=True)
    dump(out/('refit-nested.json' if retune else 'refit.json'),dict(B=B,retuned=retune,engine='paddle',
        tree_minus_choice=summarize(obs,draws)))
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1000,
        int(sys.argv[4]) if len(sys.argv)>4 else 0,int(sys.argv[5]) if len(sys.argv)>5 else 1,'--retune' in sys.argv)
