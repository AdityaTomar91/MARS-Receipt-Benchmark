"""Fixed-parameter seller bootstrap, paired draws and fresh group partitions. Reuses the v3 tree control."""
import numpy as np,sys,json
from pathlib import Path
from inputs3 import private
from study3 import dump,dataset
from v2data import folds
from models4 import design,lexicon
from areas3 import one,summarize
def run(root,out,shard=0,total=1):
    path=private(root/'refits4')
    pp,t=[dataset(root,k) for k in ['paddle','ocr']]
    if pp.ids!=t.ids or not np.array_equal(pp.g,t.g):raise ValueError('Pages differ')
    orig=pp.X
    zero=orig.copy();zero[:,6:12]=0
    lex=lexicon(root,pp,'paddle')
    def estimate(part,w):
        ans=np.zeros((4,pp.n,2))
        for f in range(5):
            mask=part==f
            tr=w*(~mask)
            for j,x in enumerate([orig,zero,design(pp,lex,tr),t.X]):
                d=pp if j!=3 else t
                d.X=x
                p,_=d.fit(tr,False)
                ans[j,mask]=d.take(p)[mask]
        pp.X=orig
        base=one(pp.gold,[ans[0]],w)
        h=int(min(w@pp.any,w@t.any))
        return np.array([base,one(pp.gold,[ans[1]],w)-base,one(pp.gold,[ans[2]],w)-base,
            one(pp.gold,[ans[0]],w,h)-one(t.gold,[ans[3]],w,h)])
    for j in range(shard,1000,total):
        file=path/(str(j)+'.json')
        if file.is_file():continue
        rng=np.random.default_rng(291000+j)
        w=rng.multinomial(pp.ng,np.ones(pp.ng)/pp.ng)[pp.g]
        tmp=file.with_suffix('.tmp')
        dump(tmp,estimate(folds(pp.rows,46000+j),w).tolist());tmp.replace(file)
        if j%25<total:print(j,flush=True)
    if len(list(path.glob('*.json')))!=1000:return
    a=np.stack([np.array(json.loads((path/f'{j}.json').read_text())) for j in range(1000)])
    obs=np.mean([estimate(s,np.ones(pp.n,int)) for s in pp.folds],axis=0)
    r={k:summarize(obs[i],a[:,i,:]) for i,k in enumerate(['choice','stripped_minus_choice','lex_minus_choice','pp_minus_tess'])}
    r['B']=1000
    dump(out/'refits.json',r)
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]),*map(int,sys.argv[3:]))
