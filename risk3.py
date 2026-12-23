"""Fixed-sequence selective-risk tests. No use of CORD."""
from pathlib import Path
import json,sys,zipfile,re,unicodedata,hashlib
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
from v2data import cohort,words
from cv2study import Data
from study3 import dump
from external3 import join
CUTS=(.80,.70,.60,.50,.40,.30,.20,.10,0.)
def certify(scores,errors,alpha=.10,delta=.05):
    """One independent page per calibration seller, randomized before seeing scores."""
    chosen=None
    records=[]
    for t in CUTS:
        ix=scores>=t
        n=int(ix.sum());e=int(errors[ix].sum())
        p=binomtest(e,n,alpha,alternative='less').pvalue if n else 1.
        records.append(dict(cut=t,n=n,errors=e,p=p))
        if p>delta:break
        chosen=t
    return chosen,records

def evaluate(data,tag,training):
    groups=defaultdict(list)
    for i in sorted(data):
        g=data[i][1]
        if g:groups[g].append(i)
    rng=np.random.default_rng(34150)
    order=sorted(groups)
    rng.shuffle(order)
    caln=2*len(order)//3
    selected=[str(rng.choice(groups[g])) for g in order]
    sample={k:data[k] for k in selected}
    if set(training)&set(sample):raise ValueError('Training leakage')
    all_rows={**training,**sample}
    d=Data(None,all_rows)
    train=np.array([i in training for i in d.ids])
    test=np.array([d.ids.index(i) for i in selected])
    if set(d.g[train])&set(d.g[test]):raise ValueError('Seller overlap')
    p,_=d.fit(train.astype(float),False)
    a=d.take(p)[test]
    t,hist=certify(*a[:caln].T)
    testset=a[caln:]
    keep=(testset[:,0]>=t) if t is not None else np.zeros(len(testset),bool)
    return dict(documents=len(data),unidentified=sum(not row[1] for row in data.values()),
       units=len(groups),training_pages=len(training),calibration=caln,test=len(testset),
       history=hist,threshold=t,accepted=int(keep.sum()),errors=int(testset[keep,1].sum()))
def english(root):
    out={}
    with zipfile.ZipFile(root/'sroie.zip') as z:
        for n in sorted(z.namelist()):
            if '/data/key/' not in n or not n.endswith('.json'):continue
            p=root/'english-transfer'/(Path(n).stem+'.json')
            if not p.exists():continue
            orig=json.loads(z.read(n).decode('utf-8-sig'))
            g=re.sub(r'\s+','',unicodedata.normalize('NFKC',str(orig.get('company') or '')).casefold())
            _,_,ws,y=json.loads(p.read_text())
            out['en-'+p.stem]=('external',('en-'+g) if g else '',y,ws)
    if len(out)!=625:raise ValueError("Expected 625 English totals")
    return out
def run(root,out):
    rows=cohort(root)
    tr={i:('train',g,y,words(root,i,'paddle')) for i,(s,g,y) in rows.items() if s=='train'}
    te={i:('test',g,y,words(root,i,'paddle')) for i,(s,g,y) in rows.items() if s!='train'}
    jp={'jp-'+str(i):('external','jp-'+g if g else '',y,z['paddle']) for i,y,_,g,z in join(root,'japan') if y is not None}
    data={'portugal':te,'sroie':english(root),'japan':jp}
    result={k:evaluate(v,k,tr) for k,v in data.items()}
    dump(out/'ltt.json',result)
    for k,v in result.items():print(k,v['units'],v['threshold'],v['accepted'],v['errors'])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
