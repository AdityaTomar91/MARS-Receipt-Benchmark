"""Post-hoc diagnostic for the first Japanese shard only. Never imported by CORD."""
import json,re,unicodedata,sys
from pathlib import Path
import numpy as np
from amounts2 import amount
from external3 import join
from extras3 import draws,summary
from study3 import dump

def extended(words,base):
    simple=set(base)
    segments=set()
    for t,*_ in words:
        v=unicodedata.normalize('NFKC',t).strip()
        clean=re.sub(r'^[¥\\]\s*|\s*円$','',v)
        simple.add(amount(clean))
        # No reference information is used to set the span boundaries.
        for s in re.findall(r'(?<![0-9.,])[+-]?[0-9]+(?:[,.][0-9]+)*(?![0-9.,])',v):
            segments.add(amount(s))
    simple.discard(None)
    segments.discard(None)
    return simple,simple|segments

def run(root,out):
    rows=[];counts=[];groups=[]
    for j,y,why,g,z in join(root,'japan'):
        if y is None:continue
        base=set(z['paddle_list'])
        lists=[base,*extended(z['paddle'],base)]
        rows.append([int(y in listed) for listed in lists])
        counts.append(list(map(len,lists)))
        groups.append(g or ('unknown-'+str(j)))
    a=np.asarray(rows)
    z=np.array([w@a/w.sum() for w in draws(groups)])
    result=dict(n=len(a),groups=len(set(groups)),bootstrap=2000,diagnostic='post hoc')
    for i,k in enumerate(('base','currency','segments')):
        result[k]=dict(hits=int(a[:,i].sum()),recall=summary(z[:,i]),
            median_candidates=float(np.median(np.asarray(counts)[:,i])),change=summary(z[:,i]-z[:,0]))
    dump(out/'japan-parser.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
