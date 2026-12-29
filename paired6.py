"""Exploratory transcript sensitivity after image OCR. Never use transcripts to correct OCR."""
import re,sys,unicodedata
from pathlib import Path
import numpy as np
from inputs3 import private
from study3 import dump
from tests5 import evaluate
from native2 import lines

def numeric(polygons):
    raw=[]
    for item in polygons:
        points=np.asarray(item['polygon'])
        if not len(points):continue
        x,y=points.min(0);w,h=np.ptp(points,axis=0)
        s=unicodedata.normalize('NFKC',item['text'])
        raw.append((x,y,w,h,re.sub(r'([0-9]+(?:[.,][0-9]+)*)',r' \1 ',s)))
    if not raw:return []
    l=min(r[0] for r in raw);t=min(r[1] for r in raw)
    W=max(1,max(x+w for x,y,w,h,v in raw)-l)
    H=max(1,max(y+h for x,y,w,h,v in raw)-t)
    return lines([((x-l)*1000/W,(y-t)*1000/H,w*1000/W,h*1000/H,v,1.) for x,y,w,h,v in raw])

def run(root,out):
    import domains5
    from jp6 import dataset
    image=dataset(root)
    original=domains5.polygons
    try:
        domains5.polygons=numeric
        text,excluded=domains5.japan(root)
    finally:domains5.polygons=original
    assert image.ids==text.ids and image.rows==text.rows
    text.X[:,6:12]=0
    train=np.array([text.rows[i][0]=='train' for i in text.ids])
    groups=text.g[~train]
    perm=np.random.default_rng(50173).permutation(len(np.unique(groups)))
    n=65*len(perm)//100
    def pred(d):return d.take(d.fit(train.astype(float),False)[0])[~train]
    x=pred(image);y=pred(text)
    with np.load(root/'japan6.npz') as cached:
        assert np.array_equal(x,cached['prediction']) and np.array_equal(groups,cached['g'])
    summary=evaluate(groups,y[:,0],y[:,1],text.gold[~train],perm[:n],perm[n:])
    def discordance(a,b):
        return dict(image_only=int(sum(a&~b)),transcript_only=int(sum(b&~a)),
                    both=int(sum(a&b)),neither=int(sum(~a&~b)))
    dump(out/'paired.json',dict(excluded=excluded,transcript=summary,
        candidate=discordance(image.gold[~train],text.gold[~train]),
        correct=discordance(x[:,1]==0,y[:,1]==0)))
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
