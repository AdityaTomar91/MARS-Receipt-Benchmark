"""Evaluate every CORD split on transcribed word boxes and the complete SROIE release on local OCR."""
from pathlib import Path
import sys,json,unicodedata,re
import numpy as np
from collections import defaultdict
from inputs3 import private
from sroie4 import join
from corpus4 import shard
from external3 import files,cord_target
from native2 import lines
from v2data import words,cohort
from study3 import dump
from cv2study import Data
from areas3 import one,LABELS
from amounts2 import candidates

def train(root):
    return {i:(s,g,y,words(root,i,'paddle')) for i,(s,g,y) in cohort(root).items() if s=='train'}
def evalset(tr,data):
    d=Data(None,{**tr,**data})
    mask=np.array([i in tr for i in d.ids])
    p,_=d.fit(mask.astype(float),False)
    idx=~mask
    pred=d.take(p)[idx]
    n=len(pred)
    k=int(d.any[idx].sum())
    r=dict(n=n,available=int(d.gold[idx].sum()),feasible=k)
    if k>=n//2:r['estimates']=dict(zip(LABELS,one(d.gold[idx],[pred],np.ones(n,int)).tolist()))
    return r
def english(root,out):
    all_data={}
    r={};ids={};tr=train(root);test_images={}
    for split in ['test','train']:
        ds={};ids[split]=set()
        for j,image,ws,y,company in join(root,split):
            ids[split].add(image)
            if y is None:continue
            k='en-'+split+f'{j:05}'
            if split=='test':test_images[k]=image
            ds[k]=('ext','en-'+str(company),y,ws)
        r[split]=evalset(tr,ds)
        all_data.update(ds)
        print(split,len(ds),flush=True)
    r['all']=evalset(tr,all_data)
    r['identical_images']=len(ids['train']&ids['test'])
    # Post hoc sensitivity only. Preserve the original split and its full ranking above.
    unique={k:all_data[k] for k,image in test_images.items() if image not in ids['train']}
    r['test_excluding_overlap']=evalset(tr,unique)
    dump(out/'sroie.json',r)

def cordwords(v):
    meta=v['meta']['image_size']
    W,H=meta['width'],meta['height']
    rows=[]
    for line in v['valid_line']:
        for word in line['words']:
            q=word['quad']
            x=[q['x'+str(i)]*1000/W for i in range(1,5)]
            y=[q['y'+str(i)]*1000/H for i in range(1,5)]
            rows.append((min(x),min(y),max(x)-min(x),max(y)-min(y),word['text'],1.))
    return lines(rows)
def cord(root,out):
    import pyarrow.parquet as pq
    tr=train(root)
    all_data={};r={}
    for split,paths in [('train',list(range(4))),('validation',[4]),('test',[-1])]:
        ds={}
        count=0
        for j in paths:
            file=files(root,'cord') if j<0 else pq.ParquetFile(shard(root,j))
            for batch in file.iter_batches(batch_size=8,columns=['ground_truth'],use_threads=False):
                for item in batch.column(0).to_pylist():
                    count+=1
                    y,why=cord_target(item)
                    if y is None:continue
                    k='cord-'+split+f'{count:05}'
                    ds[k]=('ext',k,y,cordwords(json.loads(item)))
        r[split]={**evalset(tr,ds),'source':count}
        all_data.update(ds)
        print(split,count,len(ds),flush=True)
    r['all']=evalset(tr,all_data)
    dump(out/'cord-transcribed.json',r)
if __name__=='__main__':
    for k in sys.argv[3:] or ['english','cord']:
        {'english':english,'cord':cord}[k](private(Path(sys.argv[1])),Path(sys.argv[2]))
