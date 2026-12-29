"""In-domain transfer, seller calibration, group check and field diagnostics."""
from pathlib import Path
from collections import Counter
import math,sys,re,json,unicodedata
import numpy as np
import pyarrow.parquet as pq
from inputs3 import private
from tests5 import evaluate,GOALS,ceiling
from native2 import lines
from japan5 import source
from transfer4 import cordwords
from corpus4 import shard
from sroie4 import join
from external3 import cord_target,unwrap,files
from cv2study import Data
from amounts2 import amount,candidates
from study3 import dump,dataset,read_vectors,head
from areas3 import one,LABELS,seller_draws
from intervals5 import hull

def norm(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(s or '')).casefold())
def polygons(ps):
    raw=[]
    for p in ps:
        xyz=np.array(p['polygon'])
        if not len(xyz):continue
        x,y=xyz.min(0);w,h=np.ptp(xyz,axis=0)
        text=unicodedata.normalize('NFKC',p['text'])
        text=re.sub(r'小計|消費税|税額',' subtotal ',text)
        text=re.sub(r'お買上げ?合計|ご請求額|総合計|合計|お支払額',' total ',text)
        text=re.sub(r'お預り|現金',' dinheiro ',text)
        text=re.sub(r'お釣り?|釣銭',' troco ',text)
        text=re.sub(r'([0-9]+(?:[.,][0-9]+)*)',r' \1 ',text)
        raw.append((x,y,w,h,text))
    if not raw:return []
    l=min(r[0] for r in raw);t=min(r[1] for r in raw)
    W=max(1,max(x+w for x,y,w,h,_ in raw)-l)
    H=max(1,max(y+h for x,y,w,h,_ in raw)-t)
    return lines([((x-l)*1000/W,(y-t)*1000/H,w*1000/W,h*1000/H,v,1.) for x,y,w,h,v in raw])

def japan(root):
    seen=set();tr=set();rows={};reasons=Counter()
    for j in range(8):
        f=pq.ParquetFile(source(root,j))
        for b in f.iter_batches(batch_size=16,columns=['image_id','fields','polygons'],use_threads=False):
            for v in b.to_pylist():
                key=str(v['image_id'])
                if key in seen:reasons['duplicate']+=1;continue
                seen.add(key)
                g=norm(v['fields']['store_name']['value'])
                y=amount(unicodedata.normalize('NFKC',str(v['fields']['total_amount']['value'] or '')).strip().strip('¥￥円 '))
                if not g or y is None:reasons['ineligible']+=1;continue
                if j==0:tr.add(g)
                elif g in tr:reasons['known_store']+=1;continue
                rows[key]=('train' if j==0 else 'eval',g,y,polygons(v['polygons']))
        print('shard',j,len(rows),flush=True)
    return Data(None,rows),dict(reasons)

def english(root):
    rows={};seen=set();exc=Counter()
    for split in ['train','test']:
        for j,image,ws,y,company in join(root,split):
            g=norm(company)
            if image in seen:exc['duplicate']+=1;continue
            seen.add(image)
            if y is None or not g:exc['ineligible']+=1;continue
            rows[image]=('pool',g,y,ws)
    return Data(None,rows),dict(exc)
def signature(ws):
    # Coarse deterministic layout bins. No reference amount or category as input.
    if not ws:return 'empty'
    return str((min(15,len(set(x[3] for x in ws))//3),
        int(min(b[0] for _,b,_,_ in ws)//100),
        int(max(b[2] for _,b,_,_ in ws)//100),
        min(8,sum(b[1]<250 for _,b,_,_ in ws)//4)))
def cord(root):
    rows={};multi={};test={};n=0
    for part in [0,1,2,3,4,-1]:
        f=files(root,'cord') if part==-1 else pq.ParquetFile(shard(root,part))
        j=-1
        for b in f.iter_batches(batch_size=10,columns=['ground_truth'],use_threads=False):
            for raw in b.column(0).to_pylist():
                j+=1;n+=1
                y,_=cord_target(raw)
                if y is None:continue
                v=json.loads(raw);ws=cordwords(v)
                key=f'{part+1}-{j:04}'
                rows[key]=('pool',signature(ws),y,ws)
                sub,_=unwrap(v['gt_parse'].get('sub_total'))
                def parse(k):
                    a,_=unwrap(sub.get(k) if isinstance(sub,dict) else None)
                    return amount(re.sub(r'^rp\.?\s*','',unicodedata.normalize('NFKC',str(a or '')).strip(),flags=re.I))
                fields=[y,parse('subtotal_price'),parse('tax_price')]
                if None not in fields:multi[key]=fields
                if part==-1:
                    o=json.loads((root/'blind-cord'/f'{j:04}.json').read_text())['paddle']
                    test[key]=('test',signature(ws),y,o)
    return Data(None,rows),{'ineligible':n-len(rows)},multi,Data(None,test)
def summary(d,a,mask):
    g=d.gold[mask];n=len(g)
    return dict(n=n,available=int(g.sum()),feasible=int(np.isfinite(a[mask,0]).sum()),
        half_errors=int(a[mask][np.argsort(-a[mask,0],kind='stable')[:n//2],1].sum()),
        areas=dict(zip(LABELS,one(g,[a[mask]],np.ones(n,int)).tolist())))
def split_fit(d,name):
    if name in ('Japan','Portugal'):
        tr=np.array([d.rows[i][0]=='train' for i in d.ids])
        rng=np.random.default_rng(50173 if name=='Japan' else 41207)
        order=rng.permutation(len(np.unique(d.g[~tr])))
        nc=65*len(order)//100 if name=='Japan' else 4*len(order)//5
    else:
        rng=np.random.default_rng(50174)
        ids=rng.permutation(d.ng)
        tr=np.isin(d.g,ids[:int(.4*d.ng)])
        order=rng.permutation(len(np.unique(d.g[~tr])))
        nc=65*len(order)//100
    assert not set(d.g[tr])&set(d.g[~tr])
    cal,check=order[:nc],order[nc:]
    return tr,cal,check
def analyze(d,name,exclude):
    tr,cal,check=split_fit(d,name)
    p,_=d.fit(tr.astype(float),False)
    pred=d.take(p)
    def run(a):
        return evaluate(d.g[~tr],a[~tr,0],a[~tr,1],d.gold[~tr],cal,check)
    res=run(pred)
    res.update(n=d.n,groups=int(d.ng),train=int(tr.sum()),exclude=exclude,
        trained_groups=len(np.unique(d.g[tr])),pooled=summary(d,pred,~tr))
    if name=='Japan':
        m=res['targets']['0.1']['methods']['adaptive']
        res['met']=bool(m['cut'] is not None and m['coverage']>=.30 and m['risk'] is not None and m['risk']<=.10)
    return res,p,pred,run
def shortlist(d,p,idx):
    # Shortlist membership and workload floors with the same acceptance order.
    pred=d.take(p)
    order=idx[np.argsort(-pred[idx,0],kind='stable')]
    k=np.isfinite(pred[idx,0]).sum()
    result={}
    for m in [1,2,3,5]:
        hit=[]
        for j in order:
            ix=np.arange(d.starts[j],d.starts[j+1])
            ranked=ix[np.argsort(-p[ix],kind='stable')[:m]]
            hit.append(int(d.Y[ranked].sum()))
        g=sum(hit);h=len(idx)//2
        result[m]=dict(hits=g,half_missed=h-sum(hit[:h]),floor_half=max(0,h-g),floor_end=int(k)-g)
    return result
def fields(d,multi,ids):
    loss=[];err=[];exact=[]
    for j in ids:
        i=d.ids[j]
        if i not in multi:continue
        v=d.examples[j][0]
        if not v:continue
        # A fixed deployment-free illustration: the largest listed amount for each slot.
        gold=multi[i]
        loss.append(sum(y not in v for y in gold))
        err.append(sum(y!=max(v) for y in gold))
        exact.append(len(v))
    m=np.array(loss)
    if not len(m):raise ValueError('No complete triples')
    r={'n':len(loss),'missing_hist':np.bincount(m,minlength=4).tolist(),'budgets':{}}
    for pct in [50,80,100]:
        k=len(m)*pct//100
        chosen=np.argsort(exact,kind='stable')[:k]
        # Derive the bound from the histogram, independently construct an attaining subset.
        floor=sum(max(k-int((m<=u).sum()),0) for u in range(3))
        assert floor==sum(sorted(loss)[:k])
        r['budgets'][pct]=dict(documents=k,oracle_unreachable=floor,selected_unreachable=int(m[chosen].sum()),
            chosen_errors=int(np.array(err)[chosen].sum()),exact_floor=max(0,k-int((m==0).sum())))
    return r
def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    result={}
    for name,loader in [('Japan',japan),('SROIE',english),('CORD',cord),('Portugal',lambda r:(dataset(r,'paddle'),{}))]:
        d,exclude,*other=loader(root)
        r,p,a,compare=analyze(d,name,exclude)
        tr,cal,check=split_fit(d,name)
        idx=np.flatnonzero(~tr)
        r['shortlist']=shortlist(d,p,idx)
        if name=='CORD':
            multi,ocr=other
            r['three_fields']={'transcribed':fields(d,multi,idx),'test_ocr':fields(ocr,multi,range(ocr.n))}
        if name=='Portugal':
            compare_networks(root,out,d,tr,compare,a)
        print(name,r['n'],r['groups'],r['targets']['0.1']['methods']['adaptive'],flush=True)
        result[name]=r
        dump(out/'domains.json',result)
def compare_networks(root,out,d,tr,compare,a):
    folder=root/'layout5'
    info=json.loads((folder/'info.json').read_text())
    pred=np.zeros(len(d.map))
    for j in np.flatnonzero(~tr):
        pred[d.starts[j]:d.starts[j+1]]=json.loads((folder/(d.ids[j]+'.json')).read_text())
    vec,frozen=read_vectors(root,'paddle',d)
    adapted=head(d,vec,tr,50313,.0007)
    mets={}
    for k,v in [('choice',a),('frozen',frozen),('head',adapted),('full',d.take(pred))]:
        mets[k]=dict(ranking=summary(d,v,~tr),calibration=compare(v))
    dump(out/'networks.json',dict(info=info,models=mets))
def empirical(root,out):
    d=dataset(root,'paddle')
    with np.load(root/'paddle-v4.npz') as f:a=f['choice']
    theta=lambda w:one(d.gold,a,w)
    point=theta(np.ones(d.n,int))
    jacks=np.stack([theta((d.g!=i).astype(int)) for i in range(d.ng)])
    se=jacks.std(axis=0)*np.sqrt(d.ng-1)
    boot=np.stack([theta(w) for w in seller_draws(d,2000)][1:])
    lo,hi=hull(point,se,boot,d.ng)
    dump(out/'band.json',{k:[x,y,z] for k,x,y,z in zip(LABELS,point,lo,hi)})
if __name__=='__main__':
    root=private(Path(sys.argv[1]));out=Path(sys.argv[2])
    main(root,out);empirical(root,out)
