"""Blind image-only prediction stage followed by a separate reference join."""
import os,sys,json,hashlib,re,unicodedata,io,time
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
from inputs3 import digest,private,fetch
from native2 import lines
from amounts2 import amount,candidates

def pp_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,max_side_len=4096,det_limit_side_len=1536,det_limit_type="max",use_cls=False)
def get_words(im,pp,api=None):
    def norm(records):
        return lines([(1000*x/im.width,1000*y/im.height,1000*w/im.width,1000*h/im.height,t,p)
                      for x,y,w,h,t,p in records])
    output={}
    try:
        rs=pp(np.asarray(im)[:,:,::-1].copy(),use_cls=False)[0] or []
        rows=[]
        for box,text,prob in rs:
            b=np.array(box)
            rows.append((*b.min(axis=0),*np.ptp(b,axis=0),text,prob))
        output['paddle']=norm(rows)
    except (RuntimeError,ValueError) as e:
        output.update(paddle=[],paddle_failure=type(e).__name__)
    if api:
        try:
            api.ClearAdaptiveClassifier()
            api.SetImage(im.convert('L'))
            rows=[]
            for line in api.GetTSVText(0).splitlines():
                v=line.split('\t',11)
                if len(v)==12 and v[0]=='5':rows.append((*map(int,v[6:10]),v[-1],float(v[10])/100))
            output["tess"]=norm(rows)
        except (RuntimeError,ValueError) as e:
            output.update(tess=[],tess_failure=type(e).__name__)
    return output

def files(root,name):
    import pyarrow.parquet as pq
    return pq.ParquetFile(fetch(root,name))
def predict(root,name):
    import tesserocr as t
    file=files(root,name)
    n=file.metadata.num_rows
    if name=='cord' and n!=100:raise ValueError("Unexpected CORD release")
    directory=private(root/('blind-'+name))
    seal=directory/'seal.json'
    if seal.exists():
        verify(directory,n)
        return
    pp=pp_engine()
    api=t.PyTessBaseAPI(path=str(root.resolve()),lang='eng',psm=t.PSM.SINGLE_BLOCK) if name=='cord' else None
    saved=[]
    for j,batch in enumerate(file.iter_batches(batch_size=1,columns=['image'],use_threads=False)):
        p=directory/f'{j:04}.json'
        if not p.exists():
            raw=batch.column(0)[0].as_py()['bytes']
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
            record=get_words(im,pp,api)
            for key in ('paddle','tess'):
                if key in record:record[key+'_list']=candidates(record[key])[0]
            tmp=p.with_suffix('.tmp')
            tmp.write_text(json.dumps(record,sort_keys=True,allow_nan=False))
            tmp.replace(p)
        saved.append(digest(p))
        print(name,j+1,'of',n,flush=True)
    if len(saved)!=n:raise ValueError('Incomplete OCR')
    seal.write_text(json.dumps(saved))
    print('sealed',digest(seal),flush=True)
def verify(directory,n):
    a=json.loads((directory/'seal.json').read_text())
    if len(a)!=n or any(digest(directory/f'{j:04}.json')!=s for j,s in enumerate(a)):
        raise ValueError('Invalid seal')

def unwrap(v):
    if isinstance(v,list):
        if len(v)>1:return None,'multiple'
        if not v:return None,'missing'
        v=v[0]
    return v,None
def cord_target(v):
    v=json.loads(v)['gt_parse']
    for key in ('total','total_price'):
        v,err=unwrap(v.get(key) if isinstance(v,dict) else None)
        if err:return None,err
        if v is None:return None,'missing'
    s=re.sub(r'^rp\.?\s*','',unicodedata.normalize('NFKC',str(v)).strip(),flags=re.I)
    y=amount(s)
    return y,'unparseable' if y is None else 'ok'
def join(root,name):
    f=files(root,name)
    directory=root/('blind-'+name)
    verify(directory,f.metadata.num_rows)
    c='ground_truth' if name=='cord' else 'fields'
    for j,batch in enumerate(f.iter_batches(batch_size=1,columns=[c],use_threads=False)):
        v=batch.column(0)[0].as_py()
        if name=='cord':
            y,why=cord_target(v)
            g=None
        else:
            s=unicodedata.normalize('NFKC',str(v['total_amount']['value'] or '')).strip().strip('¥￥円 ')
            y=amount(s)
            why='unparseable' if y is None else 'ok'
            g=re.sub(r'\s+','',unicodedata.normalize('NFKC',str(v['store_name']['value'] or '')).casefold())
        yield j,y,why,g,json.loads((directory/f'{j:04}.json').read_text())
def report(root,name,out):
    from collections import Counter
    from scipy.stats import binomtest
    out.mkdir(exist_ok=True,parents=True)
    flags=[];reasons=Counter();fails=Counter()
    for j,y,why,_,z in join(root,name):
        reasons[why]+=1
        for k in z:
            if k.endswith('_failure'):fails[k]+=1
        if y is not None:flags.append([int(y in z[s+'_list']) for s in (['paddle','tess'] if name=='cord' else ['paddle'])])
    a=np.asarray(flags);n=len(a)
    if not n:raise ValueError('No evaluable targets')
    r={'source':sum(reasons.values()),'eligible':n,'labels':dict(reasons),'exceptions':dict(fails),'paddle':int(a[:,0].sum()),
       'prediction_seal':digest(root/('blind-'+name)/'seal.json')}
    if name=='cord':
        d=a[:,0]-a[:,1];u=int(sum(d>0));v=int(sum(d<0))
        rng=np.random.default_rng(10431)
        r.update(tess=int(a[:,1].sum()),gained=u,lost=v,delta=float(d.mean()),all_delta=float(d.sum()/100),
             interval=np.quantile(rng.choice(d,(10000,n)).mean(1),[.025,.975]).tolist(),
             p=binomtest(u,u+v).pvalue if u+v else 1.,
             decision='inconclusive' if n<80 else 'met' if 10*(u-v)>=n else 'not_met')
    (out/(name+'.json')).write_text(json.dumps(r,indent=2)+'\n')
    print(r)
if __name__=='__main__':
    root=private(Path(sys.argv[1]));name=sys.argv[2]
    predict(root,name)
    if len(sys.argv)>3:report(root,name,Path(sys.argv[3]))
