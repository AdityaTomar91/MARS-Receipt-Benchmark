"""Run full-sized pages through multiple local engines. Never log page content."""
import os,sys,json,zipfile,time,re
from pathlib import Path
from v2data import pages,subset
import numpy as np
def lines(rows):
    # Sort within approximate baselines. Keep spaces as tokens to test amount joins.
    out=[]
    row=-1
    ref=-999
    for x,y,w,h,t,p in sorted(rows,key=lambda v:(v[1]+v[3]/2,v[0])):
        if not t.strip():continue
        if abs(y+h/2-ref)>max(h*.55,3):
            row+=1
            ref=y+h/2
        for m in re.finditer(r'\S+',t):
            l=x+w*m.start()/len(t);r=x+w*m.end()/len(t)
            out.append([m[0],[int(l),int(y),int(r),int(y+h)],float(p),row])
    return sorted(out,key=lambda a:(a[3],a[1][0]))
def run(root,engine,n=64):
    folder=root/engine
    folder.mkdir(exist_ok=True)
    if engine=='tessfull':
        import tesserocr as t
        api=t.PyTessBaseAPI(path=str(root.resolve()),lang="por",psm=t.PSM.SINGLE_BLOCK)
    if engine=='paddle':
        from rapidocr_onnxruntime import RapidOCR
        rec=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,max_side_len=4096,det_limit_side_len=1536,det_limit_type="max",use_cls=False)
    if engine=='easyocr2':
        import torch,easyocr
        torch.set_num_threads(1)
        for name in ('latin','craft'):
            with zipfile.ZipFile(root/(name+'.zip')) as z:
                for entry in z.namelist():
                    if entry.endswith('.pth') and Path(entry).name==entry:z.extract(entry,root)
        rec=easyocr.Reader(['pt','en'],gpu=False,user_network_directory=str(root.resolve()/"ocr_network"),model_storage_directory=str(root.resolve()),download_enabled=False,verbose=False,quantize=True)
    ids=[i for i in subset(root,n) if not (folder/(i+'.json')).exists()]
    for j,(i,im) in enumerate(pages(root,ids)):
        t0=time.perf_counter()
        if engine=='tessfull':
            api.ClearAdaptiveClassifier()
            api.SetImage(im.convert('L'))
            rows=[]
            for s in api.GetTSVText(0).splitlines():
                f=s.split('\t',11)
                if len(f)==12 and f[0]=='5':
                    rows.append((*map(int,f[6:10]),f[-1],float(f[10])/100))
        else:
            ar=np.asarray(im)
            if engine=='paddle':
                res=rec(ar[:,:,::-1].copy(),use_cls=False)[0] or []
            else:
                res=rec.readtext(ar,canvas_size=1600,mag_ratio=1.,batch_size=1,workers=0,paragraph=False)
            rows=[]
            for box,text,prob in res:
                b=np.array(box)
                rows.append((*b.min(axis=0),*np.ptp(b,axis=0),text,prob))
        ws=lines([(1000*x/im.width,1000*y/im.height,1000*w/im.width,1000*h/im.height,t,p) for x,y,w,h,t,p in rows])
        file=folder/(i+'.json')
        file.write_text(json.dumps(dict(words=ws,seconds=time.perf_counter()-t0)))
        print(j+1,len(ws),round(time.perf_counter()-t0,2),flush=True)
if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 64)
