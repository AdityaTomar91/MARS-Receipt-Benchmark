"""Extra local CORD engines. Save only box predictions to the private directory."""
import sys,io,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from external3 import files,get_words
from inputs3 import private,digest
from native2 import lines
def run(root,job):
    dest=private(root/('cord4-'+job))
    if job=='mobile':
        from modern3 import MODELS
        from rapidocr_onnxruntime import RapidOCR
        cache=root/'pp5'
        for k,h in MODELS.items():
            if digest(cache/k)!=h:raise ValueError('Model mismatch')
        det,rec,_=[str((cache/k).resolve()) for k in MODELS]
        engine=RapidOCR(det_model_path=det,rec_model_path=rec,rec_keys_path=str((cache/'dict.txt').resolve()),
           intra_op_num_threads=1,inter_op_num_threads=1,max_side_len=4096,det_limit_side_len=1536,det_limit_type='max',use_cls=False)
    if job=='easy':
        import torch,easyocr,zipfile
        torch.set_num_threads(1)
        for name in ('latin','craft'):
            with zipfile.ZipFile(root/(name+'.zip')) as z:
                for f in z.namelist():
                    if f.endswith('.pth') and Path(f).name==f and not (root/f).exists():z.extract(f,root)
        engine=easyocr.Reader(['id','en'],gpu=False,user_network_directory=str(root.resolve()/'ocr_network'),model_storage_directory=str(root.resolve()),download_enabled=False,verbose=False,quantize=True)
    if job=='tess':
        import tesserocr as t,cv2
        cv2.setNumThreads(1)
        engines={k:t.PyTessBaseAPI(path=str(root.resolve()),lang='eng',psm=v) for k,v in [('auto',3),('sparse',11),('up',6),('otsu',6)]}
    for j,b in enumerate(files(root,'cord').iter_batches(batch_size=1,columns=['image'],use_threads=False)):
        f=dest/f'{j:04}.json'
        if f.exists():continue
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(b.column(0)[0].as_py()['bytes']))).convert('RGB')
        def norm(a,z):
            return lines([(1000*x/z.width,1000*y/z.height,1000*w/z.width,1000*h/z.height,s,p) for x,y,w,h,s,p in a])
        if job=='mobile':
            out={'mobile':get_words(im,engine)['paddle']}
        if job=='tess':
            g=im.convert('L')
            up=g.resize((round(g.width*1.5),round(g.height*1.5)),Image.Resampling.LANCZOS)
            bw=Image.fromarray(cv2.threshold(np.asarray(up),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1])
            out={}
            for k,api in engines.items():
                z={'up':up,'otsu':bw}.get(k,g)
                api.ClearAdaptiveClassifier()
                api.SetImage(z)
                rows=[]
                for line in api.GetTSVText(0).splitlines():
                    v=line.split('\t',11)
                    if len(v)==12 and v[0]=='5':rows.append((*map(int,v[6:10]),v[-1],float(v[10])/100))
                out[k]=norm(rows,z)
        if job=='easy':
            rows=[]
            for box,s,p in engine.readtext(np.asarray(im),canvas_size=1600,mag_ratio=1.,batch_size=1,workers=0,paragraph=False):
                a=np.array(box)
                rows.append((*a.min(0),*np.ptp(a,axis=0),s,p))
            out={'easy':norm(rows,im)}
        tmp=f.with_suffix('.part')
        tmp.write_text(json.dumps(out))
        tmp.replace(f)
        print(job,j+1,flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])),sys.argv[2])
