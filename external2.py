"""SROIE English-language external test. Do not use the receipt-trained checkpoint here."""
import sys,re,io,json,zipfile,os
os.environ['OMP_THREAD_LIMIT']='1'
from pathlib import Path
from PIL import Image,ImageOps
from amounts2 import amount, check
from audit2 import summarize
from cohort import truth
from native2 import lines
import tesserocr as t

def run(root,out):
    api=t.PyTessBaseAPI(path=str(root.resolve()),lang="eng",psm=t.PSM.SINGLE_BLOCK)
    cache=root/'english-transfer'
    cache.mkdir(exist_ok=True)
    gt=[];ocr=[];excluded=0
    with zipfile.ZipFile(root/"sroie.zip") as z:
        items=sorted(n for n in z.namelist() if '/data/key/' in n and n.endswith('.json'))
        assert len(items)==626
        for j,n in enumerate(items):
            a=json.loads(z.read(n).decode("utf-8-sig"))
            y=amount(str(a['total']).strip())
            if y is None:
                excluded+=1
                continue
            file=cache/(Path(n).stem+'.json')
            if not file.exists():
                im=ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(n.replace('/key/','/img/').replace('.json','.jpg'))))).convert("L")
                api.ClearAdaptiveClassifier()
                api.SetImage(im)
                rows=[]
                for row in api.GetTSVText(0).splitlines():
                    f=row.split('\t',11)
                    if len(f)==12 and f[0]=='5':rows.append((*map(int,f[6:10]),f[-1],float(f[10])/100))
                boxes=[]
                for line in z.read(n.replace('/key/','/box/').replace('.json','.csv')).decode('utf-8-sig',errors='replace').splitlines():
                    f=line.split(',',8)
                    if len(f)<9:continue
                    try:x=list(map(float,f[:8]))
                    except ValueError:continue
                    boxes.append((min(x[::2]),min(x[1::2]),max(x[::2])-min(x[::2]),max(x[1::2])-min(x[1::2]),f[-1],1.0))
                def normalize(r):
                    return lines([(1000*x/im.width,1000*y/im.height,1000*w/im.width,1000*h/im.height,t,p) for x,y,w,h,t,p in r])
                ws=normalize(rows)
                file.write_text(json.dumps([check(ws,y),check(normalize(boxes),y),ws,y]))
            a,b,_,_=json.loads(file.read_text())
            ocr.append(a);gt.append(b)
            if j%25==0:print(j,len(ocr),flush=True)
    out.write_text(json.dumps(dict(source=626,excluded=excluded,english_ocr=summarize(ocr),transcribed_boxes=summarize(gt)),indent=2)+'\n')
if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
