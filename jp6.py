"""JaWildText image-only recognition. Labels are joined after checking all eight seals."""
import sys,re,io,json,unicodedata
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from inputs3 import digest,private
from japan5 import source
from native2 import lines

WEIGHTS={'jpn':'1f5de9236d2e85f5fdf4b3c500f2d4926f8d9449f28f5394472d9e8d83b91b4d',
         'eng':'7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2'}
def ensure(root):
    import requests
    for name,h in WEIGHTS.items():
        dest=root/(name+'.traineddata')
        if not dest.exists():
            r=requests.get('https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/'+dest.name,timeout=180)
            r.raise_for_status()
            tmp=dest.with_suffix('.part');tmp.write_bytes(r.content)
            if digest(tmp)!=h:raise ValueError('Bad traineddata')
            tmp.replace(dest)
        if digest(dest)!=h:raise ValueError('Traineddata changed')
def process(args):
    import pyarrow.parquet as pq
    import tesserocr as t
    from PIL import Image,ImageOps
    root,j=args
    folder=private(root/'jp6'/str(j))
    manifest=folder/'seal'
    api=t.PyTessBaseAPI(path=str(root.resolve()),lang='jpn+eng',psm=t.PSM.SINGLE_BLOCK)
    file=pq.ParquetFile(source(root,j))
    hashes=[]
    for i,b in enumerate(file.iter_batches(batch_size=1,columns=['image'],use_threads=False)):
        dest=folder/f'{i:04}.json'
        if not dest.exists():
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(b.column(0)[0].as_py()['bytes']))).convert('L')
            im.thumbnail((1250,1250),Image.Resampling.LANCZOS)
            api.ClearAdaptiveClassifier();api.SetImage(im)
            rows=[]
            for v in api.GetTSVText(0).splitlines():
                a=v.split('\t',11)
                if len(a)!=12 or a[0]!='5':continue
                x,y,w,h=map(int,a[6:10])
                text=unicodedata.normalize('NFKC',a[-1])
                text=re.sub(r'([0-9]+(?:[.,][0-9]+)*)',r' \1 ',text)
                rows.append((x*1000/im.width,y*1000/im.height,w*1000/im.width,h*1000/im.height,text,float(a[10])/100))
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(lines(rows)));tmp.replace(dest)
        hashes.append(digest(dest))
        if i%20==0:print('OCR',j,i+1,flush=True)
    if len(hashes)!=file.metadata.num_rows:raise ValueError('Shard changed')
    if manifest.exists() and hashes!=json.loads(manifest.read_text()):raise ValueError('Prediction changed')
    manifest.write_text(json.dumps(hashes))
    api.End()
    return len(hashes)
def dataset(root,cache_name='jp6'):
    import pyarrow.parquet as pq
    from cv2study import Data
    from amounts2 import amount
    from domains5 import norm
    rows={};seen=set();fit=set()
    paths=[root/cache_name/str(j) for j in range(8)]
    seals=[json.loads((folder/'seal').read_text()) for folder in paths]
    if sum(map(len,seals))!=1151:raise ValueError('Expected 1151 records')
    for j,folder in enumerate(paths):
        f=pq.ParquetFile(source(root,j))
        for i,b in enumerate(f.iter_batches(batch_size=1,columns=['image_id','fields'],use_threads=False)):
            dest=folder/f'{i:04}.json'
            if digest(dest)!=seals[j][i]:raise ValueError('OCR seal mismatch')
            v=b.to_pylist()[0];key=str(v['image_id'])
            if key in seen:continue
            seen.add(key)
            g=norm(v['fields']['store_name']['value'])
            y=amount(unicodedata.normalize('NFKC',str(v['fields']['total_amount']['value'] or '')).strip().strip('¥￥円 '))
            if not g or y is None:continue
            if j==0:fit.add(g)
            elif g in fit:continue
            rows[key]=('train' if j==0 else 'eval',g,y,json.loads(dest.read_text()))
    d=Data(None,rows)
    if d.n!=1133:raise ValueError('Reference cohort changed')
    d.X[:,6:12]=0
    return d
if __name__=='__main__':
    root=private(Path(sys.argv[1]));ensure(root)
    with ProcessPoolExecutor(max_workers=3) as pool:
        print('total',sum(pool.map(process,[(root,j) for j in range(8)])))
