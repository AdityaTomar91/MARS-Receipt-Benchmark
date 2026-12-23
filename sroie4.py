"""Fixed SROIE v2 final split evaluation. No tuning. Protocol frozen before retrieving this split."""
import sys,hashlib,json,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from inputs3 import private,INPUTS,fetch,digest
from native2 import lines
from amounts2 import amount
LOCK="""23 December 2026. Use rth/sroie-2019-v2 release ede4bd3. The test subset of 347 receipts is reserved.
Apply the unchanged Portuguese v3 conditional choice model with 0.0015 penalty fitted on the 345 PP4 training
pages and a zero missing logit. Use English Tesseract at native resolution in PSM 6 with the v2 parser.
No SROIE weights or test tuning. Seal predictions before reading the objects field. Exclude invalid reference
totals. Use the first floor(N/2) nonempty proposals by descending score and stable row order to measure exact
numeric risk and its three components. Report availability and the attainable endpoint. Tabulate both shards
separately including any overlap. This is a local analysis lock after earlier training-split studies, not an
independent registration. No claim of training-corpus independence of the OCR engines."""
for split,size,h in [('train',318815373,'b03df42c8743ab1749d77b345998ac6e6cded5f4bd779e271c739fba53439e92'),
                     ('test',182810878,'695057e834bc72fdd84c2f09d0a7e93ecdd439cbda16318bc17eb1d0a5e9a893')]:
    INPUTS['sroie4'+split]=('rth/sroie-2019-v2','ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c',
        'data/'+split+'-00000-of-00001.parquet',size,h)
def source(root,split):
    import pyarrow.parquet as pq
    return pq.ParquetFile(fetch(root,'sroie4'+split))
def predict(root,split):
    import tesserocr as t
    path=private(root/('sroie4-'+split))
    api=t.PyTessBaseAPI(path=str(root.resolve()),lang='eng',psm=t.PSM.SINGLE_BLOCK)
    seals=[]
    for j,b in enumerate(source(root,split).iter_batches(batch_size=1,columns=['image'],use_threads=False)):
        f=path/f'{j:04}.json'
        if not f.exists():
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(b.column(0)[0].as_py()['bytes']))).convert('L')
            api.ClearAdaptiveClassifier()
            api.SetImage(im)
            rows=[]
            for line in api.GetTSVText(0).splitlines():
                v=line.split('\t',11)
                if len(v)==12 and v[0]=='5':
                    x,y,w,h=map(int,v[6:10])
                    rows.append((1000*x/im.width,1000*y/im.height,1000*w/im.width,1000*h/im.height,v[-1],float(v[10])/100))
            tmp=f.with_suffix('.part')
            tmp.write_text(json.dumps([hashlib.sha256(im.tobytes()).hexdigest(),lines(rows)]))
            tmp.replace(f)
        seals.append(digest(f))
        if j%10==0:print(split,j,flush=True)
    if len(seals)!={'test':347,'train':626}[split]:raise ValueError('Shard changed')
    lock=path/'seal'
    if lock.exists() and json.loads(lock.read_text())!=seals:raise ValueError('Changed predictions')
    lock.write_text(json.dumps(seals))
def join(root,split):
    path=root/('sroie4-'+split)
    seal=json.loads((path/'seal').read_text())
    for j,batch in enumerate(source(root,split).iter_batches(batch_size=1,columns=['objects'],use_threads=False)):
        f=path/f'{j:04}.json'
        if digest(f)!=seal[j]:raise ValueError('Seal mismatch')
        image,ws=json.loads(f.read_text())
        v=batch.column(0)[0].as_py()['entities']
        yield j,image,ws,amount(str(v.get('total') or '').strip()),v.get('company')
if __name__=='__main__':
    root=private(Path(sys.argv[1]))
    for split in ['test','train']:predict(root,split)
