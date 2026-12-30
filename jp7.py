"""Image-only multilingual PP-OCRv5. Keep caches and all OCR outputs private."""
import json,sys,io,unicodedata,re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from inputs3 import private,digest
from modern3 import BASE,MODELS
from japan5 import source
from native2 import lines

FILES={'PP-OCRv5_mobile_det.onnx':MODELS['PP-OCRv5_mobile_det.onnx'],
       'PP-OCRv5_mobile_rec.onnx':'1205c2e14cc3ecaf7a57fe14736521ded32489603c40d98e36fe4212a70d8be5',
       'PP-OCRv5_mobile_rec.dict.json':'02c0a0121c577dfa211f11de21084e3abd23478a77ea4fbdf71ee7a3e990a717'}
def weights(root):
    import requests
    files=[]
    for name,h in FILES.items():
        f=root/name
        if (root/'pp5'/name).exists():f=root/'pp5'/name
        if not f.exists():
            r=requests.get(BASE+name,timeout=240);r.raise_for_status()
            tmp=f.with_suffix('.download');tmp.write_bytes(r.content)
            if digest(tmp)!=h:raise ValueError('Unexpected weights')
            tmp.replace(f)
        if digest(f)!=h:raise ValueError('Weights changed')
        files.append(f.resolve())
    return files
def process(args):
    import pyarrow.parquet as pq
    import numpy as np
    from PIL import Image,ImageOps
    from rapidocr_onnxruntime import RapidOCR
    import cv2
    cv2.setNumThreads(1)
    root,j,files=args
    det,rec,lab=files
    alphabet=json.loads(lab.read_text(encoding='utf8'))
    folder=private(root/'jp7'/str(j))
    keys=folder/'dict.txt'
    keys.write_text('\n'.join(alphabet)+'\n',encoding='utf8')
    op=RapidOCR(det_model_path=str(det),rec_model_path=str(rec),rec_keys_path=str(keys.resolve()),
                max_side_len=4096,det_limit_side_len=960,det_limit_type='max',use_cls=False,
                intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=4)
    if op.text_rec.postprocess_op.character[1:-1]!=alphabet:raise ValueError('Dictionary mismatch')
    file=pq.ParquetFile(source(root,j))
    hashes=[]
    for i,b in enumerate(file.iter_batches(batch_size=1,columns=['image'],use_threads=False)):
        dest=folder/f'{i:04}.json'
        if not dest.exists():
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(b.column(0)[0].as_py()['bytes']))).convert('RGB')
            im.thumbnail((1250,1250),Image.Resampling.LANCZOS)
            raw=op(np.asarray(im)[:,:,::-1].copy(),use_cls=False)[0] or []
            rows=[]
            for box,text,prob in raw:
                z=np.asarray(box)
                x,y=z.min(0);w,h=np.ptp(z,axis=0)
                text=unicodedata.normalize('NFKC',text)
                text=re.sub(r'([0-9]+(?:[.,][0-9]+)*)',r' \1 ',text)
                rows.append((x*1000/im.width,y*1000/im.height,w*1000/im.width,h*1000/im.height,text,float(prob)))
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(lines(rows)));tmp.replace(dest)
        hashes.append(digest(dest))
        if i%20==0:print('shard',j,'processed',i+1,flush=True)
    if len(hashes)!=file.metadata.num_rows:raise ValueError('Page count')
    seal=folder/'seal'
    if seal.exists() and json.loads(seal.read_text())!=hashes:raise ValueError('OCR changed')
    seal.write_text(json.dumps(hashes))
    return len(hashes)
def run(root):
    files=weights(root)
    with ProcessPoolExecutor(max_workers=3) as pool:
        count=sum(pool.map(process,[(root,j,files) for j in range(8)]))
    if count!=1151:raise ValueError(count)
    print('Verified',count)
if __name__=='__main__':run(private(Path(sys.argv[1])))
