"""Cache OCR privately. Use a directory outside this repository."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_THREAD_LIMIT"] = "1"
from PIL import Image, ImageOps

def key(name):
    return hashlib.sha256(Path(name).stem.encode()).hexdigest()

def image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")

def start(root):
    global api, folder
    import tesserocr as t
    folder = Path(root)/"ocr"
    api = t.PyTessBaseAPI(path=str(Path(root).resolve()),lang="por",psm=t.PSM.SINGLE_BLOCK)

def read_one(pair):
    name, data = pair
    path = folder/(key(name)+".json")
    if path.exists():
        return
    im = image(data).convert("L")
    im.thumbnail((1050,1550),Image.Resampling.LANCZOS)
    api.ClearAdaptiveClassifier()
    begin = perf_counter()
    api.SetImage(im)
    tsv = api.GetTSVText(0)
    elapsed = perf_counter()-begin
    words = []
    for row in tsv.splitlines():
        fields = row.split("\t",11)
        if len(fields)!=12 or fields[0]!="5" or not fields[-1].strip():
            continue
        x,y,w,h=map(int,fields[6:10])
        box=[max(0,min(1000,round(1000*v/d))) for v,d in
             zip((x,y,x+w,y+h),(im.width,im.height)*2)]
        words.append([fields[-1],box,float(fields[10])/100,"-".join(fields[2:5])])
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(words=words,seconds=elapsed)), encoding="utf8")
    tmp.replace(path)

def run(root, workers):
    (root/"ocr").mkdir(exist_ok=True)
    with ZipFile(root/"1_Images.zip") as z, ProcessPoolExecutor(workers,initializer=start,initargs=(root,)) as pool:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png")))
        assert len(names)==len(set(map(key,names)))==813
        for i in range(0,len(names),24):
            block=names[i:i+24]
            list(pool.map(read_one, [(n,z.read(n)) for n in block]))
            print(i+len(block),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    run(args.root,args.workers)
