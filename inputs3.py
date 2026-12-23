"""Checksummed data retrieval. This module never sends documents to another service."""
import hashlib,sys,time
from pathlib import Path
import requests
INPUTS={
'cord':('naver-clova-ix/cord-v2','7f0115a4b758a71d6473b8d085751692da2fef98','data/test-00000-of-00001-9c204eb3f4e11791.parquet',234202795,'51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7'),
'japan':('llm-jp/jawildtext','627ca7ea7c224ffe1accff8737991fc2240784fa','receipt_kie/train-00000-of-00008.parquet',318241920,'07c3683d639e327dd4a0d8941990a9a9ce5cc604b9ecb828a760f5586e0f19b4')}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def private(root):
    if root.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Keep all raw data outside the repository")
    root.mkdir(exist_ok=True,parents=True)
    return root
def fetch(root,name):
    private(root)
    repo,rev,file,size,h=INPUTS[name]
    out=root/(name+'.parquet')
    url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}'
    if out.exists():
        if digest(out)!=h:raise ValueError("Input changed")
        return out
    tmp=out.with_suffix('.partial')
    for i in range(9):
        pos=tmp.stat().st_size if tmp.exists() else 0
        if pos==size:break
        try:
            with requests.get(url+'?download=true',stream=True,timeout=(30,150),headers={'Range':f'bytes={pos}-'} if pos else {}) as r:
                if r.status_code not in (200,206):raise RuntimeError(r.status_code)
                if r.status_code==206 and not r.headers.get('content-range','').startswith(f'bytes {pos}-'):
                    raise RuntimeError("Unexpected range")
                with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                    for chunk in r.iter_content(1024*512):
                        f.write(chunk)
                        if f.tell()%(16*1024**2)==0:print(name,f.tell(),flush=True)
        except (requests.RequestException,RuntimeError) as exc:
            print("Retry",i,type(exc).__name__,getattr(locals().get('r'),'status_code',None),flush=True)
            time.sleep(3+i)
    if not tmp.exists() or digest(tmp)!=h:raise ValueError('Incomplete or incorrect dataset')
    tmp.replace(out)
    return out
if __name__=='__main__':print(fetch(Path(sys.argv[1]),sys.argv[2]))
