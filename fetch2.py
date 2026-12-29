"""Fetch pinned additional inputs into the private directory, verifying SHA-256."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,tarfile,zipfile,json,sys,shutil
from fetch import fetch

def more(root, *, document_study=False, include_donut=False):
    fetch(root)
    for name,(url,digest) in json.loads(Path(__file__).with_name("inputs-v2.json").read_text()).items():
        if document_study and name not in {"sroie.zip","eng.traineddata","latin.zip","craft.zip"} and not (include_donut and name.startswith("donutfast/")):
            continue
        if not (root/name).resolve().is_relative_to(root.resolve()):raise ValueError(name)
        path=root/name
        path.parent.mkdir(exist_ok=True)
        tmp=path if path.exists() else path.with_name(path.name+'.part')
        if tmp!=path:
            with urlopen(url,timeout=240) as response,tmp.open("wb") as f:
                shutil.copyfileobj(response,f,1024*1024)
        with tmp.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Checksum mismatch for '+name)
        if tmp!=path:tmp.replace(path)
        print("verified",name)
    if sys.platform=="win32" and not document_study:
        with zipfile.ZipFile(root/"pg.jar") as j,j.open("postgres-windows-x86_64.txz") as stream:
            with tarfile.open(fileobj=stream,mode="r|xz") as tar:
                tar.extractall(path=root/"postgres",filter="data")
if __name__=="__main__":more(Path(sys.argv[1]),document_study="--document-study" in sys.argv[2:],
    include_donut="--include-donut" in sys.argv[2:])
