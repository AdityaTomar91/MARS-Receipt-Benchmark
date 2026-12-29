"""SD19 second edition. Keep source files, fitted scores and writer keys local."""
import hashlib,sys,io,json
from pathlib import Path
import numpy as np
from inputs3 import private,digest

BASE='https://s3.amazonaws.com/nist-srd/SD19/'
CHECKSUMS={'by_class_md5.log':'b2a76dfb555a1fc3764672bb8514455727d28fbdd18df4ce5abbd85a879f430c',
           'by_write.zip':'39958e28827eb0d7d54f7e4c31c6cc36689b38aa218a4fc1e810c5413e7a35b8'}
def matches(path,name):
    return digest(path)==CHECKSUMS[name]
def fetch(root):
    import requests
    for name in ['by_write.zip','by_class_md5.log']:
        f=root/name
        if not f.exists():
            tmp=f.with_suffix('.download')
            with requests.get(BASE+name,stream=True,timeout=(30,180)) as r,tmp.open('wb') as w:
                r.raise_for_status()
                for chunk in r.iter_content(1024*1024):w.write(chunk)
            if not matches(tmp,name):raise ValueError('Unexpected download')
            tmp.replace(f)
        if not matches(f,name):raise ValueError('Source changed')

def labels(path):
    # Official per-file digest joins different directory layouts. Drop ambiguous labels.
    table={}
    with path.open('rb') as f:
        for line in f:
            checksum,name=line.split()
            code=int(name.split(b'/by_class/')[1].split(b'/')[0],16)
            if 48<=code<=57:
                h=bytes.fromhex(checksum.decode('ascii'))
                if table.setdefault(h,code-48)!=code-48:table[h]=-1
    return table

def extract(root):
    import zipfile
    from PIL import Image
    from collections import defaultdict
    paths=defaultdict(list)
    table=labels(root/'by_class_md5.log')
    print('digit image keys',len(table),flush=True)
    with zipfile.ZipFile(root/'by_write.zip') as z:
        for name in z.namelist():
            fields=name.split('/')
            if len(fields)==5 and fields[3].startswith('d') and name.endswith('.png'):
                paths[fields[2]].append(name)
        rng=np.random.default_rng(61002)
        arr=[];y=[];groups=[];missing=0;ambiguous=0
        for j,key in enumerate(sorted(paths)):
            L=sorted(paths[key])
            for k in rng.choice(len(L),size=min(32,len(L)),replace=False):
                blob=z.read(L[k])
                h=hashlib.md5(blob,usedforsecurity=False).digest()
                label=table.get(h)
                if label is None:missing+=1;continue
                if label<0:ambiguous+=1;continue
                img=Image.open(io.BytesIO(blob)).convert('L').resize((24,24),Image.Resampling.LANCZOS)
                arr.append(np.asarray(img));y.append(label);groups.append(j)
            if j%500==0:print('writers',j,len(y),flush=True)
    info=dict(writer_folders=len(paths),digit_files=sum(map(len,paths.values())),
              unmatched=missing,ambiguous=ambiguous)
    print(info,flush=True)
    if len(arr)<50000:raise ValueError('Investigate label join')
    g=np.unique(groups,return_inverse=True)[1].ravel()
    np.savez(root/'digits6.npz',x=np.stack(arr),y=y,g=g,info=json.dumps(info))
def train(root):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(61003)
    torch.use_deterministic_algorithms(True)
    with np.load(root/'digits6.npz',allow_pickle=False) as z:
        X=1-torch.from_numpy(z['x']).float()[:,None]/255
        y=torch.from_numpy(z['y']).long();g=z['g'];info=json.loads(str(z['info']))
    keys=np.unique(g);m=2*len(keys)//5
    train=np.isin(g,np.random.default_rng(61003).permutation(keys)[:m])
    net=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                      nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                      nn.Flatten(),nn.Linear(24*6*6,64),nn.ReLU(),nn.Linear(64,10))
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    fit=torch.from_numpy(np.flatnonzero(train))
    for epoch in range(5):
        net.train()
        for batch in fit[torch.randperm(len(fit))].split(128):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(X[batch]),y[batch])
            loss.backward();opt.step()
        print('epoch',epoch+1,flush=True)
    net.eval()
    with torch.inference_mode():
        post=torch.cat([net(x).softmax(1) for x in X[~train].split(256)])
        score,choice=post.max(1)
        err=(choice!=y[~train]).long().numpy()
    info.update(train_groups=m,train_pages=int(train.sum()))
    np.savez(root/'writer6.npz',score=score.numpy(),error=err,g=g[~train],info=json.dumps(info))
    print(info,'errors',int(err.sum()),len(err))
if __name__=='__main__':
    root=private(Path(sys.argv[1]))
    fetch(root)
    if not (root/'digits6.npz').exists():extract(root)
    train(root)
