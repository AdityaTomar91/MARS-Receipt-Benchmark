"""Local verification files. Never add this directory to a publication or deposit."""
from pathlib import Path
import csv,hashlib,os,sys
import numpy as np
from inputs3 import private,digest
from design7 import load,PRIMARY,goals
from study3 import dump

def run(root):
    folder=private(root/'review-v7')
    salt=folder/'local-salt.bin'
    if not salt.exists():salt.write_bytes(os.urandom(32))
    secret=salt.read_bytes()
    def token(dataset,kind,key):
        return hashlib.sha256(secret+f'{dataset}/{kind}/{key}'.encode()).hexdigest()
    files={};summary={}
    for name in PRIMARY:
        data=load(root,name)
        domain='japan' if name in ('pp5','tesseract') else name
        group_ids=[token(domain,'group',i) for i in range(len(data.n))]
        split={int(k):(label,idx) for label,part in [('pilot',data.pilot),('calibration',data.c),('check',data.t)]
               for idx,k in enumerate(part)}
        uniform=set(data.sample(data.c,np.random.default_rng(71004)))
        f=folder/(name+'.csv')
        with f.open('w',newline='',encoding='utf8') as out:
            w=csv.writer(out,lineterminator='\n')
            w.writerow(['record_token','group_token','initial_partition','group_order','first_draw','confidence','incorrect_or_empty','candidate_present'])
            for i,g in enumerate(data.g):
                w.writerow([token(domain,'record',i),group_ids[g],*split[g],int(i in uniform),
                       repr(float(data.s[i])) if np.isfinite(data.s[i]) else '',int(data.y[i]),int(data.gold[i])])
        files[f.name]=digest(f)
        summary[name]=dict(groups=len(group_ids),items=len(data.g),
                           paths={str(q):data.cuts[data.path(q)].tolist() for q in goals(name)})
    dump(folder/'manifest.json',dict(local_only=True,sha256=files,cohorts=summary))
    print('Local verification files',len(files),flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])))
