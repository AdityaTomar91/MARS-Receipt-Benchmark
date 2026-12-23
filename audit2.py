"""Aggregate parser ablations, selection sensitivity and optional English receipt diagnostics."""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
import re,json,sys,math
from amounts2 import check,amount,proxy
from v2data import words,subset,cohort,key
from cohort import truth
import numpy as np
from scipy.stats import binomtest,norm

def summarize(a):
    arr=np.array(a)
    if not len(arr):return {"n":0}
    x,y=arr[:,:2].T
    up=int(sum(y>x));down=int(sum(x>y))
    return dict(n=len(x),old=int(x.sum()),new=int(y.sum()),only_new=up,only_old=down,
        p=float(binomtest(up,up+down).pvalue) if up+down else 1.,
        median_count=np.median(arr[:,2:],axis=0).tolist())

def audit(root):
    rows=cohort(root)
    out={}
    cases=defaultdict(list)
    panel=subset(root)
    for i,(s,g,y) in rows.items():
        w=words(root,i)
        a=check(w,y)
        cases['eligible'].append(a)
        cases[proxy(w)].append(a)
        if s=='test':cases['original_test'].append(a)
        if i in panel:cases['original_panel'].append(a)
    with ZipFile(root/'2_Annotations_Json.zip') as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.txt'):continue
            a=json.loads(z.read(name))
            if not re.sub(r'\D','',a['nif_seller']) and truth(a['total']) is not None:
                cases['missing_id'].append(check(words(root,key(name)),truth(a['total'])))
    cases['including_missing']=cases['eligible']+cases['missing_id']
    for folder in ('tessfull','paddle','easyocr2'):
        if all((root/folder/(i+'.json')).is_file() for i in panel):
            cases[folder]=[check(words(root,i,folder),rows[i][2]) for i in panel]
    out={k:summarize(v) for k,v in cases.items()}
    flags=np.array([[a[0],a[1]] for a in cases['original_test']])
    d=flags[:,1]-flags[:,0]
    groups=[g for s,g,y in rows.values() if s=='test']
    keys=sorted(set(groups))
    w=np.random.default_rng(811).multinomial(len(keys),np.repeat(1/len(keys),len(keys)),5000)
    counts=w[:,[keys.index(g) for g in groups]]
    diff=counts@d/counts.sum(axis=1)
    u=np.array([sum(d[j] for j,g in enumerate(groups) if g==x) for x in keys])
    perm=np.random.default_rng(812).choice([-1,1],size=(19999,len(u)))@u
    out['parser_cluster']=dict(change=float(d.mean()),interval=np.quantile(diff,[.025,.975]).tolist(),
                              sign_p=float((1+sum(abs(perm)>=abs(u.sum())))/20000))
    out["power"]={str(discord):math.ceil((norm.ppf(.975)+norm.ppf(.80))**2*discord*219**2)
                   for discord in (.05,.10,.20,.30)}
    return out
if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])),indent=2)+'\n')
