"""Offline two-reader packet generator. No automated ratings or human results."""
import csv,json,random,sys,hashlib
from collections import Counter
from pathlib import Path
from inputs3 import private,digest
from v2data import cohort,words,pages
from amounts2 import candidates
CAUSES=('ocr_miss','split_token','parser_rule','label_mismatch','unrelated_field','indeterminate')
TYPES=('invoice','receipt','mixed','other','indeterminate')
def kappa(a,b):
    if len(a)!=len(b) or not a:raise ValueError('Paired complete labels required')
    n=len(a);x=Counter(a);y=Counter(b)
    po=sum(s==t for s,t in zip(a,b))/n
    pe=sum(x[k]*y[k] for k in x)/(n*n)
    return dict(n=n,raw_agreement=po,chance=pe,kappa=None if pe==1 else (po-pe)/(1-pe),
                confusion={k:dict(Counter(t for s,t in zip(a,b) if s==k)) for k in sorted(x)})
def frame(root):
    rows=cohort(root)
    groups={'paddle':[],'ocr':[]}
    for i in sorted(rows):
        ref=rows[i][2]
        for key in ('paddle','ocr'):
            if ref not in candidates(words(root,i,key))[0]:
                groups[key].append(i)
                break
    rng=random.Random(177)
    for li in groups.values():rng.shuffle(li)
    picks=[(i,k) for k,li in groups.items() for i in li][:120]
    if len(picks)<100:raise ValueError("Fewer than 100 unique eligible pages")
    rng.shuffle(picks)
    return {f'R{j+1:03d}':(i,k) for j,(i,k) in enumerate(picks)}
def prepare(root):
    rows=cohort(root);a=frame(root)
    folder=private(root/'audit-v3')
    if (folder/'key.json').exists() and json.loads((folder/'key.json').read_text())!={k:list(v) for k,v in a.items()}:
        raise ValueError('Existing audit has a different sample')
    (folder/'key.json').write_text(json.dumps(a))
    materials=private(folder/'evidence')
    # Render locally only. Both readers see identical data but never each other's work.
    index={i:(k,src) for k,(i,src) in a.items()}
    for i,im in pages(root,index):
        k,src=index[i]
        path=materials/(k+'.jpg')
        if not path.exists():im.save(path,quality=93,subsampling=0)
        ws=words(root,i,src)
        payload={'reference_hundredths':rows[i][2],'candidate_hundredths':candidates(ws)[0],'words_boxes_confidence_line':ws}
        (materials/(k+'.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=1),encoding='utf8')
    for reader,seed in [('A',104),('B',189)]:
        path=folder/('reader-'+reader+'.csv')
        if path.exists():continue
        ids=sorted(a);random.Random(seed).shuffle(ids)
        with path.open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['case','reader','cause','document_type'])
            for i in ids:w.writerow([i,reader,'',''])
    print('Unrated audit packets',len(a),dict(Counter(s for _,s in a.values())))
def read(path,reader,key):
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=len(key) or set(r['case'] for r in rows)!=set(key):raise ValueError('Missing or duplicate case')
    if any(r['reader']!=reader or r['cause'] not in CAUSES or r['document_type'] not in TYPES for r in rows):
        raise ValueError('Only complete independent ratings may be analyzed')
    return {r['case']:r for r in rows}
def paired(folder):
    key=json.loads((folder/'key.json').read_text())
    a,b=[read(folder/('reader-'+k+'.csv'),k,key) for k in 'AB']
    def compare(ids):
        return {k:kappa([a[i][k] for i in ids],[b[i][k] for i in ids]) for k in ('cause','document_type')}
    result={'pooled':compare(list(key)),'by_engine':{}}
    for s in sorted({v[1] for v in key.values()}):
        result['by_engine'][s]=compare([i for i in key if key[i][1]==s])
    result['adjudication_needed']=sum(any(a[i][k]!=b[i][k] for k in ('cause','document_type')) for i in key)
    path=folder/'adjudicated.csv'
    if not path.exists():
        with path.open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['case','reader','cause','document_type'])
            for i in key:w.writerow([i,'consensus',*[(a[i][k] if a[i][k]==b[i][k] else '') for k in ('cause','document_type')]])
    else:
        final=read(path,'consensus',key)
        result['by_adjudicated_type']={}
        for typ in TYPES:
            ids=[i for i in key if final[i]['document_type']==typ]
            if ids:result['by_adjudicated_type'][typ]={'counts':dict(Counter(final[i]['cause'] for i in ids)),
                'cause_agreement':kappa([a[i]['cause'] for i in ids],[b[i]['cause'] for i in ids])}
    (folder/'agreement-local.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    root=private(Path(sys.argv[1]))
    if sys.argv[2:] == ['--compare']:paired(root/'audit-v3')
    elif len(sys.argv)==2:prepare(root)
    else:raise SystemExit('Use ROOT or ROOT --compare')
