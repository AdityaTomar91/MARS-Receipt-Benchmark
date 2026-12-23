"""Exploratory transfer from 345 fixed training pages. No weights fitted on English pages."""
from cv2study import Data,ranked
from v2data import words,subset,cohort
import json,sys,csv
from pathlib import Path
import numpy as np

def transfer(root,out,partial=False):
    rows=cohort(root)
    data={i:("train",g,y,words(root,i)) for i,(s,g,y) in rows.items() if s=="train"}
    assert len(data)==345
    panel=subset(root,219)
    engines=['ocr','tessfull','paddle','easyocr2']
    if partial:engines=[s for s in engines if len(list((root/s).glob('*.json')))>=64]
    for src in engines:
        for i in (panel if src in ('ocr','paddle') and not partial else panel[:64]):
            _,g,y=rows[i]
            data[src+"-"+i]=(src,g,y,words(root,i,src))
    if not partial:
        for file in sorted((root/'english-transfer').glob('*.json')):
            a,b,ws,y=json.loads(file.read_text())
            data['en-'+file.stem]=('english','unknown',y,ws)
        n=json.loads((out/'external.json').read_text())['english_ocr']['n']
        assert len(data)==345+64*2+219*2+n
        engines+=['english','ocr_remaining','paddle_remaining','ocr_all','paddle_all']
    d=Data(root,data)
    label=np.array([data[i][0] for i in d.ids])
    fit=(label=='train').astype(float)
    p,other,t=d.fit(fit)
    methods=dict(choice=d.take(p),tree=d.take(t),ocr=d.D['ocr'])
    def pick(src):
        if src=='english':return label=='english'
        source,_,part=src.partition('_')
        ids=panel if part=="all" else panel[64:] if part=="remaining" else panel[:64]
        return np.isin(d.ids,[source+'-'+i for i in ids])
    res={}
    base_risk={}
    with (out/"transfer-curves.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("source","method","accepted","coverage","risk","missing","choice_error"))
        for src in engines:
            sub=pick(src)
            n=int(sum(sub))
            gold=d.gold[sub]
            item=dict(n=n,feasible=int(sum(d.any[sub])),available=int(sum(gold)))
            if src!="english":
                base=d.gold[pick('ocr'+src[len(src.split('_')[0]):])]
                ids=np.asarray(d.ids)
                baseline=pick('ocr'+src[len(src.split('_')[0]):])
                if [v.split('-',1)[1] for v in ids[sub]]!=[v.split('-',1)[1] for v in ids[baseline]]:
                    raise ValueError("OCR comparison requires identical page order")
                g,u=np.unique(d.g[sub],return_inverse=True)
                rng=np.random.default_rng(621)
                sample=rng.multinomial(len(g),np.ones(len(g))/len(g),size=5000)[:,u.ravel()]
                diff=gold.astype(int)-base.astype(int)
                item.update(gained=int(sum(diff>0)),lost=int(sum(diff<0)),
                     seller_count=len(g),change=float(diff.mean()),
                     paired_interval=np.quantile(sample@diff/sample.sum(axis=1),[.025,.975]).tolist())
            for name,a in methods.items():
                idx=ranked(a,sub.astype(int))
                k=n//2
                assert len(idx)>=k
                e=np.cumsum(a[idx,1]);missing=np.cumsum(~d.gold[idx])
                prefix=np.arange(1,len(idx)+1)
                for pos,x,m in zip(prefix,e,missing):
                    w.writerow([src,name,pos,round(pos/n,8),round(x/pos,8),int(m),int(x-m)])
                item[name]=dict(accepted=k,errors=int(e[k-1]),missing=int(missing[k-1]),
                       wrong_choice=int(e[k-1]-missing[k-1]),aurc=float(np.mean(e/prefix)))
                if src!="english":
                    order=np.searchsorted(np.flatnonzero(sub),idx)
                    weights=sample[:,order]
                    accepted=np.minimum((sample.sum(axis=1)//2)[:,None],weights.cumsum(axis=1))
                    risks=(np.diff(accepted,axis=1,prepend=0)@a[idx,1])/np.maximum(1,accepted[:,-1])
                    item[name].update(seller_interval=np.quantile(risks,[.025,.975]).tolist(),
                                      accepted_sellers=int(len(set(d.g[idx[:k]]))))
                    # The two streams see the same pages and the same resampled seller counts.
                    ref='ocr'+src[len(src.split('_')[0]):]
                    if src==ref:
                        base_risk[ref,name]=(risks,sample)
                    else:
                        base_r,base_counts=base_risk[ref,name]
                        if not np.array_equal(sample,base_counts):
                            raise ValueError("Unpaired seller samples")
                        item[name]["risk_change_interval"]=np.quantile(risks-base_r,[.025,.975]).tolist()
            res[src]=item
    (out/'transfer.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':transfer(Path(sys.argv[1]),Path(sys.argv[2]))
