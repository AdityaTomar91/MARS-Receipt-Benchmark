"""Ground the CORD match in the labeled total value. Keep reference-side information out of OCR lists."""
from pathlib import Path
import sys,json,math
import numpy as np
from collections import defaultdict
from external3 import files,cord_target,verify
from amounts2 import spans,candidates
from inputs3 import private
from study3 import dump

def value_boxes(v):
    meta=v['meta']['image_size'];w,h=meta['width'],meta['height']
    boxes=[]
    for ell in v['valid_line']:
        if ell['category']!='total.total_price':continue
        for word in ell['words']:
            if word['is_key']:continue
            q=word['quad']
            x=[q['x'+str(i)]*1000/w for i in range(1,5)]
            y=[q['y'+str(i)]*1000/h for i in range(1,5)]
            boxes.append((min(x),min(y),max(x),max(y)))
    return boxes
def inside(b,boxes):
    l,t,r,bottom=b
    x=(l+r)/2;y=(t+bottom)/2
    return any(left<=x<=right and top<=y<=low for left,top,right,low in boxes)
def get(ws,boxes):
    all_values=set();located=set()
    for val,i,j,b,score,s in spans(ws):
        all_values.add(val)
        if inside(b,boxes):located.add(val)
    return all_values,located
def report(rows):
    ref=[y for y,_,_ in rows];n=len(ref)
    sets=[v for _,v,_ in rows]
    u=len(set(ref).union(*sets))
    return {'pages':n,'any':sum(y in v for y,v,b in rows),'localized':sum(y in b for y,v,b in rows),
          'median_list':float(np.median([len(v) for v in sets])),
          'permuted_target':sum(sum(z in v for z in ref)-int(y in v) for y,v,b in rows)/(n*(n-1)),
          'pool':u,'uniform_list':sum(map(len,sets))/(n*u)}
def run(root,out):
    groups=defaultdict(list)
    f=files(root,'cord')
    verify(root/'blind-cord',100)
    missing=0
    for j,batch in enumerate(f.iter_batches(batch_size=1,columns=['ground_truth'],use_threads=False)):
        item=batch.column(0)[0].as_py()
        y,why=cord_target(item)
        if y is None:continue
        ref=value_boxes(json.loads(item))
        if not ref:missing+=1
        z=json.loads((root/'blind-cord'/f'{j:04}.json').read_text())
        variants={k:z[k] for k in ['paddle','tess']}
        for tag in ['tess','mobile','easy']:
            variants.update(json.loads((root/('cord4-'+tag)/f'{j:04}.json').read_text()))
        union=set();located=set()
        for key,ws in variants.items():
            v,a=get(ws,ref)
            if key in ['tess','auto','up','otsu','sparse']:
                union.update(v);located.update(a)
            groups[key].append((y,v,a))
        groups['union'].append((y,union,located))
    r={k:report(x) for k,x in groups.items()}
    delta=np.array([int(i[0] in i[2])-int(j[0] in j[2]) for i,j in zip(groups['paddle'],groups['union'])])
    q=np.quantile(np.random.default_rng(4831).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
    ans=dict(missing_boxes=missing,engines=r,pp_minus_union_localized=[float(delta.mean()),*q.tolist()])
    if r['paddle']['any']!=90 or r['tess']['any']!=43:raise ValueError('Historical pipeline changed')
    dump(out/'cord-localization.json',ans)
    print(r['union'],r['paddle'],flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
