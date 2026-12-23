"""Create aggregate-only releases and replay risk curves from private page scores."""
from pathlib import Path
import sys,json,csv,math,statistics,collections
from collections import defaultdict
def dump(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
def read(file):return json.loads(file.read_text())

def verify(root,out):
    scores=defaultdict(list)
    with (root/"scores-local.csv").open() as f:
        for r in csv.DictReader(f):
            if r["score"]:
                scores[r["method"],int(r["repeat"])].append((float(r["score"]),int(r["page_index"]),int(r["error"]),int(r["available"])))
    checks={}
    for k,rows in scores.items():
        # Full precision scores preserve the ordering of near ties.
        ordered=sorted(rows,key=lambda x:(-x[0],x[1]))
        m=0;e=0
        prefix=[]
        for s,i,a,g in ordered:
            m+=1-g
            e+=a
            prefix.append((e,m))
        checks[k]=prefix
    cv=read(out/"cross_validation.json")
    tested=0
    with (out/"curves.csv").open() as f:
        for r in csv.DictReader(f):
            name=r["method"];k=int(r['accepted'])
            e,m=[(a+b)/2 for a,b in zip(checks[name,1][k-1],checks[name,2][k-1])]
            lo=max(0,k-cv['available'])
            for label,v in zip(['coverage','risk','floor','selection','ranking'],[k/cv["n"],e/k,lo/k,(m-lo)/k,(e-m)/k]):
                if abs(float(r[label])-v)>1e-7:raise ValueError((name,k,label))
            tested+=1
    if tested!=sum(m["max_k"] for m in cv["metrics"].values()):raise ValueError('Incomplete curves')
    return {"checked_prefixes":tested,"methods":len(cv['metrics']),"repeats":2}

def finish(root,out):
    from audit2 import audit
    from generate2 import report
    x=audit(root)
    assert all(x[f]["n"]==64 for f in ("paddle","easyocr2","tessfull"))
    dump(out/"parser.json",x)
    report(root,out/"generation.json")
    cv=read(out/"cross_validation.json")
    p=[x["parser_cluster"]["sign_p"],cv["refit"]["centered_p"]]
    order=sorted(range(2),key=lambda i:p[i])
    holm=[0.,0.]
    holm[order[0]]=min(1.,2*p[order[0]])
    holm[order[1]]=max(holm[order[0]],p[order[1]])
    summary=dict(holm=dict(parser=holm[0],tree=holm[1]),replay=verify(root,out))
    for mode in ('page','seller'):
        summary[mode]=[{k:sum(r[k] for r in repeat if r["mode"]==mode)
              for k in ('accepted','errors','sellers','fully_covered','page_inclusion')} for repeat in cv['conformal']]
    summary["penalty_per_unit_review_cost_q_zero"]={m:1/v["budget"]["50"]["risk"] for m,v in cv["metrics"].items()}
    dump(out/"summary.json",summary)
if __name__=="__main__":finish(Path(sys.argv[1]),Path(sys.argv[2]))
