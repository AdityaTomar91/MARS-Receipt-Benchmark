"""Aggregate-only audit. Run after OCR and frozen transfer inference."""
import argparse
from collections import Counter,defaultdict
import json
import statistics
from pathlib import Path
import numpy as np
from cohort import cohort
from policy import features,fit,probabilities,decisions,conformal_quantile,gate

METHODS=("ocr","rule","layout","observed","margin","full")

def stats(selected,n):
    errors=sum(r["error"] for r in selected)
    return dict(accepted=len(selected),errors=errors,review=n-len(selected),
                risk=round(errors/len(selected),5) if selected else None)

def rank(records,method):
    return sorted([dict(id=r["id"],group=r["group"],gold=r["gold"],
                       missing=("ex" in r and r["gold"] not in r["ex"][0]),
                       prediction=r["d"][method][0],score=r["d"][method][1],
                       error=int(r["d"][method][0]!=r["gold"]))
                   for r in records if r["d"]],key=lambda x:(-x["score"],x["id"]))

def bootstrap(ranks,records,B=2000):
    # Sample seller clusters with replacement. Reapply the automation budget.
    sellers=sorted(set(r["group"] for r in records))
    indexes={g:i for i,g in enumerate(sellers)}
    sizes=np.bincount([indexes[r["group"]] for r in records])
    rng=np.random.default_rng(315)
    m=len(sellers)
    weights=rng.multinomial(m,[1/m]*m,size=B)
    target=(weights@sizes)//2
    risks={}
    for method,ranking in ranks.items():
        counts=weights[:,[indexes[r["group"]] for r in ranking]]
        taken=np.minimum(target[:,None],counts.cumsum(axis=1))
        actual=taken[:,-1]
        diff=np.diff(taken,axis=1,prepend=0)
        risks[method]=(diff@np.asarray([r["error"] for r in ranking]))/actual
    def interval(x):
        return np.round(np.quantile(x,[.025,.975]),5).tolist()
    return dict(draws=B,capped=int(sum(actual<target)),risk={k:interval(v) for k,v in risks.items()},
                full_minus={k:interval(risks["full"]-v) for k,v in risks.items() if k!="full"})

def conformal(cal,test):
    worst=defaultdict(float)
    for r in cal:
        worst[r["group"]]=max(worst[r["group"]],r["score"])
    out={}
    for name,scores in [("page",[r["score"] for r in cal]),("seller",list(worst.values()))]:
        q=conformal_quantile(scores)
        covered=0
        missed=set()
        actions=[]
        total_size=0
        for r in test:
            labels=[None]+r["ex"][0]
            chosen=[v for v,p in zip(labels,r["p"]) if 1-p<=q]
            total_size+=len(chosen)
            if r["score"]<=q:
                covered+=1
            else:
                missed.add(r["group"])
            if len(chosen)==1 and chosen[0] is not None:
                actions.append({"error":int(chosen[0]!=r["gold"])})
        out[name]=dict(q=round(float(q),7),covered=covered,mean_set_size=round(total_size/len(test),2),
                       sellers_missed=len(missed),**stats(actions,len(test)))
    return out

def stress(accepted):
    # Paired interventions on the SAME cases. Only this artificial check uses gold.
    out={}
    for mode in ("current","stale_low","amended_high","missing"):
        counts=Counter({"correct_blocked":0,"wrong_passed":0,"wrong_blocked":0,"correct_passed":0})
        for r in accepted:
            y=r["gold"]
            limits=dict(current=y,stale_low=y*85//100,amended_high=(y*120+99)//100,missing=None)
            action=gate(r["prediction"],limits[mode])
            counts[("wrong" if r["error"] else "correct")+("_passed" if action else "_blocked")]+=1
        out[mode]=dict(counts)
    return out

def proxy_orders(records,accepted):
    # Exploratory only. The previous *file* is not evidence of purchase time.
    # Dict insertion order follows sorted annotation file names in cohort().
    last={}
    prior={}
    for r in records:
        prior[r["id"]]=last.get(r["group"])
        last[r["group"]]=r["gold"]
    out={}
    for pct in (85,100,120):
        subset=[r for r in accepted if prior[r["id"]] is not None]
        passed=[r for r in subset if gate(r["prediction"],prior[r["id"]]*pct//100)]
        out[str(pct)]=dict(no_prior=len(accepted)-len(subset),
                           correct_passed=sum(1-r["error"] for r in passed),
                           wrong_passed=sum(r["error"] for r in passed),
                           correct_blocked=sum(1-r["error"] for r in subset)-sum(1-r["error"] for r in passed),
                           wrong_blocked=sum(r["error"] for r in subset)-sum(r["error"] for r in passed))
    return out

def costs(policy,n):
    # Hypothetical, per batch, common cost units. A reviewed error has the same penalty.
    scenarios=[]
    for minutes,per_hour,loss,residual in [(1.5,20,5,0.01),(1.5,20,50,0.01),(4,30,50,0.03)]:
        def value(row):
            return round(row["review"]*(minutes*per_hour/60+residual*loss)+row["errors"]*loss,2)
        scenarios.append(dict(minutes=minutes,hourly=per_hour,penalty=loss,review_error=residual,
                              all_review=value(dict(review=n,errors=0)),methods={k:value(v) for k,v in policy.items()}))
    return scenarios

def evaluate(root):
    splits=defaultdict(list)
    for i,(part,g,y) in cohort(root).items():
        o=json.loads((root/"ocr"/(i+".json")).read_text())
        ex=features(o["words"])
        splits[part].append(dict(id=i,group=g,gold=y,ex=ex,seconds=o["seconds"]))
    train,cal,test=[splits[s] for s in ("train","cal","test")]
    w=fit([(r["ex"],r["gold"]) for r in train])
    for r in cal+test:
        r["p"]=probabilities(r["ex"],w)
        vals=r["ex"][0]
        r["score"]=1-r["p"][1+vals.index(r["gold"]) if r["gold"] in vals else 0]
    for r in test:
        lm=json.loads((root/"layout"/(r["id"]+".json")).read_text())
        r.update(d=decisions(r["ex"],w,lm["scores"]),latency=lm["seconds"],truncated=lm["truncated"])
    ranks={m:rank(test,m) for m in METHODS}
    n=len(test)
    curve={}
    for pct in (25,50,75,100):
        curve[str(pct)]={m:stats(rows[:n*pct//100],n) for m,rows in ranks.items()}
    sets=conformal(cal,test)
    at_sets={k:{m:stats(rr[:v["accepted"]],n) for m,rr in ranks.items()} for k,v in sets.items()}
    return dict(split={s:dict(documents=len(rows),sellers=len(set(r["group"] for r in rows)),
                              readable=sum(bool(r["ex"][0]) for r in rows),
                              gold_proposed=sum(r["gold"] in r["ex"][0] for r in rows))
                       for s,rows in splits.items()},
                timings_s={k:round(statistics.median(r[k] for r in test),4) for k in ("seconds","latency")},
                truncated=sum(r["truncated"] for r in test),
                matched=curve,bootstrap=bootstrap(ranks,test),conformal=sets,
                matched_to_singletons=at_sets,previous_file_limits=proxy_orders(test,ranks["full"][:n//2]),
                missing_at_half={m:sum(r["missing"] for r in rr[:n//2]) for m,rr in ranks.items()},
                simulated_orders=stress(ranks["full"][:n//2]),scenarios=costs(curve["50"],n))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.root),indent=2)+"\n")
