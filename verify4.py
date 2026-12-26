"""Independent standard-library replay of local score records. Used by the offline UiPath audit."""
import csv,math,sys,json
from pathlib import Path
from collections import defaultdict
from check4 import check,near,verify
def replay(root,out):
    public=verify(out)
    groups=defaultdict(dict)
    with (root/'v4-private-scores.csv').open(newline='') as handle:
        for r in csv.DictReader(handle):
            key=(r['engine'],r['method'],int(r['repeat']))
            j=int(r['page_index'])
            check(j not in groups[key],'Duplicate index')
            g=int(r['available'])
            p=float(r['score']) if r['score'] else None
            e=int(r['error']) if r['error'] else None
            check(g in (0,1) and ((p is None and not g and e is None) or
                 (p is not None and math.isfinite(p) and e in (0,1) and (g or e))),'Invalid score')
            groups[key][j]=p,e,g
    expected=set()
    total=0
    for eng in ('paddle','ocr'):
        data=json.loads((out/(eng+'-estimates.json')).read_text())
        n=data['n'];k=data['attainable'];g=data['available']
        for m,values in data['estimates'].items():
            if '-' in m:continue
            errors=[0.]*k;absent=[0.]*k
            for rep in [1,2]:
                key=(eng,m,rep);expected.add(key);d=groups[key]
                check(set(d)==set(range(1,n+1)),'Missing rows')
                check(sum(x[2] for x in d.values())==g,'Candidate recall')
                order=sorted([i for i in d if d[i][0] is not None],key=lambda i:(-d[i][0],i))
                check(len(order)==k,'Attainable coverage')
                e=b=0
                for j,i in enumerate(order):
                    e+=d[i][1];b+=1-d[i][2]
                    errors[j]+=e/2;absent[j]+=b/2
            counts=defaultdict(list)
            for j in range(k):
                floor=max(0,j+1-g)
                counts['floor'].append(floor)
                counts['selection'].append(absent[j]-floor)
                counts['choice'].append(errors[j]-absent[j])
                counts['risk'].append(errors[j])
            for metric,z in counts.items():
                near(values['half_'+metric][0],z[n//2-1]/(n//2))
                near(values['aurc_'+metric][0],sum(v/i for i,v in enumerate(z,1))/k)
                near(values['augrc_'+metric][0],(sum(z)-z[-1]/2)/n**2)
            total+=k
    check(set(groups)==expected,'Unexpected methods')
    return dict(**public,rows=sum(map(len,groups.values())),prefixes=total)
if __name__=='__main__':print(replay(Path(sys.argv[1]),Path(sys.argv[2])))
