"""Offline routing by page scores only. No posting or external service."""
import json, math, sys
from pathlib import Path

def route_batch(pages,policy='mass'):
    """Input rows are lists of probabilities for distinct amounts, best first.
    Any remaining probability represents an unavailable answer. Empty lists are deferred.
    """
    if policy not in ('mass','low'):raise ValueError('Choose mass or low')
    if not isinstance(pages,list):raise ValueError('Expected a list of lists')
    for row in pages:
        if not isinstance(row,list) or any(type(x) not in (int,float) or not math.isfinite(x)
                                           or not 0<=x<=1 for x in row):
            raise ValueError('Invalid candidate probabilities')
        if row!=sorted(row,reverse=True) or sum(row)>1+1e-8:
            raise ValueError('Use descending, mutually exclusive probabilities')
    feasible=[i for i,row in enumerate(pages) if row]
    feasible.sort(key=lambda i:-pages[i][0])
    inside=feasible[:len(pages)//2]
    rank=sorted(inside,key=lambda i:-sum(pages[i][1:3]) if policy=='mass' else pages[i][0])
    inspect=set(rank[:len(inside)//10])
    selected=set(inside)
    return ['inspect' if i in inspect else 'selected' if i in selected else 'defer'
            for i in range(len(pages))]

if __name__=='__main__':
    if len(sys.argv) not in (3,4):raise SystemExit('queue9.py INPUT.json OUTPUT.json [mass|low]')
    src,target=map(lambda s:Path(s).resolve(),sys.argv[1:3])
    if any(p.is_relative_to(Path(__file__).resolve().parent) for p in (src,target)):
        raise ValueError('Keep inputs and routing decisions outside this repository')
    result=route_batch(json.loads(src.read_text(encoding='utf-8-sig')),*sys.argv[3:])
    with target.open('x',encoding='utf8') as f:json.dump(result,f)
    print({name:result.count(name) for name in ('selected','inspect','defer')})
