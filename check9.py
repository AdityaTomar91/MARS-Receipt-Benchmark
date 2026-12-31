"""Offline arithmetic and consistency checks for the public v9 summary."""
import sys,math,json
from pathlib import Path

def require(v):
    if not v:raise ValueError('Inconsistent v9 results')
def near(x,y):
    require(math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-9))
def breakdown(row,checks,policy):
    """Partition selected errors by the first obstacle to ideal correction."""
    require(policy in ('mass','low') and checks>=0)
    errors,floor,extra,wrong=row['choice']['50']
    reach=row['opportunities']
    limit=min(checks,reach)
    parts=dict(absent=floor+extra,below_third=wrong-reach,
               over_budget=reach-limit,missed_by_queue=limit-row[policy],
               reached=row[policy])
    require(all(type(x) is int and x>=0 for x in parts.values()))
    require(sum(parts.values())==errors==row['errors'])
    return parts

def verify(folder):
    sizes={};B=0
    for i,name in enumerate(('portugal','sroie','japan','contrast')):
        o=json.loads((folder/(name+'.json')).read_text())
        n,k,h,r=o['pages'],o['k'],o['h'],o['repetitions']
        sizes[name]=n
        require(n//2==k and k//10==h and o['groups']<=n and len(r)==2)
        require(0<=o['available']<=o['feasible']<=n)
        require(len(o['folds'])==10 and all(len(j)==2 and min(j)>=0 and max(j)<6 for j in o['folds']))
        require(0<=o['zero_opportunity']<=o['bootstrap']==5000 and o['seed']==91001+i)
        B+=o['bootstrap']
        if i<3:require(o['adjusted'][0]<=o['interval'][0]<=o['interval'][1]<=o['adjusted'][1])
        else:require(o['adjusted'] is None)
        near(o['advantage'],sum(t['mass']-t['low'] for t in r)/(2*k))
        for u in r:
            a,b,c,d=(u[j] for j in ['top1_in','top3_in','top1_out','top3_out'])
            require(0<=a<=b<=k and 0<=c<=d<=o['feasible']-k and b+d<=o['available'])
            require(u['opportunities']==b-a and k-a==u['errors']==u['choice']['50'][0])
            require(u['oracle']==min(h,b-a))
            near(u['random'],h*(b-a)/k)
            for j in ['mass','low','random']:require(0<=u[j]<=u['oracle'])
            for j in ['mass','low']:breakdown(u,h,j)
            for f in [0,1,5,10]:
                # Exchange least useful selected pages for best deferred pages.
                q=k*f//100
                top=min(k,a+min(q,c));three=min(k,b+min(q,d))
                require(u['residual_with_swaps'][str(f)]==k-top-min(h,three-top))
            for kind in ['choice','tree']:
                for bgt in ['25','50','80','end']:
                    m=o['feasible'] if bgt=='end' else n*int(bgt)//100
                    err,forced,selection,choice=u[kind][bgt]
                    require(0<=err<=m and min(forced,selection,choice)>=0)
                    require(err==forced+selection+choice and forced==max(0,m-o['available']))
                for metric in ['aurc','augrc','half']:
                    scores=u[kind]['areas']
                    near(scores[metric+'_risk'],sum(scores[metric+'_'+part] for part in ['floor','selection','choice']))
                near(u[kind]['areas']['half_risk'],u[kind]['50'][0]/k)
                near(u[kind]['areas']['augrc_floor'],(o['feasible']-o['available'])**2/(2*n*n))
    require(sizes['portugal']==sizes['contrast'])
    return dict(verified=True,evaluation_pages=sum(sizes.values())-sizes['contrast'],
                image_streams=len(sizes),paired_group_resamples=B)

if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results-v9'))))
