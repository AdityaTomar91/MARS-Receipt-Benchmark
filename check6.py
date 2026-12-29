"""Offline consistency check of aggregate results. No source data or third-party imports."""
import json,math,sys
from pathlib import Path

def check(ok):
    if not ok:raise ValueError('v6 aggregate invariant failed')

def verify(folder):
    def get(name):
        def reject(x):raise ValueError(x)
        return json.loads((folder/(name+'.json')).read_text(),parse_constant=reject)
    summary={}
    for name in ('portugal','japan','writers'):
        d=get(name)
        check(d['repetitions']==1000 and d['groups']==d['cal']+d['check'])
        check(0<=d['right']<=d['available']<=d['feasible']<=d['pages'])
        check(d['check']<=d['check_pages']<=d['pages'])
        check(0<=d['check_g']<=1.000000001)
        workload=get('workload')[name]
        check(math.isclose(workload['check']['recall'],d['check_g'],abs_tol=1e-10))
        check(math.isclose(workload['all']['recall'],d['group_recall'],abs_tol=1e-10))
        for u in workload.values():
            check(0<=u['correct']<=u['recall']+1e-10 and u['recall']<=u['feasible']+1e-10)
            check(math.isclose(min(u['feasible'],u['correct']/.9),u['fixed_cap']))
            check(u['fixed_cap']<=u['candidate_cap']+1e-10)
        if name=='portugal':check((d['groups'],d['train_pages'],d['pages'],d['check_pages'])==(127,345,415,60))
        if name=='japan':check((d['groups'],d['train_pages'],d['pages'],d['check_pages'])==(970,143,990,353))
        if name=='writers':
            check(d['groups']>1000 and d['max_group']<=32)
            check(d['pages']+d['train_pages']+d['unmatched']+d['ambiguous']<=32*d['writer_folders'])
        for target in ['0.05','0.1','0.2']:
            m=d['main'][target];r=d['repeated'][target]
            check(math.isclose(m['ceiling'],min(1,d['check_g']/(1-float(target)))))
            check(set(m['rules'])==set(r['rules']))
            for key,v in m['rules'].items():
                c=v['coverage'];j=v['joint']
                check(0<=j<=c+1e-10 and c<=1+1e-10 and c-j<=d['check_g']+1e-10)
                check(0<=v['wrong']<=v['accepted']<=d['check_pages'])
                check(math.isclose(j/c,v['risk']) if c else v['risk'] is None)
                if m['ceiling']:check(math.isclose(c/m['ceiling'],v['share']))
                z=r['rules'][key]
                check(0<=z['exceeded']<=z['nonempty']<=z['issued']<=1000)
                check(0<=z['mean_coverage']<=z['nonempty']/1000+1e-10)
                check(math.isclose(z['exceed_fraction'],z['exceeded']/z['nonempty']) if z['nonempty'] else z['exceed_fraction'] is None)
            for key,x,y in [('adaptive_minus_one','adaptive','one'),('fixed_all_minus_one','fixed_all','fixed_one')]:
                z=r[key]
                check(z['wins']+z['losses']<=1000)
                check(math.isclose(z['mean'],r['rules'][x]['mean_coverage']-r['rules'][y]['mean_coverage'],abs_tol=1e-12))
        for stat in d['dependence'].values():
            g=stat['gain'];p=stat['pair']
            check(g['lower']-1e-10<=g['mean_gap']<=g['upper']+1e-10)
            check(math.isclose(g['log_all']-g['log_one'],g['mean_gap'],abs_tol=1e-10))
            if p['rho'] is not None:
                u=p['marginal'];check(math.isclose((p['joint']-u*u)/(u*(1-u)),p['rho']))
        summary[name]=d['groups']
    for key,n in [('simulation',400),('sensitivity',200)]:
        s=get(key)
        check(s['estimate']==get('portugal')['dependence']['0.0']['pair']['rho'])
        check(s['groups']==n and s['target']==.1 and s['acceptance']==.6)
        grid={0,.25,.5,.75,1,s['anchor']}
        check(len(s['rows'])==2*len(grid))
        check({(r['rho'],r['risk']) for r in s['rows']}=={(x,y) for x in grid for y in [.025,.105]})
        for row in s['rows']:
            c=row['counts']
            check(row['reps']==10000 and all(0<=x<=10000 for x in c.values()))
            if row['rho']==1:check(c['adaptive']==c['adaptive_one'] and c['fixed_one']==c['fixed_all'])
            for k,x,y in [('matched','fixed_all','fixed_one'),('all_exact','adaptive','one')]:
                a,b=row['paired_discordances'][k]
                check(a-b==c[x]-c[y] and a+b<=10000)
    v=get('vision')
    for domain in get('entry').values():
        for result in domain.values():
            check(0<=result['exceeded']<=result['nonempty']<=result['issued']<=1000)
    check(v['pages']==60 and all(0<=x<=60 for x in v.values()))
    for k in ('ascending_correct','descending_correct','blank_correct'):check(v[k]<=v['available'])
    j=get('japan');z=get('paired')
    for k,f in [('candidate','available'),('correct','right')]:
        check(sum(z[k].values())==j['pages'] and z[k]['image_only']+z[k]['both']==j[f])
    check(z['transcript']['check_pages']==j['check_pages'])
    return dict(verified=True,evaluation_groups=summary,vision_pages=v['pages'],simulations=2*len(s['rows'])*10000)

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results-v6'))))
