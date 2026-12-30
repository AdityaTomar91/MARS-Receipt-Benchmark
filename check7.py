"""Aggregate arithmetic checks using the standard library. Never loads individual scores."""
from pathlib import Path
import math,json,sys
DOMAINS={'retail':'0.1','portugal':'0.1','writers':'0.02','tesseract':'0.1','pp5':'0.1'}
METHODS={'monitored','exact','matched','terminal','adaptive','pooled'}
SIZES=[50,100,200,400,800,1600]
def must(test):
    if not test:raise ValueError('v7 aggregate invariant failed')
def close(a,b):
    must(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10))
def verify(folder):
    def read(key):
        return json.loads((folder/(key+'.json')).read_text(encoding='utf8'))
    cohort={};count=0
    for name,target in DOMAINS.items():
        first=read(name+'-first');c=first['cohort'];cohort[name]=c['groups']
        must(c['groups']==c['pilot']+c['calibration']+c['check'])
        must(c['units']>=c['feasible']>=c['available']>=c['correct'])
        must(c['population_groups']==c['groups']-c['pilot'])
        alloc=read(name+'-allocations')
        budgets={'retail':{.1},'writers':{.01,.02,.03}}.get(name,{.05,.1,.2})
        must(set(first['first'])=={str(q) for q in budgets})
        for key,z in first['first'].items():
            must(z['grid_points']-z['entry_rank']==z['sequence']>0)
            methods=z['rules'];must(set(methods)==METHODS)
            must(methods['monitored']['index']>=methods['terminal']['index'])
            close(z['delta'],methods['monitored']['coverage']-methods['exact']['coverage'])
            for v in methods.values():
                must(0<=v['wrong']<=v['accepted']<=c['check_units'])
                must(0<=v['joint']<=v['coverage']+1e-10<=1+1e-8)
                if v['coverage']>0:close(v['risk'],v['joint']/v['coverage'])
                else:must(v['risk'] is None)
            a=alloc[key];u=a['rules'];must(set(u)==METHODS)
            close(a['delta'],u['monitored']['coverage']-u['exact']['coverage'])
            must(a['wins']+a['losses']<=1000)
            must(u['monitored']['coverage']>=u['terminal']['coverage']-1e-10)
            for v in u.values():
                must(0<=v['above']<=v['nonempty']<=v['issued']<=1000)
                must(0<=v['safe35']<=v['nonempty']-v['above'])
                must(v['nonempty']+v['zero_coverage']==1000)
                if v['nonempty']:
                    close(v['coverage'],v['conditional_coverage']*v['nonempty']/1000)
                    close(v['above']/v['nonempty'],v['check_exceedance'])
        p=read(name+'-power')
        must(p['trials']==2000 and p['groups']==c['population_groups'])
        close(float(target),p['q'])
        must(set(p['rules'])==(METHODS-{'adaptive'})|{'split'})
        count+=p['trials']*len(SIZES)
        for k,v in p['rules'].items():
            good=[]
            for n in SIZES:
                w=v['by_n'][str(n)]
                must(0<=w['unsafe']+w['safe35']<=w['issued_nonempty']<=2000)
                must(w['trials']==2000)
                must(0<=w['mean_valid_coverage']<=w['mean_coverage']+1e-10)
                must(w['unsafe']/2000<=w['unsafe_upper']<=1)
                passed=w['safe35']>=1600 and w['unsafe_upper']<=.05
                must(w['meets']==passed)
                if passed:good.append(n)
            must(v['required']==(min(good) if good else None))
        info=read(name+'-information');wt=read(name+'-weighting')
        must(len(info['reference'])==len(wt['profile'])==p['score_grid_length'])
        for u,v in zip(info['reference'],wt['profile']):
            close(u['coverage'],v['group_c']);close(u['risk'],v['group_r'])
            close(v['volume_r']-v['group_r'],v['signed_covariance_term'])
            must(u['information_all']+1e-9>=u['information_one'])
        m=info['sufficient']
        if m['one_draw'] is not None:must(m['all_records'] is not None and m['all_records']<=m['one_draw'])
        for n in SIZES:
            key=str(n);rule=p['rules']
            for k,series in p['paired'].items():
                m1=rule['monitored']['by_n'][key];m2=rule[k]['by_n'][key]
                close(m1['mean_coverage']-m2['mean_coverage'],series[key]['coverage'][0])
                close((m1['unsafe']-m2['unsafe'])/2000,series[key]['unsafe'][0])
                close((m1['safe35']-m2['safe35'])/2000,series[key]['safe35'][0])
            b=wt['iid']['balanced'][key];must(b['unsafe']==b['unsafe_own'])
    a=read('pp5-allocations')['paired_candidate']
    must(sum(a.values())==990)
    for method in ('pp5','tesseract'):
        must(a[method+'_only']+a['both']==read(method+'-first')['cohort']['available'])
    h=read('historical')
    must(h['customer_overlap']==h['invoice_overlap']==0)
    close(h['delta'],h['group_risk']-h['volume_risk'])
    close(h['volume_risk'],h['wrong']/h['accepted'])
    must(h['undefined']<5000)
    return dict(verified=True,groups_after_training=cohort,historical_customers=h['customers'],
                paired_size_trials=count,allocation_permutations=1000)
if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results-v7'))))
