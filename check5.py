"""Standard library public v5 integrity checks. Never opens receipts or private predictions."""
import sys,math,json
from pathlib import Path
def check(cond,msg):
    if not cond:raise ValueError(msg)
def near(a,b):
    check(math.isclose(a,b,abs_tol=1e-9),(a,b))
def verify(out):
    def read(name):
        return json.loads((out/(name+'.json')).read_text())
    r=read('domains')
    t=read('followup')
    check(set(r)=={'Portugal','Japan','CORD','SROIE'},'corpora')
    check(r['Japan']['met'] and t['Japan']['groups']==r['Japan']['check_groups'],'planned outcome')
    check(sum(r['Japan']['exclude'].values())+r['Japan']['n']==1151,'Japanese input')
    check(sum(r['SROIE']['exclude'].values())+r['SROIE']['n']==973,'SROIE input')
    for name,data in r.items():
        check(data['train']+data['cal_pages']+data['check_pages']==data['n'],name)
        check(data['groups']==sum(data[k] for k in ['trained_groups','cal_groups','check_groups']),name)
        counts=data['shortlist']
        check([counts[str(m)]['hits'] for m in (1,2,3,5)]==sorted(v['hits'] for v in counts.values()),'nested lists')
        check(counts['1']['half_missed']==data['pooled']['half_errors'],'half budget')
        check(counts['1']['floor_end']==data['pooled']['feasible']-counts['1']['hits'],'end')
    nets=read('networks')
    for v in nets['models'].values():
        a=v['ranking']['areas']
        for k in ['aurc','augrc','half']:
            near(a[k+'_risk'],sum(a[k+'_'+j] for j in ['floor','selection','choice']))
    for data in [*r.values(),t['Tesseract'],*[v['calibration'] for v in nets['models'].values()]]:
        for q,row in data['targets'].items():
            near(row['ceiling'],min(1.,data['check_recall']/(1-float(q))))
            for k,a in row['methods'].items():
                check(0<=a['errors']<=a['accept']<=data['check_pages'],'count')
                if not a['accept']:
                    check(a['risk'] is None and a['coverage']==0,'undefined risk')
                else:
                    near(a['joint'],a['risk']*a['coverage'])
                    near(a['share'],a['coverage']/row['ceiling'])
                    check(a['coverage']-a['joint']<=data['check_recall']+1e-9,'ceiling')
                    if k=='adaptive':check(1<=a['first_crossing']<=data['cal_groups'],'time')
    for panel,f in t['fields'].items():
        for k,v in f['risk'].items():
            b=r['CORD']['three_fields'][panel]['budgets'][k]
            check(b['documents']==v['n'] and v['floor']==b['oracle_unreachable'],'three-field oracle')
            check(sum(v[n] for n in ['floor','selection','wrong'])==v['errors']<=3*v['n'],'field accounting')
    iv=read('intervals')
    for part in ['fresh','original','replication']:
        for k,a in iv[part]['results'].items():
            check(all(a['joint']<=x<=1 for row in a['coverage'] for x in row),'joint interval')
    mix=read('correlation')['targets']
    check(mix['1.0']['unsafe']['page']>.05 and mix['1.0']['unsafe']['adaptive']<.05,'cluster stress')
    p=read('power')
    for v in p['targets'].values():
        for a in v['sequence'].values():
            near(a['mean_coverage'],.6*a['any']+.4*a['unsafe'])
        for b in ['safe','unsafe']:
            for z in v[b].values():
                check(z['adaptive']>=z['terminal'] and z['mixture_peak']>=z['mixture'],'sequential')
    for x in read('alarm').values():
        if isinstance(x,dict):check(list(x.values())==sorted(x.values()),'alarm cumulative')
    for lo in read('band').values():check(lo[1]<=lo[0]<=lo[2],'interval')
    for k,v in read('donut').items():
        check(v['n']==(95 if k=='all' else 47) and v['supported_correct']<=v['exact']<=v['valid']<=v['n'],'generation')
    return dict(corpora=len(r),calibration_groups=sum(v['cal_groups'] for v in r.values()),
        check_groups=sum(v['check_groups'] for v in r.values()),simulations_per_setting=p['reps'],
        fresh_interval_trials=iv['fresh']['reps'])
if __name__=='__main__':print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results-v5'))
