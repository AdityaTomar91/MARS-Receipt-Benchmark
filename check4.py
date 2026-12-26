"""Audit public summaries without access to images, seller IDs, scores or OCR models."""
import sys,json,math,itertools
from pathlib import Path
def check(flag,what):
    if not flag:raise ValueError(what)
def near(a,b):check(math.isclose(a,b,abs_tol=1e-9),(a,b))
def verify(out):
    def read(k):return json.loads((out/(k+'.json')).read_text())
    def split(v):
        for key in ('half','aurc','augrc'):
            for part in ('risk','floor','choice','selection'):
                x,lo,hi=v[key+'_'+part]
                check(lo<=hi and all(math.isfinite(v) for v in [x,lo,hi]),key)
            near(v[key+'_risk'][0],sum(v[key+'_'+s][0] for s in ('floor','selection','choice')))
    for name in ['paddle','ocr']:
        r=read(name+'-estimates')
        m=r['estimates']
        check(r['draws']>=1000 and r['n']==760 and r['groups']==253 and len(m)==19,'Cohort')
        for key,vals in m.items():
            split(vals)
            if key.endswith('-choice'):
                for t,z in vals.items():near(z[0],m[key[:-7]][t][0]-m['choice'][t][0])
            else:
                near(vals['augrc_floor'][0],.5*((r['attainable']-r['available'])/r['n'])**2)
        check(len({(a['a'],a['b']) for a in r['pairs']})==45,'Pairs')
        for pair in r['pairs']:
            def sign(k):
                diff=m[pair['a']][k+'_risk'][0]-m[pair['b']][k+'_risk'][0]
                return 0 if abs(diff)<1e-10 else 1 if diff>0 else -1
            for key,l,h in [('A_half','aurc','half'),('J_half','augrc','half'),('A_J','aurc','augrc')]:
                check(pair[key]['opposite']==(sign(l)*sign(h)==-1) and 0<=pair[key]['bootstrap']<=1,key)
        top=r['topm']
        near(top['top1'][1][0],m['choice']['half_risk'][0])
        for j in range(2):
            v=[top['top'+str(k)][j][0] for k in [1,2,3,5]]
            check(v==sorted(v,reverse=bool(j)),'Nested oracle recall')
    adj=sorted(read('holm'),key=lambda row: row['raw'])
    check(len(adj)==54,'Family')
    z=0
    for j,row in enumerate(adj):
        z=min(1,max(z,(54-j)*row['raw']))
        near(z,row['holm'])
    for ds in read('seller').values():
        check(ds['cal']+ds['test']==ds['sellers'],'Groups')
        for v in ds['targets'].values():
            p=v['primary']
            check(v['check_exceed']<=v['nonempty']<=v['certified']<=500,'Repeated splits')
            check((p['first_evalue']>=20)==(p['cut'] is not None),'First test')
            check(p['errors']<=p['accepted']<=p['check_pages'],'Check outcomes')
            if p['cut'] is None:check(p['coverage']==0 and p['risk'] is None,'Abstention')
    split(read('engine')['paddle_minus_tesseract'])
    refs=read('refits')
    check(refs['B']==1000,'Refits')
    for k,v in refs.items():
        if k!='B':split(v)
    for key in ['sroie','cord-transcribed']:
        r=read(key)
        check(sum(v['n'] for k,v in r.items() if k in ('train','test','validation'))==r['all']['n'],'External eligibility')
        if key=='sroie':
            check(r['test']['n']==347 and r['train']['n']==625,'SROIE split')
            check(r['identical_images']==7 and r['test_excluding_overlap']['n']==340,'SROIE overlap')
        else:
            check(sum(r[k]['source'] for k in ['train','validation','test'])==1000,'CORD input records')
            check(r['all']['n']==966,'CORD eligibility')
        for k,v in r.items():
            if not isinstance(v,dict):continue
            check(0<=v['available']<=v['feasible']<=v['n'],'Candidate counts')
            for t in ('half','aurc','augrc'):
                m=v['estimates']
                near(m[t+'_risk'],sum(m[t+'_'+s] for s in ('floor','selection','choice')))
            near(m['augrc_floor'],.5*((v['feasible']-v['available'])/v['n'])**2)
            h=v['n']//2
            near(m['half_floor'],max(h-v['available'],0)/h)
    c=read('cord-localization')['engines']
    check(c['paddle']['any']==90 and c['tess']['any']==43 and len(c)==9,'CORD controls')
    for key,v in c.items():
        check(0<=v['localized']<=v['any']<=v['pages']==95,key)
        if key in ['tess','auto','sparse','up','otsu']:check(v['localized']<=c['union']['localized'],'Union')
    check(read('simulation')['draws']==1000 and read('sequence-stress')['reps']==5000,'Simulation')
    return dict(engines=2,policies=10,pairs=90,holm_contrasts=54,refits=1000)
if __name__=='__main__':print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results-v4'))
