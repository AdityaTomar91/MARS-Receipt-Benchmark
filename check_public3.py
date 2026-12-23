"""Audit the released aggregates without downloading images or installing packages."""
from pathlib import Path
import csv,math,json,sys

def check(ok,what):
    if not ok:raise ValueError(what)
def equal(a,b):
    check(math.isclose(a,b,abs_tol=2e-10),(a,b))
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def intervals(est):
    for metric in ('aurc','augrc','half'):
        for suffix in ('risk','floor','selection','choice'):
            x,lo,hi=est[metric+'_'+suffix]
            check(math.isfinite(x) and math.isfinite(lo) and math.isfinite(hi) and lo<=hi,'Invalid interval')
        equal(est[metric+'_risk'][0],sum(est[metric+'_'+k][0] for k in ('floor','selection','choice')))
def run(d):
    z=read(d/'cord.json')
    check(z['source']==100 and sum(z['labels'].values())==100,'CORD count')
    check(z['eligible']==z['labels']['ok'],'CORD exclusions')
    check(z['paddle']-z['tess']==z['gained']-z['lost'],'Discordant outcomes')
    equal(z['delta'],(z['gained']-z['lost'])/z['eligible'])
    check(z['decision']==('inconclusive' if z['eligible']<80 else 'met' if z['delta']>=.10 else 'not_met'),'Margin')
    checked=0;common=[]
    for engine in ('paddle','ocr'):
        q=read(d/(engine+'-cv.json'))
        n=q['n'];h=q['feasible'];g=q['available']
        check(n==760 and q['sellers']==253 and q['bootstrap']>=1000,'Unexpected cohort')
        rows={}
        with (d/(engine+'-curve.csv')).open(newline='') as f:
            for line in csv.DictReader(f):
                rows.setdefault(line['policy'],[]).append(line)
        check(set(rows)=={'choice','numeric','margin','ocr','rule','tree','adapted','frozen'},'Policy coverage')
        common.append(rows['choice'])
        for m,a in rows.items():
            check(len(a)==h,'Length')
            est=q['estimates'][m]
            intervals(est)
            prev=0
            for k,r in enumerate(a,1):
                check(int(r['accepted'])==k,'Prefix order')
                equal(float(r['coverage']),k/n)
                equal(float(r['floor']),max(0,k-g)/k)
                equal(float(r['risk']),sum(float(r[key]) for key in ['floor','selection','choice']))
                equal(float(r['generalized_risk']),float(r['risk'])*k/n)
                curr=float(r['risk'])*k
                check(-1e-9<=curr-prev<=1+1e-9,'Impossible additional error')
                prev=curr;checked+=1
            for key in ('risk','floor','selection','choice'):
                y=[float(r[key]) for r in a]
                equal(est['half_'+key][0],y[n//2-1])
                equal(est['aurc_'+key][0],sum(y)/h)
                equal(est['augrc_'+key][0],(sum(k*v for k,v in enumerate(y,1))-.5*h*y[-1])/n**2)
            equal(est['augrc_floor'][0],max(0,h-g)**2/(2*n*n))
            if m!='choice':
                diff=q['estimates'][m+'-choice']
                intervals(diff)
                for k,v in diff.items():equal(v[0],est[k][0]-q['estimates']['choice'][k][0])
    language=read(d/'language.json')
    pp=read(d/'paddle-cv.json')['estimates']['choice']
    for key in ('original','without_six_cues','difference'):intervals(language[key])
    for metric,v in language['original'].items():
        equal(v[0],pp[metric][0])
        equal(language['difference'][metric][0],language['without_six_cues'][metric][0]-v[0])
    delta=read(d/'engine-contrast.json')
    k=min(map(len,common));check(k==delta['common_k'],'Common endpoint')
    intervals(delta['paddle_minus_tesseract'])
    for key in ('risk','floor','selection','choice'):
        vals=[float(x[key])-float(y[key]) for x,y in zip(*common)]
        equal(delta['paddle_minus_tesseract']['aurc_'+key][0],sum(vals)/k)
        equal(delta['paddle_minus_tesseract']['augrc_'+key][0],(sum(i*v for i,v in enumerate(vals,1))-.5*k*vals[-1])/n**2)
    ref=read(d/'refit.json')
    check(ref['B']>=1000 and not ref['retuned'],'Refit specification')
    intervals(ref['tree_minus_choice'])
    for tag,v in read(d/'ltt.json').items():
        last=None
        for i,r in enumerate(v['history']):
            n=r['n'];e=r['errors']
            equal(r['p'],sum(math.comb(n,j)*.1**j*.9**(n-j) for j in range(e+1)))
            if r['p']<=.05:last=r['cut']
            else:check(i==len(v['history'])-1,'Fixed-sequence stopping')
        check(v['threshold']==last and 0<=v['errors']<=v['accepted']<=v['test'],tag)
        if last is None:check(v['accepted']==0,'Unsupported certificate')
    m=read(d/'modern.json')
    check(m['n']==64 and m['available']['pp5']-m['available']['paddle']==m['gained']-m['lost'],'Mobile panel')
    gen=read(d/'generation-smol.json')
    check(sum(gen['outcomes'].values())==gen['n'],'Generation outcomes')
    for method,z in read(d/'areas-smol.json')['areas'].items():
        check(z['scored']==gen[method]['scored'],'Confidence missingness')
        if not z['scored']:continue
        equal(z['aurc']['risk'][0],gen[method]['aurc_invalid_as_error'])
        for key in ['aurc','augrc','half']:
            equal(z[key]['risk'][0],sum(v[0] for k,v in z[key].items() if k!='risk'))
    r=read(d/'race.json')
    for policy in ('lookup','global_key','scoped_key'):
        for kind,v in r[policy].items():
            expected=r['rounds_per_condition']*(2 if kind=='other_firm' else 1)
            check(v['inserted']==expected+v['excess']-v['missing'],'Database conservation')
    print('Passed public replay of',checked,'prefixes, paired areas, CORD margin, calibration, generation and race controls.')
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results-v3')
