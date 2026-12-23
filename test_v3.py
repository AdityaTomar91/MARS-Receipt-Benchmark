import unittest, tempfile,csv,json
from pathlib import Path
import numpy as np
from areas3 import grounded,areas,split_curve
from risk3 import certify
from study3 import inner
from external3 import cord_target
from audit3 import kappa,read
from docile3 import evaluate_record
from vision3 import features,summarize
from extras3 import generation
from japan_parser3 import extended
class MethodTest(unittest.TestCase):
    def test_japanese_spans(self):
        a,b=extended([['￥２，４００'],['税込220円'],['35円'],['abc']],[600])
        self.assertEqual(a,{600,240000,3500})
        self.assertEqual(b,a|{22000})
    def test_generation_decomposition(self):
        z=[dict(token=x,verbal=None,consistency=x) for x in (.7,.3,.9,.5)]
        a=generation(['invalid','unsupported_wrong','supported_correct','supported_wrong'],z,[1,1,2,3],50)
        self.assertEqual(a['verbal'],{'scored':0})
        for metric in ['half','aurc','augrc']:
            v=a['token'][metric]
            self.assertAlmostEqual(v['risk'][0],sum(x[0] for k,x in v.items() if k!='risk'))
        self.assertAlmostEqual(a['token']['half']['risk'][0],.5)
        self.assertAlmostEqual(a['token']['augrc']['risk'][0],4.5/16)
    def test_race_conservation(self):
        p=Path(__file__).parent/'results-v3'/'race.json'
        v=json.loads(p.read_text())
        n=v['rounds_per_condition']
        for m in ('lookup','global_key','scoped_key'):
            for kind,d in v[m].items():
                expected=n*(2 if kind=='other_firm' else 1)
                self.assertEqual(d['inserted'],expected+d['excess']-d['missing'])
                self.assertEqual(sum(d.get(k,0) for k in ('inserted','reconciled','conflict','scope_collision')),2*n)
        self.assertEqual(v['scoped_key']['amendment']['conflict'],n)
        self.assertEqual(v['global_key']['other_firm']['missing'],n)
        self.assertEqual(v['scoped_key']['other_firm']['missing'],0)
    def test_area_identity(self):
        w=np.ones(5,dtype=int)
        a=np.array([[.2,1],[.8,0],[.5,1],[.1,1],[-np.inf,1]])
        g=np.array([False,True,True,False,False])
        raw=split_curve(g,a,w)
        self.assertEqual(raw.tolist(),[[0,0,0,0],[1,0,0,1],[2,1,0,1],[3,2,0,1]])
        u=areas(raw,5).reshape(3,4)
        np.testing.assert_allclose(u[:,0],u[:,1:].sum(1))
        self.assertAlmostEqual(u[1,0],4.5/25)
        self.assertEqual(u[2,0],.5)
    def test_reversal(self):
        # A is wrong on 1, B on 2 and 3. At rank 3 A wins, over the early prefixes B wins.
        a=np.array([[3.,1],[2.,0],[1.,0]])
        b=np.array([[3.,0],[2.,1],[1.,1]])
        def area(x):return areas(split_curve(np.ones(3,bool),x,np.ones(3,int)),3)
        self.assertGreater(area(a)[0],area(b)[0])
        self.assertLess(a[:,1].mean(),b[:,1].mean())
    def test_sample_multiplicity(self):
        x=np.array([[.5,1],[.5,0],[.2,0]])
        g=np.array([False,True,True])
        self.assertEqual(split_curve(g,x,np.array([2,1,0]),2).tolist(),[[1,0,1,0],[2,1,1,0]])
    def test_infeasible_answer_rejected(self):
        with self.assertRaises(ValueError):
            split_curve(np.zeros(2,bool),np.array([[1,0],[.2,1]]),np.ones(2,int))
    def test_certification(self):
        self.assertIsNone(certify(np.ones(28),np.zeros(28))[0])
        self.assertEqual(certify(np.ones(29),np.zeros(29))[0],0)
        self.assertIsNone(certify(np.zeros(60),np.zeros(60))[0])
        cut,trace=certify(np.r_[np.ones(40),np.full(20,.7)],np.r_[np.zeros(40),np.ones(20)])
        self.assertEqual(cut,.8)
        self.assertEqual(len(trace),2)
    def test_inner_separation(self):
        class D:g=np.array([i//3 for i in range(60)])
        mask=D.g<15
        seen=np.zeros(len(mask))
        for a,b in inner(D(),mask,13):
            self.assertFalse(set(D.g[a])&set(D.g[b]))
            self.assertTrue(np.all((a|b)==mask))
            seen+=b
        self.assertTrue(np.all(seen==mask))
    def test_target_policy(self):
        def f(a):return cord_target(json.dumps({'gt_parse':{'total':a}}))
        self.assertEqual(f([{'total_price':'Rp. 12.000'}]),(1200000,'ok'))
        self.assertEqual(f({'cashprice':'100'}),(None,'missing'))
        self.assertEqual(f([{},{}]),(None,'multiple'))
        self.assertEqual(f({'total_price':'unknown'}),(None,'unparseable'))
    def test_docile(self):
        label={'field_extractions':[dict(fieldtype='amount_total',text='13,60')],'metadata':{'page_count':1}}
        sample={'pages':[{'blocks':[{'lines':[{'words':[{'geometry':[[0,0],[.5,.4]],'value':'13.60'}]}]}]}]}
        self.assertEqual(evaluate_record(label,sample),'hit')
        label['field_extractions']*=2
        self.assertEqual(evaluate_record(label,sample),'absent_or_multiple')
    def test_agreement(self):
        self.assertAlmostEqual(kappa(list('aabb'),list('aaba'))['kappa'],.5)
        self.assertIsNone(kappa(['a'],['a'])['kappa'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'A.csv';p.write_text('case,reader,cause,document_type\nR001,A,,\n')
            with self.assertRaises(ValueError):read(p,'A',{'R001':0})
    def test_generation(self):
        self.assertEqual(grounded(None,100,[]),'invalid')
        self.assertEqual(grounded(100,100,[]),'unsupported_correct')
        self.assertEqual(grounded(100,50,[100]),'supported_wrong')
        r={'answer':'25.40','logprobs':[-1,-1],'verbal':'75','samples':['25.4','25.40','bad','1','40']}
        y,p=features(r)
        self.assertEqual((y,p['verbal'],p['consistency']),(2540,.75,.4))
        self.assertAlmostEqual(p['token'],np.exp(-1))
        r.update(verbal='105',logprobs=None)
        self.assertIsNone(features(r)[1]['verbal'])
    def test_published_protocol(self):
        p=Path(__file__).parent/'results-v3'/'cord.json'
        if not p.exists():return
        r=json.loads(p.read_text())
        self.assertEqual(r['source'],100)
        self.assertEqual(r['paddle']-r['tess'],r['gained']-r['lost'])
        self.assertEqual(r['decision'],'inconclusive' if r['eligible']<80 else 'met' if r['delta']>=.1 else 'not_met')
if __name__=='__main__':unittest.main()
