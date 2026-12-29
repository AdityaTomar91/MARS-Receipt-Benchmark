"""Analytic checks, including explicit enumeration on tiny groups."""
import unittest,itertools
import numpy as np
from rules6 import score_boundary,hcp_threshold,correlation,csa,gain,permissive,gurram,scrc
from analysis6 import analyse,summary
from simulation6 import experiments
from tests5 import bet,last
from workload6 import ceilings

class GroupTests(unittest.TestCase):
    def test_fixed_cap(self):
        d=ceilings([0,1,1,1],np.ones(4),[1,0,0,0],[1,1,1,0])
        self.assertAlmostEqual(d['fixed_cap'],.5/.9)
        self.assertAlmostEqual(d['candidate_cap'],(5/6)/.9)
    def test_gap_identity(self):
        f=[np.array([1,1+.75/9,.25]),np.array([1+.75/9,.25])]
        all_paths=np.prod(list(itertools.product(*f)),axis=1)
        stat=gain(np.array([3,2]),np.array([2,2]),np.array([1,1]))
        self.assertAlmostEqual(np.mean(all_paths),np.exp(2*stat['log_all']))
        self.assertAlmostEqual(stat['mean_gap'],(np.log(all_paths.mean())-np.log(all_paths).mean())/2)
        self.assertLessEqual(stat['lower'],stat['mean_gap'])
        self.assertLessEqual(stat['mean_gap'],stat['upper'])
    def test_copied(self):
        v=experiments(np.random.default_rng(4),1,.1)
        for k in ('adaptive','fixed_all'):
            np.testing.assert_equal(v[k],v['adaptive_one' if k=='adaptive' else 'fixed_one'])
        self.assertAlmostEqual(gain(np.array([2,5]),np.array([2,5]),np.array([2,0]))['mean_gap'],0.)
    def test_pair(self):
        self.assertEqual(correlation(np.array([1]),np.array([0]))['undefined'],2000)
        self.assertEqual(correlation(np.array([2,3]),np.array([0,3]))['rho'],1.)
        self.assertEqual(correlation(np.array([2,2]),np.array([1,1]))['rho'],-1.)
    def test_grid(self):
        self.assertEqual(last([True,False,True]),0)
        self.assertEqual(permissive([True,False,True]),2)
        self.assertEqual(gurram(np.array([.02,.8,.001])),2)
        self.assertEqual(gurram(np.array([.02,.8,.3])),0)
    def test_score_ties(self):
        s=np.array([.9,.8,.8,.4,-np.inf]);e=np.array([0,1,1,0,1])
        for q in (.01,.2,.4,.7):
            h=score_boundary(s,e,q)
            for x in (.7,.8,.81,.99):
                self.assertEqual(x>h,1+sum(e[s>=x])<=q*(len(s)+1))
    def test_hcp(self):
        self.assertEqual(hcp_threshold(np.array([0,.1,.9]),np.array([1,.5,.5]),2,.5),.1)
        self.assertEqual(hcp_threshold(np.array([0,.1,.9]),np.array([1,.5,.5]),2,.1),np.inf)
    def test_small_vs_large(self):
        u=np.ones((5000,10));v=u*0
        for fn in (scrc,csa):
            self.assertEqual(fn(u[:10],v[:10],.1),-1)
            self.assertGreaterEqual(fn(u,v,.1),0)
            self.assertEqual(fn(u,u,.1),-1)
    def test_future(self):
        a=np.ones((30,1));e=np.zeros_like(a);b=bet(a,e,.1)
        e[20]=1
        np.testing.assert_equal(bet(a,e,.1)[:20],b[:20])
    def test_empty(self):
        x=summary([(0,0,0),(1,0,0)],.10)
        self.assertEqual(x['nonempty'],0);self.assertIsNone(x['exceed_fraction'])
        self.assertIsNone(x['median_risk'])
    def test_no_candidates(self):
        x=analyse('portugal',np.arange(50),np.full(50,-np.inf),np.ones(50,int),np.zeros(50),{},reps=2)
        for v in x['repeated']['0.1']['rules'].values():
            self.assertEqual(v['nonempty'],0)
if __name__=='__main__':unittest.main()
