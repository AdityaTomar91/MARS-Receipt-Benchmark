"""Regression tests for pilot separation, information, monitoring and the two sampling laws."""
import unittest
import numpy as np
from design7 import grid,Study,prefix,mixpath,factors
from weighting7 import risks,gaps,iid_counts
from power7 import paths,simulate,summarize
from information7 import optimize,information,kl,sufficient
from historical7 import stats

def fixture():
    g=np.repeat(np.arange(20),3)
    s=np.linspace(.55,.99,60)
    y=np.arange(60)%7==0
    return Study(g,s,y.astype(int),np.ones(60,bool),np.arange(4),np.arange(4,15),np.arange(15,20),{})
class V7Tests(unittest.TestCase):
    def test_released_arithmetic(self):
        from check7 import verify
        from pathlib import Path
        summary=verify(Path(__file__).resolve().parent/'results-v7')
        self.assertEqual(summary['paired_size_trials'],60000)
    def test_cutoff_for_unsafe_upper_limit(self):
        from power7 import upper
        self.assertLess(upper(82,2000),.05)
        self.assertGreater(upper(84,2000),.05)
    def test_no_check_in_path(self):
        d=fixture()
        x=Study(d.g,np.where(d.g>=4,0.,d.s),np.where(d.g>=4,1,d.y),d.gold,d.pilot,d.c,d.t,{})
        np.testing.assert_equal(x.cuts,d.cuts)
        self.assertEqual(d.path(.1),x.path(.1))
    def test_grid_ties(self):
        np.testing.assert_equal(grid(np.array([.7,.7,-np.inf]),np.ones(3)),[.7,0.])
    def test_monitor(self):
        a=np.ones((100,2));e=np.zeros_like(a);e[70:]=1
        log=mixpath(a,e,.10)
        ix,term=paths(*factors(a[None],e[None],.1),np.array([19,69,99]))
        np.testing.assert_equal(ix[0],[-1,1,1]);np.testing.assert_equal(term[0],[-1,1,-1])
        self.assertFalse(np.isnan(log).any())
        self.assertEqual(prefix(np.array([1,0,1])),0)
    def test_mixture_arithmetic(self):
        a=np.linspace(0,1,13)[:,None];e=a*.03
        x=(.1*a-e)/.9
        expected=(np.cumprod(1+.8*x,0)+np.cumprod(1+x,0))/2
        np.testing.assert_allclose(np.exp(mixpath(a,e,.1)),expected)
    def test_singletons(self):
        a=np.ones((100,1));e=np.zeros_like(a);e[:4]=1
        all_g,one,b=information(a,e,.1)
        self.assertAlmostEqual(b[0],.6,places=10)
        np.testing.assert_allclose(all_g,one)
        self.assertAlmostEqual(one[0],float(kl(.04,.1)))
    def test_boundary_projection(self):
        a=np.ones((8,1));e=a*.03
        all_g,one,b=information(a,e,.1)
        self.assertEqual(b[0],1)
        self.assertGreater(all_g[0],one[0])
        self.assertAlmostEqual(all_g[0],np.log(.97/.9))
        np.testing.assert_allclose(information(a,a*.2,.1)[0],0.)
    def test_random_information(self):
        rng=np.random.default_rng(117)
        a=rng.random((100,10));e=a*rng.random((100,10))*.12
        f,o,b=information(a,e,.1)
        self.assertTrue((f>=o).all())
        self.assertTrue((b<=1).all())
    def test_upper_order(self):
        a=np.ones((40,1));e=a*.01
        z=sufficient(a,e,.1,0)
        self.assertLessEqual(z['all_records'],z['one_draw'])
    def test_reversal(self):
        g=np.array([.12,.13]);v=np.array([.08,.11])
        self.assertEqual(gaps(g,v)[0],dict(rank=0,lower=.08,upper=.11))
        self.assertEqual(gaps(v,g),[])
    def test_independent_counts(self):
        c=np.array([.3,.7,1.]);j=np.array([.05,.1,.2])
        a,e=iid_counts(np.random.default_rng(0),c,j,100,2000)
        np.testing.assert_allclose(a.mean(0)/100,c,atol=.006)
        np.testing.assert_allclose(e.mean(0)/100,j,atol=.006)
        self.assertTrue(np.all(e<=a))
    def test_small_study(self):
        result=simulate(fixture(),.1,23,[10,50])
        m=result['rules']['monitored']['by_n']['50']
        t=result['rules']['terminal']['by_n']['50']
        self.assertGreaterEqual(m['mean_coverage'],t['mean_coverage'])
    def test_empty_groups(self):
        z=summarize(np.zeros(10),np.zeros(10),.1)
        self.assertEqual(z['unsafe'],0);self.assertFalse(z['meets'])
    def test_ratio(self):
        z=stats(np.array([100,1]),np.array([100,1]),np.array([0,1]))
        self.assertAlmostEqual(z['group_risk'],.5)
        self.assertAlmostEqual(z['volume_risk'],1/101)
if __name__=='__main__':unittest.main()
