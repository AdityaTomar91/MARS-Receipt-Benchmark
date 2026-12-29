import math,unittest
import numpy as np
from pathlib import Path
from tests5 import bet,exact,hb,ceiling,evaluate,last,decisions
from monitor5 import monitor
from intervals5 import hull
from check5 import verify
class TestSellerRisk(unittest.TestCase):
    def test_bet_predictable(self):
        a=np.array([1.,.2,1.])
        e=np.array([0.,.2,1.])
        v=bet(a,e,.1)
        self.assertAlmostEqual(v[0],math.log1p(.75/9))
        self.assertAlmostEqual(v[1]-v[0],math.log1p(-.2*(1-1/4.1)))
        self.assertAlmostEqual(v[1],bet(a[:2],e[:2],.1)[1])
        with self.assertRaises(ValueError):bet(a,e+1,.1)
    def test_null_factor(self):
        for q in [.05,.1,.2]:
            for fn in [bet,monitor]:
                wealth=[np.exp(fn([1],[e],q)[0]) for e in [0,1]]
                self.assertAlmostEqual((1-q)*wealth[0]+q*wealth[1],1.)
    def test_first_failure(self):
        self.assertEqual(last([1,0,1]),0)
        self.assertEqual(last([0,1]),-1)
        self.assertEqual(last([1,1]),1)
    def test_bounds(self):
        self.assertTrue(hb(100,0.,.1));self.assertFalse(hb(100,10.,.1))
        self.assertFalse(exact(np.array([28]),np.array([0]),.1)[0])
        self.assertTrue(exact(np.array([29]),np.array([0]),.1)[0])
        self.assertAlmostEqual(ceiling(.45,.1),.5)
        self.assertEqual(ceiling(.99,.1),1.)
    def test_empty(self):
        v=np.zeros((12,10),int)
        r,_=decisions(np.ones(12,int),v,v,v,v,.05)
        self.assertTrue(all(i==-1 for i in r.values()))
    def test_split(self):
        g=np.arange(100);s=np.ones(100);e=np.zeros(100)
        with self.assertRaises(ValueError):evaluate(g,s,e,s,[1],[1])
        r=evaluate(g,s,e,s,np.arange(90),np.arange(90,100))
        self.assertEqual(r['targets']['0.1']['methods']['adaptive']['accept'],10)
    def test_monitor_direction(self):
        self.assertGreater(monitor([1],[1],.1)[0],0.)
        self.assertLess(monitor([1],[0],.1)[0],0.)
    def test_interval(self):
        a,b=hull(.1,.05,np.array([.03,.07,.8]),125)
        self.assertEqual(a,0.);self.assertGreater(b,.75)
    def test_release(self):
        out=Path(__file__).parent/'results-v5'
        if (out/'donut.json').exists():self.assertEqual(verify(out)['corpora'],4)
if __name__=='__main__':unittest.main()
