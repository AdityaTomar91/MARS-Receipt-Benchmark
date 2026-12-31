"""Small exhaustive oracles, tie handling, and the public receipt audit."""
from itertools import combinations,product
from pathlib import Path
import unittest
import numpy as np
from queue9 import route_batch
from review9 import residual,route,order,trial
from check9 import verify
from fit9 import alternatives

class TestReview(unittest.TestCase):
    def test_exchange_bound(self):
        # States 2, 1 and 0 denote correct first choice, correct alternative and miss.
        # Check every eligible new subset and every shortlist inspection subset.
        for n in range(1,6):
            for state in product(range(3),repeat=n):
                for k in range(1,n+1):
                    best=np.full((k+1,k+1),k)
                    for picked in combinations(range(n),k):
                        used=sum(i>=k for i in picked)
                        for h in range(k+1):
                            for check in combinations(picked,h):
                                loss=sum(state[i]==0 or (state[i]==1 and i not in check) for i in picked)
                                best[used,h]=min(best[used,h],loss)
                    best=np.minimum.accumulate(best,axis=0)
                    a=sum(t==2 for t in state[:k]);b=sum(t>0 for t in state[:k])
                    c=sum(t==2 for t in state[k:]);d=sum(t>0 for t in state[k:])
                    for s,h in product(range(k+1),repeat=2):
                        self.assertEqual(residual(k,a,b,c,d,s,h),best[s,h])
    def test_invalid_counts(self):
        with self.assertRaises(ValueError):residual(3,2,1,0,2,0,3)
    def test_mass(self):
        class Pages:
            n=3
            map=np.array([0,0,0,0,2])
            starts=np.array([0,4,4,5])
            Y=np.array([0,0,0,1,1])
        mass,top=alternatives(Pages(),np.array([.4,.2,.1,.1,.5]))
        np.testing.assert_allclose(mass,[.3,0,0])
        np.testing.assert_equal(top,[False,False,True])
    def test_scores_only(self):
        rows=[[.7,.25]]+[[.6,.1]]*8+[[.51,.01]]+[[.3,.2]]*10
        low=route_batch(rows,'low');alt=route_batch(rows)
        self.assertEqual((alt.index('inspect'),low.index('inspect')),(0,9))
        self.assertEqual(low.count('defer'),10)
        scores=np.array([r[0] for r in rows]);mass=np.array([r[1] for r in rows])
        i=order(scores)
        for actual,ids in zip((alt,low),route(scores[i],mass[i],10,1)):
            self.assertEqual(actual.index('inspect'),int(i[ids[0]]))
    def test_empty_or_invalid(self):
        self.assertEqual(route_batch([[],[],[],[.5]]),['defer']*3+['selected'])
        self.assertEqual(route_batch([]),[])
        for row in [[float('nan')],[1.1],[.9,.4],[.3,.5],[-.2]]:
            with self.assertRaises(ValueError):route_batch([row])
    def test_stability(self):
        np.testing.assert_equal(order(np.array([.5,-np.inf,.7,.5])),[2,0,3])
        row=route_batch([[.5]]*20)
        self.assertEqual(row[0],'inspect')
        self.assertEqual(row.count('inspect'),1)
    def test_no_useful_alternative(self):
        result=trial(np.arange(10),np.ones((10,2)),np.zeros(10),np.zeros(10,bool),10)
        np.testing.assert_equal(result,[0,0,0,0,0,10])
    def test_public(self):
        self.assertEqual(verify(Path(__file__).with_name('results-v9'))['paired_group_resamples'],20000)
    def test_explanation(self):
        from explain9 import report
        s=list(report(Path(__file__).with_name('results-v9')))
        self.assertEqual(len(s),8)
        for i,r in enumerate(s):
            self.assertEqual(r['first_errors'],sum(r[x] for x in
                ('absent','below_third','over_budget','missed_by_queue','reached')))
        self.assertEqual([s[2][x] for x in ('absent','below_third','over_budget',
                                              'missed_by_queue','reached')],[30,9.5,8.5,30,17])
    def test_impossible_recovery(self):
        from check9 import breakdown
        row={'choice':{'50':[6,0,4,2]},'errors':6,'opportunities':3,'mass':2}
        with self.assertRaises(ValueError):breakdown(row,3,'mass')
if __name__=='__main__':unittest.main()
