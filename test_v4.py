import unittest
import json,itertools
import numpy as np
from pathlib import Path
from risk4 import log_e,certify,aggregates
from stat4 import pairs,holm
from simulation4 import target,area
from models4 import topm,design
from cord4 import report,inside
from check4 import verify
from areas3 import areas
class TestRevision(unittest.TestCase):
    def test_all_pages(self):
        n,A,E=aggregates(np.array([0,0,0,1]),np.array([.95,.85,.9,.1]),np.array([1,0,0,1]))
        self.assertEqual(n.tolist(),[3,1])
        self.assertEqual(A[:,0].tolist(),[2,0])
        self.assertEqual(E[:,0].tolist(),[1,0])
        a=A/n[:,None];e=E/n[:,None]
        z=log_e(a,e,.1)
        # Duplicating all pages inside a seller gives no extra evidential weight.
        np.testing.assert_allclose(z,log_e((A*2)/(2*n[:,None]),(E*2)/(2*n[:,None]),.1))
    def test_boundary(self):
        t=.2
        x=np.ones((1,1))
        v=lambda p:float(np.exp(log_e(x,x*p,t)[0]))
        self.assertAlmostEqual((1-t)*v(0)+t*v(1),1.)
        self.assertAlmostEqual(float(np.exp(log_e(x*0,x*0,t)[0])),1.)
        with self.assertRaises(ValueError):log_e(x*0,x,t)
    def test_fixed_sequence(self):
        n=np.ones(100,int);A=np.ones((100,10));E=A*0
        cal=range(80);hold=range(80,100)
        self.assertEqual(certify(n,A,E,cal,hold,.1)['cut'],0.)
        E[:,1:]=1
        self.assertEqual(certify(n,A,E,cal,hold,.1)['cut'],.9)
        E[:,0]=1
        self.assertIsNone(certify(n,A,E,cal,hold,.1)['cut'])
        with self.assertRaises(ValueError):certify(n,A,E,cal,cal,.1)
    def test_holm(self):
        np.testing.assert_allclose(holm([.03,.02,.001,.8]),[.06,.06,.004,.8])
    def test_lexicon_exclusion(self):
        class D:
            X=np.zeros((4,17));map=np.arange(4);Y=np.array([0,1,1,1]);g=np.arange(4)
        row=np.arange(4);lex=(row,row*0,row)
        a=design(D,lex,np.ones(4))
        self.assertAlmostEqual(a[0,6],.8)
        self.assertAlmostEqual(a[1,6],.6)
        # With only two fitting occurrences, neither training feature can use the term.
        self.assertAlmostEqual(design(D,lex,np.array([1,1,0,0]))[1,6],0)
    def test_lists(self):
        class D:
            n=3;map=np.array([0,0,2]);Y=np.array([1,0,1]);starts=np.array([0,2,2,3])
        self.assertEqual(topm(D,np.array([.1,.7,.2]),1).tolist(),[False,False,True])
        self.assertEqual(topm(D,np.array([.1,.7,.2]),2).tolist(),[True,False,True])
    def test_location_and_chance(self):
        self.assertTrue(inside([0,0,20,20],[(9,9,11,11)]))
        self.assertFalse(inside([1,1,4,4],[(10,10,15,15)]))
        r=report([(10,{10,20},{10}),(20,{30},set())])
        self.assertEqual((r['localized'],r['any']),(1,1))
        self.assertEqual(r['permuted_target'],.5)
        self.assertEqual(r['uniform_list'],.5)
    def test_simulation(self):
        x=target()
        np.testing.assert_allclose(x[:,0],x[:,1:].sum(1))
        z=area(np.array([0,1,2,0,0]),np.array([[1,1,1,1,1],[2,0,1,1,1]]),5)
        np.testing.assert_allclose(z[:,:,0],z[:,:,1:].sum(2))
        self.assertAlmostEqual(z[0,1,1],.02)
        self.assertAlmostEqual(z[1,2,0],.25)
    def test_public(self):
        d=Path(__file__).parent/'results-v4'
        if (d/'cord-localization.json').is_file() and (d/'refits.json').is_file() and (d/'sroie.json').is_file() and (d/'cord-transcribed.json').is_file():
            self.assertEqual(verify(d)['pairs'],90)
if __name__=='__main__':unittest.main()
