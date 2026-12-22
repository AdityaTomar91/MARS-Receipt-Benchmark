"""Fast tests with artificial fixtures, no downloads."""
from pathlib import Path
import unittest
import json
from xml.etree import ElementTree
import numpy as np
from cohort import truth
from policy import money,features,probabilities,fit,decisions,conformal_quantile,gate
from evaluate import stress,costs,rank,bootstrap,proxy_orders

def words(*tokens):
    return [[t,[100*i,10,80+100*i,35],.9,"line"] for i,t in enumerate(tokens)]

class PolicyTests(unittest.TestCase):
    def test_amount(self):
        self.assertEqual(money("€1.234,56"),123456)
        self.assertEqual(money("12.34"),1234)
        self.assertEqual(money("0,00"),0)
        for token in ("24","1.123","2020-02-01","-12.00","1O.00","20%"):
            self.assertIsNone(money(token))

    def test_annotation(self):
        self.assertEqual(truth("7,1"),710)
        self.assertEqual(truth("8"),800)
        self.assertIsNone(truth("8.000"))
        self.assertIsNone(truth(""))

    def test_missing(self):
        ex=features(words("none"))
        self.assertEqual(decisions(ex,np.zeros(17),[0.]),{})
        self.assertEqual(probabilities(ex,np.zeros(17)).tolist(),[1.])

    def test_repeat(self):
        ex=features(words("TOTAL","7,00","7.00","9.00"))
        self.assertEqual(ex[0],[700,900])
        self.assertEqual(ex[2],[0,0,1])
        p=probabilities(ex,np.zeros(17))
        np.testing.assert_allclose(p,[1/3]*3)

    def test_training(self):
        ex=features(words("TOTAL","7,00","9,50"))
        w=fit([(ex,700)]*5+[(ex,100)],steps=100)
        d=decisions(ex,w,[0,.2,.9])
        self.assertEqual(d["layout"][0],950)
        self.assertEqual({d[k][0] for k in ("full","margin","observed")},{700})
        self.assertLess(d["full"][1],d["observed"][1])

    def test_threshold(self):
        self.assertEqual(conformal_quantile([.1]*8),1.)
        self.assertAlmostEqual(conformal_quantile([.1]*8+[.9]),.9)

    def test_orders(self):
        self.assertFalse(gate(100,None))
        outcomes=stress([dict(gold=100,prediction=100,error=0),dict(gold=100,prediction=115,error=1)])
        self.assertEqual(outcomes["stale_low"]["correct_blocked"],1)
        self.assertEqual(outcomes["amended_high"]["wrong_passed"],1)

    def test_cost(self):
        self.assertEqual(costs({"x":{"review":10,"errors":0}},10)[0]["methods"]["x"],5.5)

    def test_prior_uses_another_file(self):
        rec=[dict(id=1,group="a",gold=100),dict(id=2,group="a",gold=110),
             dict(id=3,group="b",gold=110)]
        accepted=[dict(id=i,prediction=110,error=0) for i in (2,3)]
        out=proxy_orders(rec,accepted)
        self.assertEqual(out["100"]["no_prior"],1)
        self.assertEqual(out["100"]["correct_blocked"],1)
        self.assertEqual(out["120"]["correct_passed"],1)

    def test_paired_bootstrap(self):
        rec=[dict(id=i,group=i//2,gold=100,d={"full":(100,.9),"ocr":(90,.8)}) for i in range(20)]
        ranks={m:rank(rec,m) for m in ("full","ocr")}
        self.assertEqual(bootstrap(ranks,rec,20)["full_minus"]["ocr"],[-1.,-1.])

    def test_workflow(self):
        p=Path(__file__).parent/"uipath"
        cfg=json.loads((p/"project.json").read_text())
        self.assertTrue(ElementTree.parse(p/cfg["main"]).getroot().tag.endswith("Activity"))

    def test_published_aggregates(self):
        path=Path(__file__).parent/"results.json"
        if not path.exists():
            self.skipTest("Generate results first")
        out=json.loads(path.read_text())
        self.assertEqual(out["split"]["test"]["documents"],219)
        for group in out["matched"].values():
            self.assertEqual(len(set(row["accepted"] for row in group.values())),1)
            for row in group.values():
                self.assertEqual(row["accepted"]+row["review"],219)
                self.assertLessEqual(row["errors"],row["accepted"])
        self.assertEqual(sum(out["simulated_orders"]["stale_low"].values()),109)
        erp=json.loads(path.with_name("erp.json").read_text())
        self.assertEqual(erp["cases"],erp["moves"])
        self.assertEqual(erp["cases"],erp["posted"])

if __name__=="__main__":
    unittest.main()
