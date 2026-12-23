import unittest
import csv
from pathlib import Path
import json
import numpy as np
from amounts2 import amount,spans,candidates
from cv2study import curve,ranked
from v2data import folds

class AuditTests(unittest.TestCase):
    def test_grouping_symbols(self):
        for text in ("1,234.56","1.234,56","1 234,56","1'234.56"):
            self.assertEqual(amount(text),123456)
        self.assertEqual(amount("123"),12300)
        self.assertEqual(amount("€9,5"),950)
        self.assertEqual(amount("(14.50)"),-1450)
        self.assertEqual(amount("-4,03"),-403)
        self.assertEqual(amount("4,03-"),-403)
        self.assertEqual(amount("RM11.20"),1120)
        for text in ("12/03/20","19%","12.34.56","15O.00","000123456"):
            self.assertIsNone(amount(text))

    def test_join(self):
        ws=[["12",[0,0,20,10],.95,1],[",",[24,0,26,10],.9,1],
            ["50",[29,0,42,10],.95,1]]
        self.assertIn(1250,candidates(ws)[0])
        ws[2][3]=2
        self.assertNotIn(1250,candidates(ws)[0])
        ws[2][3]=1
        ws[2][1]=[300,0,315,10]
        self.assertNotIn(1250,candidates(ws)[0])

    def test_fold_exclusion(self):
        groups={i:("unused",str(i//3),100) for i in range(60)}
        for seed in (2601,2602):
            part=folds(groups,seed)
            self.assertEqual(len(set(part)),5)
            for i in range(0,60,3):
                self.assertEqual(len(set(part[i:i+3])),1)

    def test_decomposition(self):
        class Toy:
            n=5
            gold=np.array([False,True,True,False,False])
        a=np.array([[1,1],[.8,0],[.7,1],[.5,1],[-np.inf,1]])
        c=curve(Toy(),a)
        self.assertEqual(c.shape,(4,5))
        np.testing.assert_allclose(c[2],[.6,2/3,1/3,0,1/3])
        np.testing.assert_allclose(c[0],[.2,1,0,1,0])
        np.testing.assert_allclose(c[:,1],c[:,2:].sum(axis=1))

    def test_transfer_curves(self):
        out=Path(__file__).parent/"results-v2"
        if not (out/"transfer.json").is_file():
            self.skipTest("Run transfer2 first")
        summaries=json.loads((out/"transfer.json").read_text())
        for source in ["ocr","paddle"]:
            for label in ["n","feasible","available","gained","lost"]:
                self.assertEqual(summaries[source][label]+summaries[source+"_remaining"][label],
                                 summaries[source+"_all"][label])
        counts={}
        with (out/"transfer-curves.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                src,name=row["source"],row["method"]
                s=summaries[src]
                k=int(row["accepted"])
                self.assertEqual(k,counts.get((src,name),0)+1)
                counts[src,name]=k
                errors=int(row["missing"])+int(row["choice_error"])
                self.assertAlmostEqual(k/s["n"],float(row["coverage"]),places=7)
                self.assertAlmostEqual(errors/k,float(row["risk"]),places=7)
                if k==s[name]["accepted"]:
                    self.assertEqual(errors,s[name]["errors"])
        for src,s in summaries.items():
            for name in ("choice","tree","ocr"):
                self.assertEqual(counts[src,name],s["feasible"])

    def test_replay_controls(self):
        path=Path(__file__).parent/"results-v2"
        o=json.loads((path/"odoo.json").read_text())
        t=json.loads((path/"tryton.json").read_text())
        for item in (t,o):
            for c in item["lookup"].values():
                self.assertEqual((c["posted"],c["unposted"]),(12,0))
        self.assertEqual(o["blind"]["posted"]["excess"],12)
        self.assertEqual(o["blind"]["draft"]["unposted"],12)
        self.assertEqual(sum(x["erp_warning_or_block"] for x in t["blind"].values()),36)
        worker=json.loads((path/"worker.json").read_text())
        summary=json.loads((path/"summary.json").read_text())
        self.assertEqual(worker["v2_replay"],summary["replay"])
        self.assertEqual(worker["sandbox"]["posted"],worker["sandbox"]["moves"])

    def test_aggregate_outputs(self):
        out=Path(__file__).parent/"results-v2"
        if not (out/"cross_validation.json").exists():
            self.skipTest("Run the evaluation first")
        r=json.loads((out/"cross_validation.json").read_text())
        self.assertEqual(r["n"],760)
        for m,s in r["metrics"].items():
            self.assertAlmostEqual(sum(s["area_parts"]),s["aurc"])
            self.assertTrue(0<=s["aurc"]<=1)
        pg=json.loads(Path(__file__).with_name("postgres.json").read_text())
        self.assertEqual(pg["cases"],pg["keyed"]["unique_posted_refs"])
        self.assertEqual(pg["keyed"]["duplicate_postings"],0)
        self.assertGreater(pg["blind"]["duplicate_postings"],0)
if __name__=="__main__":unittest.main()
