"""Shared inputs and seller-disjoint folds for v2."""
from pathlib import Path
import json, numpy as np
from cohort import cohort
from ocr import key,image
from zipfile import ZipFile

def folds(rows,seed):
    groups=sorted({g for s,g,y in rows.values()})
    np.random.default_rng(seed).shuffle(groups)
    idx={g:i%5 for i,g in enumerate(groups)}
    return np.array([idx[rows[k][1]] for k in sorted(rows)])

def subset(root,n=64):
    return sorted(i for i,(s,g,y) in cohort(root).items() if s=="test")[:n]

def pages(root,ids):
    with ZipFile(root/"1_Images.zip") as z:
        names={key(n):n for n in z.namelist() if not n.endswith("/")}
        for i in ids:
            yield i,image(z.read(names[i]))

def words(root,i,folder="ocr"):
    return json.loads((root/folder/(i+".json")).read_text(encoding="utf-8"))["words"]
