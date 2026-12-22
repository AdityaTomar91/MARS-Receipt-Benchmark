"""Frozen split. No amounts, supplier identities or page text are exported."""
import hashlib
import json
from decimal import Decimal
import re
from zipfile import ZipFile
from ocr import key

def truth(s):
    if not re.fullmatch(r"\d+([.,]\d{1,2})?",s):
        return None
    return int(100*Decimal(s.replace(",",".")))

def cohort(root):
    rows={}
    with ZipFile(root/"2_Annotations_Json.zip") as z:
        for n in sorted(z.namelist()):
            if n.endswith(".txt"):
                label=json.loads(z.read(n))
                seller=re.sub(r"\D","",label["nif_seller"])
                value=truth(label["total"])
                if len(seller)==9 and value is not None:
                    group=hashlib.sha256(("mars-v1/"+seller).encode()).hexdigest()
                    assert key(n) not in rows
                    rows[key(n)]=(group,value)
    groups=sorted({g for g,y in rows.values()})
    k=len(groups)
    split={g:("train" if i<k//2 else "cal" if i<7*k//10 else "test") for i,g in enumerate(groups)}
    return {i:(split[g],g,y) for i,(g,y) in rows.items()}
