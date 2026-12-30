"""Locked backward transport check. See PLAN-v7-historical.md for timing and scope."""
import datetime,io,zipfile,sys
from pathlib import Path
from decimal import Decimal
from collections import defaultdict
import numpy as np
from inputs3 import private,digest
import retail7
from design7 import load
from study3 import dump

URL='https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'
SHA='572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb'
def source(root):
    import requests
    path=root/'history7.zip'
    if not path.exists():
        r=requests.get(URL,timeout=360);r.raise_for_status()
        tmp=path.with_suffix('.part');tmp.write_bytes(r.content)
        if digest(tmp)!=SHA:raise ValueError('Download changed')
        tmp.replace(path)
    if digest(path)!=SHA:raise ValueError('Source changed')
    return path

def sheet(path):
    from openpyxl import load_workbook
    with zipfile.ZipFile(path) as z:
        name,=[n for n in z.namelist() if n.lower().endswith('.xlsx')]
        book=load_workbook(io.BytesIO(z.read(name)),read_only=True,data_only=True)
    rows=book.worksheets[0].iter_rows(values_only=True)
    head=next(rows)
    if head[1]!='StockCode' or head[3]!='Quantity' or head[4]!='InvoiceDate':
        raise ValueError('Unexpected fields')
    yield from rows
    book.close()
def invoice_id(s):
    return str(int(s)) if isinstance(s,(int,float)) else str(s).strip().upper()
def extract(root):
    recent=set();keys=set()
    for i,r in enumerate(sheet(retail7.fetch(root)),1):
        if r[6] is not None:recent.add(int(r[6]))
        keys.add(invoice_id(r[0]))
        if i%100000==0:print('reference',i,flush=True)
    if i!=541909:raise ValueError('Unexpected reference data')
    invoices=defaultdict(list);customers=defaultdict(set)
    eligible_lines=0
    start=datetime.datetime(2009,12,1);end=datetime.datetime(2010,12,1)
    for i,r in enumerate(sheet(source(root)),1):
        if i%100000==0:print('historical',i,flush=True)
        n,code,_,qty,dt,price,buyer=r[:7]
        if buyer is None or n is None or not start<=dt<end:continue
        k=invoice_id(n)
        if k.startswith('C'):continue
        customers[k].add(int(buyer))
        if price is None or price<=0 or qty is None or qty<=0:continue
        invoices[k].append((str(code),int(qty),Decimal(str(price))*int(qty)))
        eligible_lines+=1
    x=[];y=[];ids=[];skipped=0;overlap=0
    for k in sorted(invoices):
        if len(customers[k])!=1:skipped+=1;continue
        b=next(iter(customers[k]))
        if b in recent:overlap+=1;continue
        if k in keys:raise ValueError('Repeated invoice')
        items=invoices[k];qty=[t[1] for t in items]
        x.append([len(qty),sum(qty),max(qty),sum(qty)/len(qty),len({t[0] for t in items})])
        y.append(int(sum(t[2] for t in items)>=250));ids.append(b)
    assert not recent.intersection(ids)
    groups=np.unique(ids,return_inverse=True)[1].ravel()
    np.savez(root/'past7.npz',x=np.log1p(np.asarray(x,float)),y=y,g=groups,
             seen=overlap,ambiguous=skipped,lines=eligible_lines)
    print('Verified historical separation',len(y),len(set(ids)),flush=True)
def stats(n,A,E):
    a=A/n;e=E/n
    def ratio(a,e):
        return float(e.sum()/a.sum()) if a.sum()>0 else None
    rg,rv=ratio(a,e),ratio(A,E)
    rng=np.random.default_rng(71161);draw=[]
    for _ in range(50):
        ix=rng.integers(len(n),size=(100,len(n)))
        ga=a[ix].sum(1);ge=e[ix].sum(1)
        va=A[ix].sum(1);ve=E[ix].sum(1)
        use=ga>0
        draw.extend((ge[use]/ga[use]-ve[use]/va[use]).tolist())
    return dict(customers=len(n),invoices=int(n.sum()),singletons=int(sum(n==1)),
        accepted=int(A.sum()),wrong=int(E.sum()),group_coverage=float(a.mean()),
        volume_coverage=float(A.sum()/n.sum()),group_risk=rg,volume_risk=rv,
        delta=rg-rv if rg is not None else None,undefined=5000-len(draw),
        interval=np.quantile(draw,[.025,.975]).tolist() if draw else None)
def run(root,out):
    d=load(root,'retail')
    k=d.path(.10).start+11
    cut=d.cuts[k]
    # Reconstruct from the original training customers before loading historical data.
    net=retail7.fit(root)
    check=load(root,'retail')
    for x in ('s','y','g','pilot','c','t','cuts'):
        if not np.array_equal(getattr(d,x),getattr(check,x)):raise ValueError('Model replay mismatch')
    xfile=root/'past7.npz'
    if not xfile.exists():extract(root)
    with np.load(xfile) as z:
        p=net.predict(z['x'],num_threads=1);g=z['g']
        hit=np.maximum(p,1-p)>=cut;wrong=hit&((p>=.5)!=z['y'])
        obj=stats(np.bincount(g),np.bincount(g,hit),np.bincount(g,wrong))
        obj.update(seen_invoices_excluded=int(z['seen']),ambiguous=int(z['ambiguous']),
                   positive_lines=int(z['lines']),customer_overlap=0,invoice_overlap=0)
    dump(out/'historical.json',obj)
    print(obj,flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
