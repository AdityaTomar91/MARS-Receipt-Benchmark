"""UCI Online Retail. Customer-disjoint amount-band classification. No record export."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import io,sys,zipfile,json
import numpy as np
from inputs3 import private,digest
URL='https://archive.ics.uci.edu/static/public/352/online+retail.zip'
SHA='f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b'
def fetch(root):
    import requests
    f=root/'retail7.zip'
    if not f.exists():
        r=requests.get(URL,timeout=300);r.raise_for_status()
        tmp=f.with_suffix('.download');tmp.write_bytes(r.content)
        if digest(tmp)!=SHA:raise ValueError('Unexpected retail data')
        tmp.replace(f)
    if digest(f)!=SHA:raise ValueError('Retail data changed')
    return f
def extract(root):
    from openpyxl import load_workbook
    with zipfile.ZipFile(fetch(root)) as z:
        book=load_workbook(io.BytesIO(z.read('Online Retail.xlsx')),read_only=True,data_only=True)
    rows=book.worksheets[0].iter_rows(values_only=True)
    assert list(next(rows))==['InvoiceNo','StockCode','Description','Quantity','InvoiceDate','UnitPrice','CustomerID','Country']
    customers=defaultdict(set);items=defaultdict(list);retained=0
    for i,(invoice,stock,_,qty,dt,price,buyer,_) in enumerate(rows,1):
        if i%100000==0:print('parsed',i,flush=True)
        if invoice is None or buyer is None or str(invoice).lower().startswith('c'):continue
        invoice=str(invoice);customers[invoice].add(int(buyer))
        if price is None or price<=0 or qty is None or qty<=0:continue
        items[invoice].append((str(stock),int(qty),Decimal(str(price))*int(qty)))
        retained+=1
    book.close()
    assert i==541909
    data=[];y=[];buyer=[];excluded=0;lines=0
    for invoice in sorted(items):
        if len(customers[invoice])!=1:excluded+=1;continue
        L=items[invoice];q=[v[1] for v in L];lines+=len(L)
        data.append([len(q),sum(q),max(q),sum(q)/len(q),len({v[0] for v in L})])
        y.append(int(sum(v[2] for v in L)>=250))
        buyer.append(next(iter(customers[invoice])))
    g=np.unique(buyer,return_inverse=True)[1].ravel()
    print('invoices',len(g),'customers',len(np.unique(g)),flush=True)
    info=dict(source_lines=i,positive_lines=retained,excluded_invoices=excluded,used_lines=lines)
    np.savez(root/'basket7.npz',X=np.log1p(np.array(data,float)),y=y,g=g,info=json.dumps(info))
def fit(root):
    import lightgbm as lgb
    with np.load(root/'basket7.npz') as f:
        X,y,g=f['X'],f['y'],f['g'];info=json.loads(str(f['info']))
    order=np.random.default_rng(71001).permutation(np.unique(g));m=len(order)
    train,pilot,cal,check=np.split(order,[40*m//100,55*m//100,85*m//100])
    tr=np.isin(g,train)
    net=lgb.train(dict(objective='binary',num_leaves=15,learning_rate=.05,seed=71001,
                  deterministic=True,force_col_wise=True,num_threads=1,verbosity=-1),
                  lgb.Dataset(X[tr],label=y[tr]),num_boost_round=80)
    p=net.predict(X[~tr],num_threads=1)
    info.update(train_groups=len(train),train_pages=int(tr.sum()))
    np.savez(root/'retail7.npz',g=g[~tr],score=np.maximum(1-p,p),error=((p>=.5)!=y[~tr]).astype(int),
             pilot=pilot,cal=cal,check=check,info=json.dumps(info))
    print('Frozen customer split',list(map(len,[train,pilot,cal,check])),flush=True)
    return net
if __name__=='__main__':
    root=private(Path(sys.argv[1]));extract(root);fit(root)
