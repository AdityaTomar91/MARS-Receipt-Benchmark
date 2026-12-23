"""Locale-aware numeric spans. A candidate is a hypothesis, not an approval."""
import re
import numpy as np
from policy import features,money,norm

def amount(text):
    t=text.upper().replace("−","-").replace("–","-").strip()
    t=re.sub(r"^(?:EUR|RM|USD|€|\$|=|:|\*)+|(?:EUR|USD|€|\$|:|\*)+$","",t).strip()
    negative=t.startswith("-") or t.endswith("-") or (t.startswith("(") and t.endswith(")"))
    if t.startswith("(") and t.endswith(")"):
        t=t[1:-1].strip()
    else:
        t=t[1:] if t.startswith(("-","+")) else t[:-1] if t.endswith("-") else t
    t=t.strip()
    m=re.fullmatch(r"([0-9]{1,7}|[0-9]{1,3}(?:[., '][0-9]{3}){1,2})(?:([.,])([0-9]{1,2}))?",t)
    if not m:return None
    separators=set(re.findall(r"\D",m[1]))
    if len(separators)>1 or m[2] in separators:return None
    value=int(re.sub(r"\D","",m[1]))*100+int((m[3] or "0").ljust(2,"0"))
    return -value if negative else value

def spans(ws):
    hits=[]
    for i,(t,b,p,line) in enumerate(ws):
        if len(t)>28:continue
        for n in range(1,min(5,len(ws)-i+1)):
            group=ws[i:i+n]
            if group[-1][3]!=line:break
            if n>1 and group[-1][1][0]-group[-2][1][2]>45:break
            parts=[w[0] for w in group]
            if n>1 and (not any(re.search(r"[.,]",x) for x in parts) and
                        not any(x in ("-","−","(",")") for x in parts) and
                        not all(len(x)==3 and x.isdigit() for x in parts[1:])):continue
            s=" ".join(parts)
            s=re.sub(r"\s*([.,])\s*",r"\1",s)
            v=amount(s)
            if v is None:continue
            box=[min(w[1][0] for w in group),min(w[1][1] for w in group),
                 max(w[1][2] for w in group),max(w[1][3] for w in group)]
            hits.append((v,i,i+n,box,min(w[2] for w in group),s))
    return hits

def candidates(ws):
    hits=spans(ws)
    vals=sorted(set(x[0] for x in hits))
    labels={}
    for t,b,c,l in ws:labels.setdefault(l,[]).append(norm(t))
    F=[]
    for v,i,end,(l,t,r,b),conf,s in hits:
        cues=labels[ws[i][3]]
        strong=any(x in ("total","totala","totalpagar","liquido","pagar","totalgeral") for x in cues)
        weak=any(x in ("eur","euros","valor","montante") for x in cues) or "€" in s
        tax=any(x in ("iva","imposto","base","taxa","subtotal","incidencia") for x in cues)
        cash=any(x in ("dinheiro","troco","entregue","numerario") for x in cues)
        card=any(x in ("multibanco","cartao","mb","pagamento","pago") for x in cues)
        nearby=any(norm(w[0]) in ("total","pagar") for w in ws[max(0,i-4):i])
        F.append([1,conf,l/1000,b/1000,(b-t)/40,(r-l)/100,strong,weak,tax,cash,card,nearby,
                  v==max(vals),min(sum(x[0]==v for x in hits)-1,3),
                  vals.index(v)/max(1,len(vals)-1),v==0,v%100==0])
    return (vals,np.array(F,float).reshape(-1,17),[vals.index(x[0]) for x in hits],[x[1] for x in hits])

def check(ws,y):
    old=features(ws)[0]
    new=candidates(ws)[0]
    return [int(y in old),int(y in new),len(old),len(new)]

def proxy(ws):
    tokens={norm(w[0]) for w in ws}
    invoice=bool(tokens.intersection({"fatura","factura","faturas","invoice"}))
    receipt=bool(tokens.intersection({"recibo","talão","talao","receipt"}))
    return "invoice_cue" if invoice and not receipt else "receipt_cue" if receipt and not invoice else "ambiguous"
