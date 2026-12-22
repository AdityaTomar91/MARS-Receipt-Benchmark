"""Candidate generation and conditional choice model. All money is integer cents."""
import re
import unicodedata
import numpy as np

def money(token):
    # One decimal separator plus exactly two trailing digits. No cross-word joins.
    cleaned=re.sub(r"^[€$=:*()]+|[€$*:()]+$","",token.strip())
    m=re.fullmatch(r"(\d{1,7}|\d{1,3}(?:[.,]\d{3})+)[.,](\d\d)",cleaned)
    if not m:
        return None
    return 100*int(re.sub(r"\D","",m[1]))+int(m[2])

def norm(s):
    return re.sub("[^a-z]","",unicodedata.normalize("NFKD",s.lower()))

def features(words):
    hits=[(k,money(w[0])) for k,w in enumerate(words) if money(w[0]) is not None]
    vals=sorted(set(v for k,v in hits))
    lines={}
    for token,_,_,line in words:
        lines.setdefault(line,[]).append(norm(token))
    if not hits:
        return [],np.zeros((0,17)),[],[]
    freq={v:sum(x==v for _,x in hits) for v in vals}
    rows=[]
    for k,v in hits:
        text,(l,t,r,b),conf,line=words[k]
        cues=lines[line]
        strong=any(x in ("total","totala","totalpagar","liquido","pagar","totalgeral") for x in cues)
        weak=any(x in ("eur","euros","valor","montante") for x in cues) or "€" in text
        tax=any(x in ("iva","imposto","base","taxa","subtotal","incidencia") for x in cues)
        cash=any(x in ("dinheiro","troco","entregue","numerario") for x in cues)
        card=any(x in ("multibanco","cartao","mb","pagamento","pago") for x in cues)
        nearby=any(norm(w[0]) in ("total","pagar") for w in words[max(0,k-4):k])
        rows.append([1,conf,l/1000,b/1000,(b-t)/40,(r-l)/100,
                     strong,weak,tax,cash,card,nearby,v==max(vals),min(freq[v]-1,3),
                     vals.index(v)/max(1,len(vals)-1),v==0,v%100==0])
    return vals,np.asarray(rows,dtype=float),[vals.index(v) for k,v in hits],[k for k,v in hits]

def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def fit(data,steps=500):
    # Distinct amount alternatives use featurewise max pooling across occurrences.
    # A zero-vector outside option represents every unobserved gold total.
    n=len(data)
    width=max(len(ex[0]) for ex,y in data)+1
    X=np.zeros((n,width,17))
    mask=np.full((n,width),-np.inf)
    gold=np.zeros((n,width))
    for j,((vals,F,groups,_),y) in enumerate(data):
        mask[j,:len(vals)+1]=0
        gold[j,1+vals.index(y) if y in vals else 0]=1
        for k in range(len(vals)):
            X[j,k+1]=F[np.array(groups)==k].max(axis=0)
    w=np.zeros(17)
    m=np.zeros_like(w)
    v=np.zeros_like(w)
    for step in range(1,steps+1):
        diff=softmax(X@w+mask)-gold
        grad=np.einsum("ij,ijk->k",diff,X)/n+0.003*w
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        w-=.05*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return w

def probabilities(ex,w):
    vals,F,groups,_=ex
    return softmax(np.array([0.]+[F[np.array(groups)==k].max(axis=0)@w for k in range(len(vals))]))

def decisions(ex,w,layout):
    vals,F,groups,indices=ex
    if not vals:
        return {}
    rule=4*F[:,6]+F[:,7]-3*F[:,8]-2*F[:,9]+F[:,3]+F[:,2]
    j=int(rule.argmax())
    cue=vals[groups[j]]
    i=max(range(len(indices)),key=lambda x:layout[indices[x]])
    p=probabilities(ex,w)
    best=int(p[1:].argmax()+1)
    y=vals[best-1]
    return dict(ocr=(cue,F[j,1]),rule=(cue,rule[j]),
                layout=(vals[groups[i]],layout[indices[i]]),
                observed=(y,p[best]/p[1:].sum()),
                margin=(y,p[best]-np.delete(p,best).max()),
                full=(y,p[best]))

def conformal_quantile(scores,alpha=.1):
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    return sorted(scores)[k-1] if k<=len(scores) else 1.

def gate(value,limit):
    return limit is not None and value<=limit
