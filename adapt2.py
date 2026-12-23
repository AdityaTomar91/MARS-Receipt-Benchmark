"""Update checkpoint classifier rows on held-in sellers. Encoder weights are fixed."""
from cv2study import Data,report
from pathlib import Path
import sys,json
import numpy as np
from safetensors import safe_open
from scipy.special import softmax

def adapt(root,out):
    d=Data(root)
    with safe_open(str(root/"lay-model.safetensors"),framework="np") as f:
        W=f.get_tensor("classifier.weight").copy()
        b=f.get_tensor("classifier.bias").copy()
    X=np.zeros((len(d.map),W.shape[1]),np.float32)
    frozen=np.zeros(len(X))
    for j,i in enumerate(d.ids):
        with np.load(root/'vectors'/(i+'.npz')) as data:
            ids=data["ids"];x=data["x"];prob=data["prob"]
        for k in range(d.starts[j],d.starts[j+1]):
            # One representative subword per amount. Selection never uses the label.
            candidates=np.flatnonzero(np.isin(ids,d.words[k]))
            if len(candidates):
                pos=candidates[prob[candidates].argmax()]
                X[k]=x[pos];frozen[k]=prob[pos]
    # Optimize all nine classifier logits with binary total versus other cross entropy.
    # Backprop through logsumexp over BIO labels and apply mini-batch Adam updates.
    logits=[]
    valid=np.any(X!=0,axis=1)
    for rep,part in enumerate(d.folds):
        scores=np.zeros(len(X))
        for fold in range(5):
            test=(part[d.map]==fold)
            train=np.flatnonzero(valid & ~test)
            weights=np.vstack((W.T,b))
            z=np.hstack((X,np.ones((len(X),1),np.float32)))
            m=np.zeros_like(weights);v=m.copy()
            step=0
            rng=np.random.default_rng(761+rep*5+fold)
            for epoch in range(5):
                rng.shuffle(train)
                for start in range(0,len(train),128):
                    idx=train[start:start+128]
                    batch=z[idx]
                    values=batch@weights
                    delta=softmax(values,axis=1)
                    delta[:,:7]-=(1-d.Y[idx,None])*softmax(values[:,:7],axis=1)
                    delta[:,7:]-=d.Y[idx,None]*softmax(values[:,7:],axis=1)
                    grad=batch.T@delta/len(batch)
                    step+=1
                    m=.9*m+.1*grad;v=.999*v+.001*grad**2
                    weights-=.0007*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            pick=test&valid
            scores[pick]=softmax(z[pick]@weights,axis=1)[:,7:].sum(axis=1)
        logits.append(d.take(scores))
    summary=json.loads((out/"cross_validation.json").read_text())
    with np.load(root/"base_scores.npz") as saved:
        data={k:saved[k] for k in saved.files}
    data['layout_frozen']=[d.take(frozen)]*2
    data['layout_head']=logits
    summary['metrics']=report(d,data,root,out)
    summary["candidate_vectors_missing"]=int(sum(~valid))
    (out/'cross_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print("Finished head adaptation",flush=True)

if __name__=="__main__":adapt(Path(sys.argv[1]),Path(sys.argv[2]))
