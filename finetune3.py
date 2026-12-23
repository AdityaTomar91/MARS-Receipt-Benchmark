"""Optional full-network LayoutLMv3 training on an authorized local GPU. No model uploads."""
from pathlib import Path
import sys,os
import numpy as np
from study3 import dataset,inner,objective,dump
from inputs3 import private
from areas3 import scores
from v2data import words,pages
GRID=(1.e-5,3.e-5)
def run(root,out):
    import torch
    from PIL import Image
    from tokenizers import Tokenizer
    from safetensors.torch import load_file
    from transformers import LayoutLMv3Config,LayoutLMv3ForTokenClassification
    if not torch.cuda.is_available():raise RuntimeError('Use an approved CUDA workstation')
    torch.set_num_threads(1)
    d=dataset(root,'paddle')
    cfg=LayoutLMv3Config.from_json_file(str(root/'lay-config.json'))
    state=load_file(str(root/'lay-model.safetensors'))
    state={k.replace('LayerNorm.gamma','LayerNorm.weight').replace('LayerNorm.beta','LayerNorm.bias'):v for k,v in state.items()}
    tok=Tokenizer.from_file(str(root/'lay-tokenizer.json'));tok.enable_truncation(max_length=512)
    tensors=[]
    for j,(i,im) in enumerate(pages(root,d.ids)):
        ws=words(root,i,'paddle')
        seq=tok.encode([a[0] for a in ws],is_pretokenized=True) if ws else tok.encode('')
        ids=np.array([-1 if a is None else a for a in seq.word_ids])
        # A subword can represent several joined spans. The loss is per distinct amount.
        pos=[np.flatnonzero(np.isin(ids,d.words[k])).tolist() for k in range(d.starts[j],d.starts[j+1])]
        boxes=np.clip([ws[v][1] if v!=-1 else [0]*4 for v in ids],0,1000)
        pix=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1.
        tensors.append((dict(input_ids=torch.tensor([seq.ids]),bbox=torch.tensor(boxes[None],dtype=torch.long),
               pixel_values=torch.tensor(pix.transpose(2,0,1)[None]),attention_mask=torch.ones(1,len(ids),dtype=torch.long)),pos))
    def fit(train,test,lr,seed):
        torch.manual_seed(seed)
        model=LayoutLMv3ForTokenClassification(cfg)
        model.load_state_dict(state,strict=True)
        model.requires_grad_(True)
        model.cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        def forward(j):
            inputs,pos=tensors[j]
            idx=[h for h,p in enumerate(pos) if p]
            if not idx:return None,None
            inputs={k:t.cuda() for k,t in inputs.items()}
            y=model(**inputs).logits[0]
            logodds=torch.logsumexp(y[:,7:],1)-torch.logsumexp(y[:,:7],1)
            return torch.stack([logodds[pos[k]].max() for k in idx]),d.starts[j]+np.array(idx)
        rng=np.random.default_rng(seed)
        model.train()
        indices=[j for j in np.flatnonzero(train) if any(tensors[j][1])]
        for epoch in range(3):
            rng.shuffle(indices)
            for b in range(0,len(indices),8):
                batch=indices[b:b+8]; opt.zero_grad(set_to_none=True)
                for j in batch:
                    z,k=forward(j)
                    target=torch.as_tensor(d.Y[k],device='cuda',dtype=z.dtype)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(z,target)
                    (loss/len(batch)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
        pred=np.zeros(len(d.map))
        model.eval()
        with torch.inference_mode():
            for j in np.flatnonzero(test):
                z,k=forward(j)
                if z is not None:pred[k]=z.sigmoid().cpu().numpy()
        return d.take(pred)
    arrays=[];tuned=[]
    for rep,part in enumerate(d.folds):
        ans=np.empty((d.n,2))
        for f in range(5):
            file=root/f'full-{rep}-{f}.npz'
            holdout=part==f
            if not file.exists():
                seed=31200+10*rep+f
                losses=np.zeros(2)
                for r,(tr,val) in enumerate(inner(d,~holdout,seed)):
                    for k,lr in enumerate(GRID):
                        losses[k]+=objective(fit(tr,val,lr,seed+100+r),val.astype(int))
                choice=int(losses.argmin())
                scores_fold=fit(~holdout,holdout,GRID[choice],seed+500)
                np.savez(file,pred=scores_fold[holdout],choice=choice)
            with np.load(file) as data:
                ans[holdout]=data['pred'];tuned.append(int(data['choice']))
        arrays.append(ans)
    np.savez(root/'full-v3.npz',pred=arrays)
    with np.load(root/'paddle-v3.npz') as other:
        result=scores(d,dict(choice=other['choice'],full=arrays),2000)
    dump(out/'full-cv.json',dict(search=tuned,estimates=result))
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
