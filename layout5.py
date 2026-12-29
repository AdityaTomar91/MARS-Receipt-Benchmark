"""One fixed full-network fine-tune on Portuguese data with low-memory CPU SGD."""
from pathlib import Path
import sys,time,json
import numpy as np
from study3 import dataset,dump
from inputs3 import private
from v2data import pages,words

def run(root):
    import torch
    from PIL import Image
    from transformers import LayoutLMv3Config,LayoutLMv3ForTokenClassification
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    torch.set_num_threads(2)
    torch.manual_seed(50313)
    d=dataset(root,'paddle')
    path=private(root/'layout5')
    train=[i for i in d.ids if d.rows[i][0]=='train']
    test=[i for i in d.ids if d.rows[i][0]!='train']
    assert not {d.rows[i][1] for i in train}&{d.rows[i][1] for i in test}
    tok=Tokenizer.from_file(str(root/'lay-tokenizer.json'))
    tok.enable_truncation(max_length=256)
    cfg=LayoutLMv3Config.from_json_file(str(root/'lay-config.json'))
    model=LayoutLMv3ForTokenClassification(cfg)
    ckpt=path/'epoch.pt'
    def load():
        if ckpt.exists():
            return torch.load(ckpt,weights_only=True,map_location='cpu',mmap=True)
        return {k.replace('LayerNorm.gamma','LayerNorm.weight').replace('LayerNorm.beta','LayerNorm.bias'):v
            for k,v in load_file(str(root/'lay-model.safetensors')).items()}
    model.load_state_dict(load(),strict=True)
    model.requires_grad_(True)
    print('parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    def step(i,im):
        j=d.ids.index(i)
        ws=words(root,i,'paddle')
        seq=tok.encode([w[0] for w in ws],is_pretokenized=True) if ws else tok.encode('')
        ids=np.array([k if k is not None else -1 for k in seq.word_ids])
        boxes=np.clip([ws[v][1] if v!=-1 else [0]*4 for v in ids],0,1000)
        pos={k:np.flatnonzero(np.isin(ids,d.words[k])).tolist() for k in range(d.starts[j],d.starts[j+1])}
        ix=[k for k,v in pos.items() if v]
        if not ix:return None,ix
        pix=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1
        logits=model(input_ids=torch.tensor([seq.ids]),bbox=torch.tensor(boxes[None],dtype=torch.long),
            pixel_values=torch.from_numpy(pix.transpose(2,0,1)[None]),attention_mask=torch.ones(1,len(ids),dtype=torch.long)).logits[0]
        z=logits[:,7:].logsumexp(1)-logits[:,:7].logsumexp(1)
        return torch.stack([z[pos[k]].max() for k in ix]),ix
    if not ckpt.exists():
        model.train()
        opt=torch.optim.SGD(model.parameters(),lr=.0005,foreach=False)
        np.random.default_rng(50313).shuffle(train)
        n=0
        for b in range(0,len(train),8):
            batch=train[b:b+8]
            opt.zero_grad(set_to_none=True)
            for i,im in pages(root,batch):
                z,k=step(i,im)
                if z is None:continue
                loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.as_tensor(d.Y[k],dtype=z.dtype))
                (loss/len(batch)).backward()
                n+=1
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            print('training',b+len(batch),n,flush=True)
        opt.zero_grad(set_to_none=True)
        tmp=path/'epoch.part'
        torch.save(model.state_dict(),tmp)
        dump(path/'info.json',dict(training=len(train),usable=n,parameters=sum(p.numel() for p in model.parameters())))
        tmp.replace(ckpt)
    model.eval()
    with torch.inference_mode():
        todo=[i for i in test if not (path/(i+'.json')).exists()]
        for j,(i,im) in enumerate(pages(root,todo)):
            z,k=step(i,im)
            scores=np.zeros(d.starts[d.ids.index(i)+1]-d.starts[d.ids.index(i)])
            if z is not None:scores[np.array(k)-d.starts[d.ids.index(i)]]=z.sigmoid().numpy()
            tmp=path/'pred.tmp'
            dump(tmp,scores.tolist());tmp.replace(path/(i+'.json'))
            if j%10==0:print('scored',j+1,len(todo),flush=True)
if __name__=='__main__':run(private(Path(sys.argv[1])))
