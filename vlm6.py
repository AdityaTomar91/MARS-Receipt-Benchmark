"""Exploratory multiple-choice baseline, local weights and page outputs only."""
import sys,string,json
from pathlib import Path
import numpy as np
from inputs3 import private
from study3 import dataset,dump
from v2data import pages

def run(root,out):
    import torch
    from transformers import AutoProcessor,Idefics3ForConditionalGeneration
    from PIL import Image
    d=dataset(root,'paddle')
    tr=np.array([d.rows[i][0]=='train' for i in d.ids])
    ids=np.unique(d.g[~tr])
    test=ids[np.random.default_rng(41207).permutation(len(ids))[101:]]
    ix=np.flatnonzero(np.isin(d.g,test))
    assert len(ix)==60 and not tr[ix].any()
    fitted=d.fit(tr.astype(float),False)[0]
    baseline=d.take(fitted)
    torch.set_num_threads(1)
    local=dict(local_files_only=True,trust_remote_code=False)
    proc=AutoProcessor.from_pretrained(root/'smol',**local)
    net=Idefics3ForConditionalGeneration.from_pretrained(root/'smol',torch_dtype=torch.float32,**local).eval()
    proc.image_processor.do_image_splitting=False
    proc.image_processor.size={'longest_edge':512}
    labels=string.ascii_uppercase
    tokens=[proc.tokenizer.encode(c,add_special_tokens=False) for c in labels]
    assert all(len(a)==1 for a in tokens)
    keys=[a[0] for a in tokens]
    def choose(values,img):
        if not values:return None
        opts='\n'.join(f'{c}. {v/100:.2f}' for c,v in zip(labels,values))
        q='Select the final total due (TOTAL A PAGAR) on this receipt. Reply with only the letter of the correct amount.\n'+opts
        msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':q}]}]
        text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
        inputs=proc(text=text,images=[img],return_tensors='pt')
        with torch.inference_mode():
            logits=net(**inputs,use_cache=False).logits[0,-1,keys[:len(values)]]
        return int(values[int(logits.argmax())])
    cache=private(root/'smol6')
    totals=[]
    for j,(ident,img) in zip(ix,pages(root,[d.ids[i] for i in ix])):
        f=cache/f'{j}.json'
        values=sorted(d.examples[j][0])
        if len(values)>26:
            start,end=d.starts[j:j+2]
            scores=fitted[start:end]
            values=sorted(d.examples[j][0][k] for k in np.argsort(-scores,kind='stable')[:26])
        if not f.exists():
            dump(f,[choose(values,img),choose(values[::-1],img),choose(values,Image.new('RGB',img.size,'white'))])
        v,r,b=json.loads(f.read_text())
        y=d.rows[ident][2]
        totals.append([y in values,v==y,r==y,b==y,v!=r,v!=b,baseline[j,1]==0,len(values)>1,len(d.examples[j][0])>26])
        print('completed',len(totals),flush=True)
    names='available ascending_correct descending_correct blank_correct reversal_changes blank_changes choice_correct multiple truncated'.split()
    out.mkdir(exist_ok=True,parents=True)
    dump(out/'vision.json',dict(pages=len(ix),**dict(zip(names,np.sum(totals,0).tolist()))))
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
