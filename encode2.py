"""Cache the frozen encoder output. Train the actual classification layer per fold separately."""
from pathlib import Path
import sys,os
os.environ["OMP_THREAD_LIMIT"]="1"
from v2data import cohort,words,pages
import numpy as np
from PIL import Image
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
from transformers import LayoutLMv3Config,LayoutLMv3ForTokenClassification
def run(root):
    torch.set_num_threads(1)
    cache=root/"vectors"
    cache.mkdir(exist_ok=True)
    cfg=LayoutLMv3Config.from_json_file(str(root/"lay-config.json"))
    tok=Tokenizer.from_file(str(root/"lay-tokenizer.json"))
    tok.enable_truncation(max_length=512)
    model=LayoutLMv3ForTokenClassification(cfg)
    state=load_file(str(root/"lay-model.safetensors"))
    model.load_state_dict({k.replace("LayerNorm.gamma","LayerNorm.weight").replace("LayerNorm.beta","LayerNorm.bias"):v for k,v in state.items()},strict=True)
    model.eval()
    print(model.classifier,flush=True)
    rows=cohort(root)
    todo=[i for i in sorted(rows,key=lambda k: (rows[k][0]=="cal",k)) if not (cache/(i+".npz")).exists()]
    with torch.inference_mode():
        for j,(i,im) in enumerate(pages(root,todo)):
            ws=words(root,i)
            seq=tok.encode([w[0] for w in ws],is_pretokenized=True)
            ids=seq.word_ids
            boxes=[ws[k][1] if k is not None else [0]*4 for k in ids]
            pix=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1
            out=model.layoutlmv3(input_ids=torch.tensor([seq.ids]),bbox=torch.tensor([boxes]),attention_mask=torch.ones(1,len(ids),dtype=torch.long),pixel_values=torch.from_numpy(pix.transpose(2,0,1)[None]))
            x=out.last_hidden_state[0,:len(ids)]
            if hasattr(model.classifier,"dense"):
                x=torch.tanh(model.classifier.dense(x))
                layer=model.classifier.out_proj
            else:
                layer=model.classifier
            scores=layer(x).softmax(-1)[:,[7,8]].sum(1).numpy()
            np.savez(cache/(i+".npz"),ids=[-1 if k is None else k for k in ids],x=x.numpy().astype(np.float16),prob=scores)
            if j%10==0:print(j+1,flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
