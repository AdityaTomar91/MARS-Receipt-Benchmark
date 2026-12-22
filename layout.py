"""Run a frozen receipt model on seller-disjoint test documents only."""
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
from PIL import Image
from cohort import cohort
from ocr import image,key

def setup(root,threads):
    import os
    os.environ["OMP_THREAD_LIMIT"]=str(threads)
    import torch
    from tokenizers import Tokenizer
    from safetensors.torch import load_file
    from transformers import LayoutLMv3Config,LayoutLMv3ForTokenClassification
    torch.set_num_threads(threads)
    tok=Tokenizer.from_file(str(root/"lay-tokenizer.json"))
    tok.enable_truncation(max_length=512)
    config=LayoutLMv3Config.from_json_file(str(root/"lay-config.json"))
    model=LayoutLMv3ForTokenClassification(config)
    state=load_file(str(root/"lay-model.safetensors"))
    state={k.replace("LayerNorm.gamma","LayerNorm.weight").replace("LayerNorm.beta","LayerNorm.bias"):v
           for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    model.eval()
    labels=[i for i,v in config.id2label.items() if v in ("B-TOTAL","I-TOTAL")]
    assert len(labels)==2
    @torch.inference_mode()
    def predict(im,words):
        seq=tok.encode([w[0] for w in words],is_pretokenized=True)
        ids=seq.word_ids
        boxes=[words[i][1] if i is not None else [0,0,0,0] for i in ids]
        pix=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1
        out=model(input_ids=torch.tensor([seq.ids]),bbox=torch.tensor([boxes]),
                  attention_mask=torch.ones(1,len(ids),dtype=torch.long),
                  pixel_values=torch.from_numpy(pix.transpose(2,0,1)[None]))
        prob=out.logits.softmax(-1)[0,:,labels].sum(1).tolist()
        scores=[0.0]*len(words)
        for i,p in zip(ids,prob):
            if i is not None:
                scores[i]=max(scores[i],p)
        return scores,len(set(ids)-{None})<len(words)
    return predict

def run(root,threads):
    predict=setup(root,threads)
    folder=root/"layout"
    folder.mkdir(exist_ok=True)
    rows=cohort(root)
    with ZipFile(root/"1_Images.zip") as z:
        for n in sorted(z.namelist()):
            i=key(n)
            if i in rows and rows[i][0]=="test":
                path=folder/(i+".json")
                if path.exists():
                    continue
                words=json.loads((root/"ocr"/(i+".json")).read_text())["words"]
                im=image(z.read(n))
                t=perf_counter()
                scores,trunc=predict(im,words) if words else ([],False)
                record=dict(scores=scores,truncated=trunc,seconds=perf_counter()-t)
                path.write_text(json.dumps(record))
                print(len(list(folder.glob("*.json"))),flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--threads",type=int,default=3)
    opts=p.parse_args()
    run(opts.root,opts.threads)
