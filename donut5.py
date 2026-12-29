"""Local image-to-text Donut comparison using a fixed total-field prompt on CORD test."""
from pathlib import Path
import sys,io,json,re,math,unicodedata
import numpy as np
from PIL import Image,ImageOps
from amounts2 import amount
from external3 import files,cord_target
from inputs3 import private
from study3 import dump
def run(root,out):
    import torch
    from transformers import DonutProcessor,VisionEncoderDecoderModel
    torch.set_num_threads(2)
    cache=private(root/'cord-donut5')
    p=root/'donutfast'
    proc=DonutProcessor.from_pretrained(p,local_files_only=True)
    net=VisionEncoderDecoderModel.from_pretrained(p,local_files_only=True,weights_only=True).eval()
    prefix=proc.tokenizer('<s_cord-v2><s_total><s_total_price>',add_special_tokens=False,return_tensors='pt').input_ids
    end=proc.tokenizer.convert_tokens_to_ids('</s_total_price>')
    source=files(root,'cord')
    with torch.inference_mode():
        for j,b in enumerate(source.iter_batches(batch_size=1,columns=['image'],use_threads=False)):
            f=cache/f'{j:04}.json'
            if f.exists():continue
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(b.column(0)[0].as_py()['bytes']))).convert('RGB')
            pix=proc.image_processor(im,size={'height':640,'width':480},return_tensors='pt').pixel_values
            r=net.generate(pixel_values=pix,decoder_input_ids=prefix,eos_token_id=end,max_new_tokens=16,
                do_sample=False,num_beams=1,return_dict_in_generate=True,output_scores=True)
            tokens=r.sequences[0,-len(r.scores):]
            s=proc.tokenizer.decode(tokens,skip_special_tokens=False).split('<')[0].strip()
            x=amount(re.sub(r'^rp\.?\s*','',unicodedata.normalize('NFKC',s),flags=re.I))
            lp=np.mean([float(v[0].log_softmax(-1)[k]) for k,v in zip(tokens,r.scores)])
            tmp=f.with_suffix('.part')
            dump(tmp,[x,math.exp(lp)]);tmp.replace(f)
            print('Donut',j+1,flush=True)
    rows=[]
    for j,b in enumerate(source.iter_batches(batch_size=1,columns=['ground_truth'],use_threads=False)):
        y,_=cord_target(b.column(0)[0].as_py())
        if y is None:continue
        x,p=json.loads((cache/f'{j:04}.json').read_text())
        grounded=x in json.loads((root/'blind-cord'/f'{j:04}.json').read_text())['paddle_list']
        rows.append((p,x==y,x is not None,grounded))
    rows.sort(key=lambda z:-z[0])
    def group(r):
        return dict(n=len(r),exact=sum(v for _,v,_,_ in r),valid=sum(v for _,_,v,_ in r),
            supported=sum(v for _,_,_,v in r),supported_correct=sum(v and g for _,v,_,g in r))
    out.mkdir(exist_ok=True,parents=True)
    dump(out/'donut.json',dict(all=group(rows),half=group(rows[:len(rows)//2])))
if __name__=='__main__':run(private(Path(sys.argv[1])),Path(sys.argv[2]))
