"""Small, fixed, offline image-to-number transfer comparison. No raw output is released."""
from pathlib import Path
from v2data import cohort,subset,pages
from amounts2 import amount
import torch,sys,json,re,time,os,math
torch.set_num_threads(1)

def run(root,kind):
    folder=root/('test_'+kind)
    folder.mkdir(exist_ok=True)
    ids=subset(root,16)
    truth=cohort(root)
    if kind=="smol":
        from transformers import AutoProcessor,Idefics3ForConditionalGeneration
        path=root/'smol'
        proc=AutoProcessor.from_pretrained(path,local_files_only=True)
        model=Idefics3ForConditionalGeneration.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32).eval()
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":"Read the final total amount due (TOTAL A PAGAR) in this Portuguese receipt. Return only the amount with two decimal places."}]}]
        prompt=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
    elif kind=="donut":
        from transformers import DonutProcessor,VisionEncoderDecoderModel
        path=root/'donutfast'
        proc=DonutProcessor.from_pretrained(path,local_files_only=True)
        model=VisionEncoderDecoderModel.from_pretrained(path,local_files_only=True,weights_only=True).eval()
        prefix=proc.tokenizer("<s_cord-v2><s_total><s_total_price>",add_special_tokens=False,return_tensors="pt").input_ids
    else:raise ValueError(kind)
    with torch.inference_mode():
        for j,(i,im) in enumerate(pages(root,ids)):
            f=folder/(i+".json")
            if f.exists():continue
            begin=time.perf_counter()
            if kind=="smol":
                proc.image_processor.do_image_splitting=False
                proc.image_processor.size={"longest_edge":512}
                data=proc(text=prompt,images=[im],return_tensors="pt")
            else:
                pix=proc.image_processor(im,size={"height":640,"width":480},return_tensors="pt").pixel_values
                data=dict(pixel_values=pix,decoder_input_ids=prefix,eos_token_id=proc.tokenizer.convert_tokens_to_ids("</s_total_price>"))
            out=model.generate(**data,max_new_tokens=14,do_sample=False,num_beams=1,
                               return_dict_in_generate=True,output_scores=True)
            n=len(out.scores)
            gen=out.sequences[0,-n:]
            text=proc.tokenizer.decode(gen,skip_special_tokens=False)
            t=text.split("<")[0].strip()
            value=amount(t)
            score=math.exp(sum(float(s[0].log_softmax(-1)[token]) for s,token in zip(out.scores,gen))/n)
            record=dict(decoded=value is not None,correct=value==truth[i][2],confidence=score,seconds=time.perf_counter()-begin)
            f.write_text(json.dumps(record))
            print(kind,j+1,round(record["seconds"],1),flush=True)

def report(root,dest):
    out={}
    for kind in ('smol','donut'):
        a=[json.loads((root/('test_'+kind)/(i+'.json')).read_text()) for i in subset(root,16)]
        decoded=sorted([r for r in a if r["decoded"]],key=lambda r:-r["confidence"])
        out[kind]=dict(n=len(a),decoded=len(decoded),exact=sum(r["correct"] for r in a),
            top_half_decoded=len(decoded)//2,top_half_correct=sum(r['correct'] for r in decoded[:len(decoded)//2]),
            mean_confidence=sum(r["confidence"] for r in a)/len(a))
    dest.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[2]=="report":report(Path(sys.argv[1]),Path(sys.argv[3]))
    else:run(Path(sys.argv[1]),sys.argv[2])
