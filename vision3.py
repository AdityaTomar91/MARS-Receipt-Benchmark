"""Locked local vision runner and external-response scorer. There is no remote inference call."""
from pathlib import Path
from collections import Counter
import sys,re,json,math
import numpy as np
from inputs3 import private
from v2data import cohort,subset,pages,words
from amounts2 import amount,candidates
from areas3 import grounded
from study3 import dump
MODELS={'qwen':('Qwen/Qwen2.5-VL-7B-Instruct','cc594898137f460bfe9f0759e9844b3ce807cfb5'),
        'onevision':('llava-hf/llava-onevision-qwen2-7b-ov-hf','0d50680527681998e456c7b78950205bedd8a068'),
        'smol':('HuggingFaceTB/SmolVLM-256M-Instruct','d039ab0d4b9311b617e8ffec1d06c8464364aeb3')}
TASK='Read the final total amount due (TOTAL A PAGAR) in this Portuguese receipt. Return only the amount with two decimal places.'
JUDGE='What is the probability that the proposed total {value} is exactly the amount due in this image? Return only a single integer between 0 and 100.'
def parse(t):
    return amount(t.split('<')[0].strip())
def features(r):
    y=parse(r['answer'])
    lp=r.get('logprobs')
    if lp is not None and (not lp or any(not math.isfinite(v) or v>1e-6 for v in lp)):raise ValueError('Invalid log probabilities')
    verbal=r['verbal'].strip()
    p=float(verbal)/100 if re.fullmatch(r'\d{1,3}',verbal) and int(verbal)<=100 else None
    samples=r['samples']
    if len(samples)!=5:raise ValueError('Five resamples required')
    return y,dict(token=math.exp(sum(lp)/len(lp)) if lp else None,verbal=p,
                 consistency=sum(parse(x)==y for x in samples)/5 if y is not None else None)
def summarize(rows):
    counts=Counter(label for label,_ in rows)
    res={'n':len(rows),'outcomes':{k:counts[k] for k in ('invalid','supported_correct','supported_wrong','unsupported_correct','unsupported_wrong')}}
    for key in ['token','verbal','consistency']:
        # A malformed output always fails. Missing confidence ranks last, with stable page order.
        pairs=[(z[key],int(not category.endswith('_correct'))) for category,z in rows]
        valid=[p for p in pairs if p[0] is not None]
        info={'scored':len(valid)}
        if valid:
            e=np.array([e for _,e in sorted(pairs,key=lambda p:-p[0] if p[0] is not None else 1)])
            info.update(mean_score=float(np.mean([p for p,_ in valid])),
                        top_half_errors=int(e[:len(e)//2].sum()),
                        aurc_invalid_as_error=float(np.mean(e.cumsum()/np.arange(1,len(e)+1))))
        res[key]=info
    return res
def score(root,out,model):
    ids=subset(root,16 if model=='smol' else 219)
    truth=cohort(root);rows=[]
    path=root/('generation-'+model)
    for j,i in enumerate(ids):
        obj=json.loads((path/f'{j:04}.json').read_text(encoding='utf8'))
        if obj.get('index')!=j:raise ValueError('Unexpected trial index')
        y,s=features(obj)
        listed=candidates(words(root,i,'paddle'))[0]
        rows.append((grounded(y,truth[i][2],listed),s))
    out.mkdir(exist_ok=True,parents=True)
    dump(out/('generation-'+model+'.json'),summarize(rows))
def run(root,out,model):
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    torch.set_num_threads(1)
    small=model=='smol'
    if not small and not torch.cuda.is_available():raise RuntimeError('Approved local GPU required for the 7B runs')
    device='cpu' if small else 'cuda'
    repo,revision=MODELS[model]
    source=root/'smol' if small else repo
    kw=dict(local_files_only=True,revision=revision,trust_remote_code=False)
    from transformers import Idefics3ForConditionalGeneration
    proc=AutoProcessor.from_pretrained(source,**kw)
    cls=Idefics3ForConditionalGeneration if small else AutoModelForImageTextToText
    dtype=torch.float32 if small else torch.bfloat16
    net=cls.from_pretrained(source,torch_dtype=dtype,**kw).to(device).eval()
    if small:
        proc.image_processor.do_image_splitting=False
        proc.image_processor.size={'longest_edge':512}
    cache=private(root/('generation-'+model))
    ids=subset(root,16 if small else 219)
    with torch.inference_mode():
        for j,(i,im) in enumerate(pages(root,ids)):
            f=cache/f'{j:04}.json'
            if f.exists():continue
            torch.manual_seed(42305+j)
            if not small:im.thumbnail((1536,1536))
            def generate(question,sample=False):
                msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]}]
                prompt=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
                data=proc(text=prompt,images=[im],return_tensors='pt').to(device)
                genkw=dict(do_sample=True,temperature=.7,top_p=.95) if sample else dict(do_sample=False)
                max_tokens=14 if small else 24
                res=net.generate(**data,**genkw,num_beams=1,max_new_tokens=max_tokens,return_dict_in_generate=True,output_scores=True)
                tok=res.sequences[0,-len(res.scores):]
                lp=[float(s[0].float().log_softmax(-1)[x]) for s,x in zip(res.scores,tok)]
                return proc.tokenizer.decode(tok,skip_special_tokens=True).strip(),lp
            answer,lp=generate(TASK)
            value=parse(answer)
            verbal=generate(JUDGE.format(value=f'{value/100:.2f}'))[0] if value is not None else ''
            samples=[generate(TASK,True)[0] for _ in range(5)] if value is not None else ['']*5
            dump(f,dict(index=j,answer=answer,logprobs=lp,verbal=verbal,samples=samples))
            print(model,j+1,flush=True)
    score(root,out,model)
if __name__=='__main__':
    root=private(Path(sys.argv[1]));out=Path(sys.argv[2]);model=sys.argv[3]
    if model=='commercial':score(root,out,model)
    else:run(root,out,model)
