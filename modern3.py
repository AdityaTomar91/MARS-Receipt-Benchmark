"""Additional ONNX PP-OCRv5 mobile comparison on the unchanged v2 panel."""
import json,sys,time,requests
from pathlib import Path
from inputs3 import private,digest
from v2data import cohort,subset,pages,words
from amounts2 import candidates
from external3 import get_words
BASE='https://huggingface.co/nakamura196/ppocrv5-mobile-web-onnx/resolve/dc7e2271c00d961a4c0a38dcebe23beb735ba33e/'
MODELS={'PP-OCRv5_mobile_det.onnx':'6bdf743af375b13fbbeeb47a91a40063af5bfb7a7f197f6df8cb990dc827e5d6',
'latin_PP-OCRv5_mobile_rec.onnx':'46449fd0606cd07d856744703211ea6826e4642d4c803d91167c53cde01d3b94',
'latin_PP-OCRv5_mobile_rec.dict.json':'705592cc40b955ac82cdfdb049ec75f0a9041824d524eeb946a913a34d285409'}
def run(root,out,n=64):
    from rapidocr_onnxruntime import RapidOCR
    cache=private(root/'pp5')
    for k,h in MODELS.items():
        p=cache/k
        if not p.exists():
            r=requests.get(BASE+k,timeout=180)
            if r.status_code!=200:raise ValueError((k,r.status_code))
            t=p.with_suffix('.part')
            t.write_bytes(r.content)
            if digest(t)!=h:raise ValueError(k)
            t.replace(p)
        if digest(p)!=h:raise ValueError(k)
    det,rec,lab=[str((cache/v).resolve()) for v in MODELS]
    alphabet=json.loads(Path(lab).read_text(encoding='utf8'))
    keys=cache/'dict.txt'
    keys.write_text('\n'.join(alphabet)+'\n',encoding='utf8')
    op=RapidOCR(det_model_path=det,rec_model_path=rec,rec_keys_path=str(keys.resolve()),
        intra_op_num_threads=1,inter_op_num_threads=1,max_side_len=4096,det_limit_side_len=1536,det_limit_type='max',use_cls=False)
    if op.text_rec.postprocess_op.character[1:-1]!=alphabet:raise ValueError('Dictionary mismatch')
    rows=cohort(root)
    ids=subset(root,n)
    for j,(i,im) in enumerate(pages(root,[i for i in ids if not (cache/(i+'.json')).exists()])):
        r=get_words(im,op)
        if 'paddle_failure' in r:raise RuntimeError(r['paddle_failure'])
        (cache/(i+'.json')).write_text(json.dumps({'words':r['paddle']}))
        print(j+1,len(r['paddle']),flush=True)
    hit={}
    for engine in ('ocr','paddle','pp5'):
        hit[engine]=[rows[i][2] in candidates(words(root,i,engine))[0] for i in ids]
    info={'n':n,'available':{k:sum(a) for k,a in hit.items()},
          'gained':sum(a and not b for a,b in zip(hit['pp5'],hit['paddle'])),
          'lost':sum(b and not a for a,b in zip(hit['pp5'],hit['paddle']))}
    print(info)
    if n==64:
        out.mkdir(exist_ok=True,parents=True)
        (out/'modern.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 64)
