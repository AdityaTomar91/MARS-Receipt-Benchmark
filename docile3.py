"""Optional DocILE validation importer. Use an authorized, unpacked annotated-trainval release only."""
from pathlib import Path
from collections import Counter
import json,sys
from amounts2 import amount,candidates
def evaluate_record(annotation,ocr):
    targets=[a.get("text") for a in annotation['field_extractions'] if a.get('fieldtype')=='amount_total']
    if len(targets)!=1:return 'absent_or_multiple'
    y=amount(str(targets[0]))
    if y is None:return 'unparseable'
    if len(ocr['pages'])!=annotation['metadata']['page_count']:raise ValueError('OCR pages missing')
    # Never use annotated total coordinates to choose an OCR page.
    found=False
    for page in ocr['pages']:
        r=0;ws=[]
        for block in page['blocks']:
            for line in block['lines']:
                r+=1
                for word in line['words']:
                    (l,t),(x,b)=word['geometry']
                    ws.append([word['value'],[int(v*1000) for v in (l,t,x,b)],float(word.get('confidence',1)),r])
        found=found or y in candidates(ws)[0]
    return 'hit' if found else 'miss'
def run(root,out):
    def read(p):return json.loads(p.read_text(encoding='utf8'))
    ids=read(root/'val.json')
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Invalid validation split')
    def load(sub,k):
        if Path(k).name!=k:raise ValueError('Invalid local key')
        return read(root/sub/(k+'.json'))
    cnt=Counter(evaluate_record(load('annotations',i),load('ocr',i)) for i in ids)
    out.write_text(json.dumps(dict(source=len(ids),counts=cnt,engine='supplied DocTR OCR'),indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
