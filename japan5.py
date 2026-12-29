"""Frozen JaWildText receipt release. Verify each local file before analysis."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from inputs3 import fetch,INPUTS,private
PARTS=[
    (318241920,'07c3683d639e327dd4a0d8941990a9a9ce5cc604b9ecb828a760f5586e0f19b4'),
    (624404698,'31d4ef98d94bd7ab4e1c96a582d9d4b3331a03c0ddc45e94bc701087803bda76'),
    (420943527,'e82f929c46ea49bc3487ced2041f5de1e4e678ef14f66299a020be1c9836a76c'),
    (416559294,'0d3737e3b5254097b988cd35d2e4b4c840e573b1ab547e43c34beaf74894dc2d'),
    (552463057,'397358151ddcff40940c18eca332b15202985270b34cb5d670c70abc5179b207'),
    (456836081,'384058c6d470c2f862828e96a9060f1b56b665ca04de5c1fac56edef44205b0c'),
    (570864701,'7069b62df14e82e90c4e0f108ca111e91f9f35a93c8c6cb1ce02fe947dc23d07'),
    (361867366,'92dcce33cd629e3f1756500c4483a2cdab95b82eda0159bf8a4eb8e8522cd18a'),
]
def source(root,j):
    name='japan' if j==0 else 'japan5part'+str(j)
    return fetch(root,name)
for j,(size,h) in enumerate(PARTS):
    if j:INPUTS['japan5part'+str(j)]=(*INPUTS['japan'][:2],f'receipt_kie/train-{j:05}-of-00008.parquet',size,h)
if __name__=='__main__':
    root=private(Path(sys.argv[1]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for path in pool.map(lambda i:source(root,i),range(len(PARTS))):
            print('verified',path.name,flush=True)
