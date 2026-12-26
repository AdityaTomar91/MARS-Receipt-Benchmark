"""Serial v4 reproduction, local CPU inference, separate private and aggregate roots."""
import os,sys,subprocess
from pathlib import Path
from inputs3 import private
def main(root,out):
    if not __debug__ or root.is_relative_to(out) or out.is_relative_to(root):raise ValueError('Use separate paths, without -O')
    private(root);private(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_THREAD_LIMIT='1',
        HF_HUB_OFFLINE='1',HF_HOME=str(root/'hf'),TOKENIZERS_PARALLELISM='false')
    def go(k,*args):
        print('Running',k,flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(k+'.py')),*map(str,args)],env=env,check=True)
    go('fetch2',root,'--document-study');go('ocr',root)
    go('external2',root,out/'english-v3.json')
    for ds in ['cord','japan']:go('external3',root,ds,out)
    go('recognize3',root);go('modern3',root,out)
    for engine in ['ocr','paddle']:go('encode2',root,engine)
    go('study3',root,out);go('refit3',root,out,1000)
    go('risk4',root,out);go('control4',out)
    go('models4',root,out);go('stat4',root,out);go('simulation4',out)
    go('refits4',root,out)
    go('corpus4',root)
    for job in ['tess','mobile','easy']:go('boxes4',root,job)
    go('cord4',root,out)
    go('sroie4',root);go('transfer4',root,out)
    go('check4',out)
    go('verify4',root,out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
