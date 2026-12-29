"""CPU reproduction with pinned local model files. Keep both output paths outside git."""
import os,sys,subprocess
from pathlib import Path
from inputs3 import private
def main(root,out,extras=False):
    if not __debug__ or root.is_relative_to(out) or out.is_relative_to(root):raise ValueError('Separate paths required')
    private(root);private(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_THREAD_LIMIT='1',
        HF_HUB_OFFLINE='1',HF_HOME=str(root/'hf'),TOKENIZERS_PARALLELISM='false')
    def go(name,*args):
        print('Running',name,flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(name+'.py')),*map(str,args)],env=env,check=True)
    if not extras:go('reproduce4',root,out/'previous')
    go('fetch2',root,'--document-study','--include-donut')
    go('japan5',root)
    go('layout5',root)
    for k in ['domains5','followup5','donut5']:go(k,root,out)
    for k in ['power5','mixed5','monitor5','intervals5','check5']:go(k,out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--reuse-v4' in sys.argv[3:])
