"""Rebuild v9 with the same OCR and group definitions. No uploads or remote inference."""
import os,sys,subprocess
from pathlib import Path
from inputs3 import private

def main(root,out,cached=False):
    if not __debug__ or root.is_relative_to(out) or out.is_relative_to(root):
        raise ValueError('Use disjoint directories and Python without optimization')
    private(root);private(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_THREAD_LIMIT='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    def run(stage,*args):
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(stage+'.py')),*map(str,args)],
                       env=env,check=True)
    if not cached:
        run('reproduce5',root,out/'historical-v5')
        run('jp7',root)
    run('fit9',root)
    run('review9',root,out)
    run('check9',out)

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--verified-cache' in sys.argv[3:])
