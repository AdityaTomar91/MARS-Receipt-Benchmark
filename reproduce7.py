"""CPU replay from public sources or a verified private score cache."""
import sys,os,subprocess
from pathlib import Path
from inputs3 import private

def main(root,out,cache=False):
    if not __debug__ or root.is_relative_to(out) or out.is_relative_to(root):
        raise ValueError('Choose two separate private directories outside this checkout')
    private(root);private(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_THREAD_LIMIT='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    def go(stage,*args):
        print(stage,flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(stage+'.py')),*map(str,args)],check=True,env=env)
    if not cache:go('retail7',root)
    go('design7',root,out,'retail')
    go('historical7',root,out)
    if not cache:
        import fetch
        fetch.FILES={k:v for k,v in fetch.FILES.items() if k.endswith('.zip')}
        fetch.fetch(root)
        for stage in ['recognize3','sd6','japan5','jp6','jp7']:go(stage,root)
        from analysis6 import load
        load(root,'portugal');load(root,'japan')
    datasets=['retail','portugal','writers','tesseract','pp5']
    for name in datasets[1:]:go('design7',root,out,name)
    for stage in ['allocations7','power7','information7','weighting7']:go(stage,root,out,*datasets)
    go('trail7',root)
    go('check7',out)

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--verified-cache' in sys.argv[3:])
