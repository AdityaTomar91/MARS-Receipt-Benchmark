"""Serial replay with local inference and separate public and private roots."""
import os,sys,json,subprocess
from pathlib import Path
from inputs3 import private

def main(root,out):
    if not __debug__ or root.is_relative_to(out) or out.is_relative_to(root):raise ValueError('Separate paths required')
    private(root);private(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_THREAD_LIMIT='1',
        HF_HUB_OFFLINE='1',HF_HOME=str(root/'hf'),TOKENIZERS_PARALLELISM='false')
    def go(name,*args):
        print('Running',name,*args[2:],flush=True)
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(name+'.py')),*map(str,args)],env=env,check=True)
    if '--verified-cache' not in sys.argv:
        # Only the two invoice archives and the 256M local model.
        import fetch
        data={k:v for k,v in fetch.FILES.items() if k.endswith('.zip')}
        weights=json.loads(Path(__file__).with_name('inputs-v2.json').read_text())
        data.update({k:(url,h.upper()) for k,(url,h) in weights.items() if k.startswith('smol/')})
        if 'smol/model.safetensors' not in data:raise ValueError('Missing weights')
        fetch.FILES=data
        private(root/'smol')
        fetch.fetch(root)
        go('recognize3',root)
        go('japan5',root)
        go('jp6',root)
        go('sd6',root)
    for k in ['portugal','japan','writers']:go('analysis6',root,out,k)
    go('workload6',root,out)
    go('entry6',root,out)
    go('simulation6',out)
    go('paired6',root,out)
    go('vlm6',root,out)
    go('check6',out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
