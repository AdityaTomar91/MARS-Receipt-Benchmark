"""Serial reproduction. Calls only local inference. No calls to commercial APIs."""
import argparse,os,subprocess,sys,json
from pathlib import Path
from inputs3 import private
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--systems',action='store_true',help='Run isolated database and Tryton controls as well')
    a=p.parse_args()
    root=a.root.resolve();out=a.out.resolve()
    if root.is_relative_to(out) or out.is_relative_to(root):raise ValueError("Use separate private and aggregate directories")
    private(root);private(out)
    if not __debug__:raise ValueError('Run without -O')
    repo=Path(__file__).resolve().parent
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
        OMP_THREAD_LIMIT="1",HF_HUB_OFFLINE="1",HF_HOME=str(root/"hf"),TOKENIZERS_PARALLELISM="false")
    def go(name,*args):
        print("Running",name,flush=True)
        subprocess.run([sys.executable,'-u',str(repo/(name+'.py')),*map(str,args)],env=env,check=True)
    go("fetch2",root)
    go("ocr",root)
    go("external2",root,out/"english.json")
    for ds in ("cord","japan"):go("external3",root,ds,out)
    go("japan_parser3",root,out)
    go("recognize3",root)
    go("modern3",root,out)
    for e in ("ocr","paddle"):go("encode2",root,e)
    go("study3",root,out)
    go("language3",root,out/"language.json")
    go("refit3",root,out,1000)
    go("risk3",root,out)
    go("vision3",root,out,"smol")
    go("extras3",root,out)
    go("audit3",root)
    go("verify3",root,out)
    if a.systems:go("check_public3",out)
    if a.systems:
        go("tryton2",out/"tryton.json")
        if sys.platform!="win32" and not (root/'postgres'/'bin').exists():
            raise ValueError("Supply a PostgreSQL 16 installation under the private postgres directory")
        go("pgtrial",root/"postgres",out/"postgres.json")
        go("race3",root/"postgres",out/"race.json")
    print("Complete. See REPRODUCE-v3.md for the separate Odoo, GPU and human procedures.")
if __name__=='__main__':main()
