"""Version 2 reproduction using a new private working directory and a separate output directory."""
from pathlib import Path
import os,sys,subprocess
def main(root,out):
    folder=Path(__file__).resolve().parent
    if root.is_relative_to(folder) or out.is_relative_to(folder) or root==out:
        raise ValueError("Use distinct directories outside the repository")
    root.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             HF_HUB_OFFLINE="1",HF_HOME=str(root/"hfcache"),TOKENIZERS_PARALLELISM="false")
    def go(name,*args):
        subprocess.run([sys.executable,str(folder/(name+".py")),*map(str,args)],check=True,env=env)
    go("fetch2",root)
    go("ocr",root)
    go("layout",root)
    for engine in ("tessfull","paddle","easyocr2"):
        go("native2",root,engine)
    go("native2",root,"paddle",219)
    go("external2",root,out/"external.json")
    go("transfer2",root,out)
    go("cv2study",root,out,399)
    go("encode2",root)
    go("adapt2",root,out)
    for model in ("smol","donut"):
        go("generate2",root,model)
    go("finish2",root,out)
    go("tryton2",out/"tryton.json")
    if sys.platform=="win32":
        go("pgtrial",root/"postgres",out/"postgres.json")
    print("Complete. Only aggregate files should leave the private environment.")
if __name__=="__main__":main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
