"""Force both workers to miss the same key before write. Use only a fresh local cluster."""
import os,secrets,socket,tempfile,subprocess,sys,threading,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pgtrial import connect

def run(root,destination,n=250):
    work=Path(tempfile.mkdtemp(prefix="mars-pg-"))
    db=work/"data"
    pgroot=root.resolve()
    def ctl(*args):
        return subprocess.run([str(pgroot/'bin'/'pg_ctl'),"-D",str(db),*args],
                              check=True,cwd=work,timeout=200,stdout=subprocess.DEVNULL)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    os.environ['MARS_PORT']=str(port)
    os.environ['MARS_PASSWORD']=secrets.token_hex(24)
    f=work/"pw"
    f.write_text(os.environ['MARS_PASSWORD'])
    try:
        subprocess.run([str(pgroot/"bin"/"initdb"),"-D",str(db),"-U","mars","--pwfile="+str(f),
                       "--auth=scram-sha-256","-E","UTF8","--locale=C"],check=True,cwd=work,stdout=subprocess.DEVNULL)
    finally:f.unlink(missing_ok=True)
    start=["-l",str(work/"db.log"),"-o","-h 127.0.0.1 -p "+str(port)+" -c shared_buffers=24MB","-w","start"]
    ctl(*start)
    try:
        result={'rounds_per_condition':n}
        with connect() as a,connect() as b,ThreadPoolExecutor(max_workers=2) as pool:
            result['engine']=a.execute('select version()').fetchone()[0].split(',')[0]
            for mode in ('lookup','global_key','scoped_key'):
                suffix={'lookup':'','global_key':', unique(ref)','scoped_key':', unique(firm,ref)'}[mode]
                a.execute("create table events(firm int not null,ref int not null,cents int not null"+suffix+")")
                result[mode]={}
                for kind in ('same','amendment','other_firm'):
                    c=Counter()
                    for j in range(n):
                        ref=j+('same','amendment','other_firm').index(kind)*n
                        gate=threading.Barrier(2)
                        def arrive(worker):
                            conn=(a,b)[worker]
                            firm=2 if kind=='other_firm' and worker else 1
                            cents=1500+j+int(kind=='amendment' and worker)
                            prior=conn.execute('select cents from events where firm=%s and ref=%s',(firm,ref)).fetchone()
                            if prior:raise RuntimeError('Expected fresh reference')
                            gate.wait(timeout=60)
                            created=conn.execute('insert into events values(%s,%s,%s) on conflict do nothing returning cents',
                                                 (firm,ref,cents)).fetchone()
                            if created:return 'inserted'
                            found=conn.execute('select cents from events where firm=%s and ref=%s',(firm,ref)).fetchone()
                            if not found:return 'scope_collision'
                            return 'conflict' if found[0]!=cents else 'reconciled'
                        c.update(pool.map(arrive,[0,1]))
                    written,keys=a.execute('select count(*),count(distinct (firm,ref)) from events where ref>=%s and ref<%s',
                                (ref-n+1,ref+1)).fetchone()
                    if written!=c['inserted'] or sum(c.values())!=2*n:raise RuntimeError('Reconciliation failure')
                    result[mode][kind]=dict(c,excess=written-keys,missing=(2 if kind=='other_firm' else 1)*n-keys)
                    print(mode,kind,dict(c),flush=True)
                a.execute('drop table events')
        destination.write_text(json.dumps(result,indent=2)+'\n')
    finally:ctl("-m","fast","-w","stop")
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
