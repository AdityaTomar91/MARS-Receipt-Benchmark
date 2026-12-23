"""Isolated local PostgreSQL retry experiment. No credentials or connection string accepted."""
import argparse, json, os,random, socket, subprocess,sys,tempfile,threading,time,secrets
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import psycopg

def connect():
    return psycopg.connect(host="127.0.0.1",port=int(os.environ["MARS_PORT"]),user="mars",
                           dbname="postgres",password=os.environ["MARS_PASSWORD"],
                           connect_timeout=10,autocommit=True,sslmode="disable")

def write(conn,policy,i,phase,die=False):
    # Each phase is a separate committed action. Simulate loss of the client response.
    if policy=="keyed":
        row=conn.execute("""insert into keyed(ref,cents,status) values(%s,%s,0)
             on conflict(ref) do update set cents=keyed.cents
             where keyed.cents=excluded.cents returning id,status""",(i,1000+i)).fetchone()
        if row is None:raise ValueError("amount conflict")
    else:
        row=conn.execute("insert into blind(ref,cents,status) values(%s,%s,0) returning id,status",(i,1000+i)).fetchone()
    for stage in (0,1,2):
        if stage>row[1]:
            conn.execute("update "+policy+" set status=greatest(status,%s) where id=%s",(stage,row[0]))
        if phase==stage:
            if die:os._exit(73)
            conn.close()
            return
    return row[0]

def main(root,destination,n):
    import shutil
    work=Path(tempfile.mkdtemp(prefix="mars-pg-"))
    db=work/"data"
    pgroot=root.resolve()
    def ctl(*args):
        return subprocess.run([str(pgroot/'bin'/'pg_ctl'),"-D",str(db),*args],
                              check=True,cwd=work,timeout=100,stdout=subprocess.DEVNULL)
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
        rng=random.Random(29108)
        phases=[rng.choice((0,1,2,3,4)) for _ in range(n)]
        # 0 draft, 1 validated, 2 posted, 3 competing delivery, 4 ordinary.
        hard=set(rng.sample([i for i,v in enumerate(phases) if v<3],12))
        result=dict(cases=n,seed=29108,counts=[phases.count(a) for a in range(5)],
                    forced_process_exits=len(hard),workers=6)
        with connect() as c:
            result["postgres"]=c.execute("select version()").fetchone()[0].split(",")[0]
            for policy in ("blind","keyed"):
                c.execute("create table "+policy+"(id bigserial primary key,ref int not null "+
                          ("unique " if policy=="keyed" else "")+",cents int not null,status int not null)")
        for policy in ("blind","keyed"):
            # Actual exits use independent client processes and persisted committed states.
            for i in sorted(hard):
                proc=subprocess.run([sys.executable,__file__,"--child",policy,str(i),str(phases[i])],timeout=90)
                if proc.returncode!=73:raise RuntimeError("Client exit did not occur")
            first=[(i,p) for i,p in enumerate(phases) if p<3 and i not in hard]
            replay=[(i,-1) for i in range(n) if phases[i]!=3]
            duels=[i for i,p in enumerate(phases) if p==3]
            def send(task):
                i,phase=task
                with connect() as conn:write(conn,policy,i,phase)
            def batch(tasks):
                with connect() as c:
                    for i,p in tasks:write(c,policy,i,p)
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(send,first))
                print(policy,"interrupted",flush=True)
                list(pool.map(batch,[replay[j::6] for j in range(6)]))
                def race(idx):
                    with connect() as a,connect() as b,ThreadPoolExecutor(2) as pair:
                        for i in idx:
                            bar=threading.Barrier(2)
                            def one(c):
                                bar.wait(timeout=30)
                                write(c,policy,i,-1)
                            list(pair.map(one,[a,b]))
                with ThreadPoolExecutor(3) as racers:
                    list(racers.map(race,[duels[j::3] for j in range(3)]))
            print(policy,"completed",flush=True)
        ctl("-m","fast","-w","stop")
        ctl(*start)
        with connect() as c:
            for policy in ("blind","keyed"):
                records,posted,refs,pending,wrong=c.execute("select count(*),count(*) filter(where status=2),"
                  "count(distinct ref) filter(where status=2),count(*) filter(where status<2),"
                  "count(*) filter(where cents<>1000+ref) from "+policy).fetchone()
                result[policy]=dict(records=records,posted=posted,unique_posted_refs=refs,
                                    duplicate_postings=posted-refs,unresolved=pending,wrong_amount=wrong)
                assert refs==n and wrong==0
            assert result["keyed"]["records"]==n
            assert result["blind"]["duplicate_postings"]==phases.count(2)+phases.count(3)
        destination.write_text(json.dumps(result,indent=2)+"\n")
    finally:ctl("-m","fast","-w","stop")

if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="--child" and sys.argv[2] in ("keyed","blind"):
        write(connect(),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),True)
        raise RuntimeError()
    p=argparse.ArgumentParser()
    p.add_argument('postgres',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--n',type=int,default=2000)
    opt=p.parse_args()
    if not __debug__:raise RuntimeError("Do not use -O")
    main(opt.postgres,opt.output,opt.n)
