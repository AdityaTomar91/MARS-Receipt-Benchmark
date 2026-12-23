"""Bounded Odoo Community comparison using a private PostgreSQL instance only."""
import json,os,sys,tempfile,secrets,subprocess,socket
from pathlib import Path
from collections import Counter
from psycopg import sql
import pgtrial

def moves(db):
    import odoo
    from odoo import api,SUPERUSER_ID
    from odoo.tools import config
    config.parse_config(["--no-http","--max-cron-threads=0","-d","mars_erp","--db_host=127.0.0.1",
        "--db_port="+os.environ["MARS_PORT"],"--db_user=mars_app","--data-dir="+str(db),
        "--without-demo=all","--log-level=error","--no-database-list"])
    config["db_password"]=os.environ["PGPASSWORD"]
    registry=odoo.modules.registry.Registry("mars_erp")
    with registry.cursor() as cr:
        env=api.Environment(cr,SUPERUSER_ID,{})
        company=env.company
        Move=env['account.move']
        vendor=env["res.partner"].create({"name":"Offline test supplier","supplier_rank":1})
        def account(kind):
            return env["account.account"].search([("account_type","=",kind)],limit=1)
        if not account("expense"):
            company.write({'country_id':env.ref('base.us').id})
            env['account.chart.template'].try_loading('generic_coa',company)
        payable=account('liability_payable')
        expense=account('expense')
        journal=env['account.journal'].search([('type','=','purchase')],limit=1)
        if not payable or not expense or not journal:raise RuntimeError('Missing accounts')
        vendor.property_account_payable_id=payable.id
        cr.commit()
        def find(key):
            return Move.search([('company_id','=',company.id),('partner_id','=',vendor.id),
                                ('ref','=',key),('move_type','=','in_invoice')])
        def create(key,amt):
            return Move.create({'move_type':'in_invoice','partner_id':vendor.id,'ref':key,
              'invoice_date':'2026-09-20','journal_id':journal.id,
              'invoice_line_ids':[(0,0,{'name':'Local test','account_id':expense.id,'quantity':1,
                                       'price_unit':amt,'tax_ids':[(5,0,0)]})]})
        def submit(key,amt,policy,interrupt=None):
            entries=find(key) if policy=='lookup' else Move.browse()
            if entries:
                if len(entries)!=1 or abs(entries.amount_total-amt)>.001:raise ValueError('Conflict')
                item=entries
                if item.state=='posted':return
            else:item=create(key,amt)
            cr.commit()
            if interrupt=='draft':return
            item.action_post()
            cr.commit()
        result={}
        for policy in ('blind','lookup'):
            result[policy]={}
            for phase in ('draft','posted'):
                c=Counter(posted=0,excess=0,unposted=0,blocked=0,missing=0)
                for i in range(12):
                    ref=f'MARS-{policy}-{phase}-{i}'
                    amt=11+i
                    submit(ref,amt,policy,phase)
                    assert find(ref).state==phase
                    try:submit(ref,amt,policy)
                    except (odoo.exceptions.UserError,odoo.exceptions.ValidationError) as exc:
                        cr.rollback()
                        c['blocked']+=1
                        print(type(exc).__name__,str(exc)[:125],flush=True)
                    entries=find(ref)
                    posted=sum(m.state=="posted" for m in entries)
                    assert all(abs(m.amount_total-amt)<.001 for m in entries)
                    c['posted']+=posted;c['excess']+=max(0,posted-1);c['unposted']+=len(entries)-posted
                    c['missing']+=int(posted==0)
                    if policy=='lookup':assert posted==len(entries)==1
                print(policy,phase,c,flush=True)
                result[policy][phase]=c
        return result

def main(pgroot,dest):
    base=Path(tempfile.mkdtemp(prefix="mars-secondary-"))
    pg=pgroot.resolve()/'bin'
    def invoke(name,*args):
        subprocess.run([str(pg/name),'-D',str(base/'cluster'),*args],cwd=base,check=True,timeout=240,stdout=subprocess.DEVNULL)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    os.environ['MARS_PORT']=str(port)
    os.environ['MARS_PASSWORD']=secrets.token_hex(24)
    pw=base/'initpass'
    pw.write_text(os.environ['MARS_PASSWORD'])
    try:invoke('initdb','-U','mars','--pwfile='+str(pw),'--auth=scram-sha-256','-E','UTF8','--locale=C')
    finally:pw.unlink(missing_ok=True)
    invoke("pg_ctl","-w","-l",str(base/"pg.log"),"-o",f"-h 127.0.0.1 -p {port} -c shared_buffers=24MB","start")
    try:
        app=secrets.token_hex(24)
        with pgtrial.connect() as c:
            c.execute(sql.SQL("create role mars_app login createdb password {}").format(sql.Literal(app)))
            c.execute("create database mars_erp owner mars_app")
        os.environ['PGPASSWORD']=app
        os.environ["ODOO_RC"]=str(base/'isolated.conf')
        argv=['--no-http','--stop-after-init','-i','base,account,l10n_us','--without-demo=all',
              '-d','mars_erp','--db_host=127.0.0.1','--db_port='+str(port),'--db_user=mars_app',
              '--data-dir='+str(base/'local'),'--log-level=warn','--max-cron-threads=0']
        print('Initialize accounting',flush=True)
        subprocess.run([sys.executable,'-c','import odoo; odoo.cli.main()',*argv],check=True,timeout=1300)
        print('Start control',flush=True)
        result=moves(base/'local')
        dest.write_text(json.dumps(result,indent=2)+'\n')
    finally:invoke('pg_ctl','-m','fast','-w','stop')
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Do not disable assertions")
    main(Path(sys.argv[1]),Path(sys.argv[2]))
