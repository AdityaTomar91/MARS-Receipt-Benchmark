"""Serial fault injection against an isolated, in-memory Tryton instance."""
from decimal import Decimal
from datetime import date
import json
import os
from pathlib import Path
import statistics
import time

def sandbox():
    for k in list(os.environ):
        if k.startswith(("TRYTOND_","DB_CACHE")):
            del os.environ[k]
    os.environ.update(DB_NAME=":memory:",TRYTOND_DATABASE_URI="sqlite://")
    from trytond.config import config
    from trytond.tests.test_tryton import DB_NAME
    if DB_NAME != ":memory:" or config.get("database","uri")!="sqlite://":
        raise RuntimeError("Refusing a persistent backend")
    from trytond.tests.tools import activate_modules
    from proteus import Model
    from trytond.modules.company.tests.tools import create_company,get_company
    from trytond.modules.account.tests.tools import create_fiscalyear,create_chart,get_accounts
    from trytond.modules.account_invoice.tests.tools import set_fiscalyear_invoice_sequences
    activate_modules("account_invoice")
    create_company()
    company=get_company()
    fy=set_fiscalyear_invoice_sequences(create_fiscalyear(company,date.today()))
    fy.click("create_period")
    create_chart(company)
    expense=get_accounts(company)["expense"]
    party=Model.get("party.party")(name="Sandbox vendor")
    party.save()
    term=Model.get("account.invoice.payment_term")(name="Sandbox term")
    term.lines.new(type="remainder")
    term.save()
    Invoice=Model.get("account.invoice")
    def lookup(ref):
        return Invoice.find([("company","=",company.id),("party","=",party.id),
                             ("type","=","in"),("reference","=",ref)])
    def submit(ref,cents,fail="",*,trial_blind=False):
        amount=Decimal(cents)/100
        found=[] if trial_blind else lookup(ref)
        if len(found)>1:
            return "conflict"
        if found:
            obj,=found
            if obj.total_amount!=amount:
                return "conflict"
            if obj.state=="posted" and obj.move.state=="posted":
                return "reconciled"
            if obj.state not in ("draft","validated"):
                return "conflict"
        else:
            obj=Invoice()
            obj.type="in"
            obj.party=party
            obj.payment_term=term
            obj.invoice_date=date.today()
            obj.reference=ref
            line=obj.lines.new()
            line.account=expense
            line.description="Experimental purchase"
            line.quantity=1
            line.unit_price=amount
            obj.save()
        if fail=="draft":
            raise TimeoutError("injected")
        if obj.state=="draft":
            obj.click("validate_invoice")
        if fail=="validated":
            raise TimeoutError("injected")
        obj.click("post")
        if fail=="posted":
            raise TimeoutError("injected")
        return "posted"
    return submit,lookup,Invoice

def run(n):
    submit,lookup,Invoice=sandbox()
    results={"cases":n,"draft_faults":0,"posted_faults":0,"replays":0,"conflicts":0}
    times=[]
    for i in range(n):
        ref="TRIAL-%04d"%i
        cents=1000+i*17
        phase=("draft","posted")[i%2]
        begin=time.perf_counter()
        try:
            submit(ref,cents,phase)
        except TimeoutError as exc:
            if str(exc)!="injected":
                raise
            results[phase+"_faults"]+=1
        else:
            raise AssertionError("No fault")
        result=submit(ref,cents)
        assert result==("posted" if phase=="draft" else "reconciled")
        times.append(time.perf_counter()-begin)
        assert submit(ref,cents)=="reconciled"
        results["replays"]+=1
        assert submit(ref,cents+1)=="conflict"
        results["conflicts"]+=1
        obj,=lookup(ref)
        assert obj.total_amount==Decimal(cents)/100 and obj.move.state==obj.state=="posted"
        print(i+1,flush=True)
    posted=Invoice.find([("type","=","in"),("state","=","posted")])
    results.update(posted=len(posted),moves=len({obj.move.id for obj in posted}),
                   median_to_recovery_s=round(statistics.median(times),4))
    assert results["posted"]==results["moves"]==n
    return results

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--cases",type=int,default=40)
    opts=p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    opts.output.write_text(json.dumps(run(opts.cases),indent=2)+"\n")
