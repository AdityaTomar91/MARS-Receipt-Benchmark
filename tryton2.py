"""Secondary ERP check with replay controls. All data are synthetic and isolated."""
import random,json,sys
from pathlib import Path
from collections import Counter
from erp import sandbox
def experiment():
    submit,lookup,Invoice=sandbox()
    phases=["draft","validated","posted"]*12
    random.Random(9291).shuffle(phases)
    result={}
    for policy in ("blind","lookup"):
        outcomes={p:Counter() for p in phases}
        for j,phase in enumerate(phases):
            ref="CONTROL-"+policy+"-"+str(j)
            amount=2000+j*17
            try:submit(ref,amount,phase)
            except TimeoutError as ex:
                if str(ex)!="injected":raise
            else:raise AssertionError("Missing injected exception")
            prior,=lookup(ref)
            assert prior.state==phase
            try:
                submit(ref,amount,trial_blind=policy=="blind")
                outcomes[phase]["completed"]+=1
            except Exception as e:
                if type(e).__name__!="InvoiceSimilarWarning":raise
                outcomes[phase]["erp_warning_or_block"]+=1
            matches=lookup(ref)
            assert all(x.total_amount*100==amount for x in matches)
            posted=sum(x.state=="posted" and x.move.state=="posted" for x in matches)
            outcomes[phase]["posted"]+=posted
            outcomes[phase]["duplicate_posted"]+=max(0,posted-1)
            outcomes[phase]["unposted"]+=len(matches)-posted
            outcomes[phase]["references_without_posting"]+=int(not posted)
            if policy=="lookup":assert posted==len(matches)==1
            print(policy,j+1,flush=True)
        result[policy]=outcomes
    return result
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    Path(sys.argv[1]).write_text(json.dumps(experiment(),indent=2)+"\n")
