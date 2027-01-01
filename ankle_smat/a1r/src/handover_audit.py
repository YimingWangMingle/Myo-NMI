"""Retain authorized training-bank diagnostics until a pending between-block transfer actually starts."""
from host_gate import require_worker
require_worker()
from observer import *
import observer as monitor_api
def pending():
    check()
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and (Q/'handoff.json').exists()):return False
    d=read(Q/'handoff.json')
    accept=['wave.json','bilateral.json','stability.json','contact-fit.json']
    file=next((Q/f for f in accept if (Q/f).exists() and sha(Q/f)==d.get('ticket')),None)
    if file is None:return False
    if not file.exists() or d.get('issuer')!='A' or d.get('scope')!='A1-R' or d.get('approved') is not False or d.get('ticket')!=sha(file):return False
    p=read(file)
    return p['mode']=='bare' and p['trainable']=='human' and p['stop_after']=='A1-R' and p['issuer']=='A' and p['expires']>time.time()+300
def go():
    if not pending():return
    with lock(WORK/'transition-audit.lock'):
        while running('observer') and pending():time.sleep(2)
        if not pending():return
        with lock(WORK/'observer.lock'):
            if not pending():return
            monitor_api.allowed=pending
            monitor_api.monitor()
if __name__=='__main__':
    if not sys.argv[1:]:go()
    elif sys.argv[1:]==['check']:print(pending())
    else:raise SystemExit(2)
