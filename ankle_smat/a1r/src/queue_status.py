"""Answer a dispatch readiness query on the actual worker; no aggregate experiment processing on the operator."""
from host_gate import require_worker
import sys,json,time
from pathlib import Path as P
def ready(stage):
    h=require_worker()
    assert stage in ('grid','impact','joint') and not P('STOP').exists()
    def read(p):return json.loads(P(p).read_text())
    if any(P(x).exists() for x in ('queue/handoff.json','output/approved-bare.json','queue/after-bare.json')):return False
    state=read('state.json')
    if state['stage']!='R1_R2' or time.time()>=read('inputs/lease.json')['stop']-600:return False
    rows=[read(p) for p in P('output/registry').glob('cycle-*.json')]
    assert all(x['host']==h and x['cid']==2 and x['score']['n']==24 for x in rows)
    if any(x['score']['passed'] for x in rows):return False
    enough=[x for x in rows if x['change'].startswith(stage+'_') and x['trained']['actual']==253952]
    return len(enough)>=(6 if h=='A' else 2)
if __name__=='__main__':print('ready' if ready(sys.argv[1]) else 'pending')
