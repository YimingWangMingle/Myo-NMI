"""Compare matched periods using completed search packets and independent CPU accounting."""
from host_gate import require_worker
require_worker('B')
import os,time,json,hashlib
from pathlib import Path as P
def read(p):return json.loads(P(p).read_text())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    return [json.loads(line) for line in P(p).read_text().splitlines() if line.endswith('}')]
def compare():
    require_worker('B')
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    pilot=P('logs/audit-slots-pilot.log');r=rows(pilot)
    assert len(r)==14 and all(x['job']=='search' and x['candidate']=='cycle-B-00074' and x['eligible']==8 for x in r)
    a=r[0]['at'];b=r[-1]['at'];span=b-a
    assert 380.<span<461.
    if time.time()<b+span+70:
        print('follow-up pending',int(b+span+70-time.time()));return
    d=P('output/candidates/cycle-B-00074/search');packets=[]
    for p in d.glob('*.ready'):
        at=p.stat().st_mtime
        if at<a-span or at>b+span:continue
        meta=read(p);f=p.with_suffix('.json')
        assert sha(f)==meta['rows']
        cases=read(f)
        assert all(c['split']=='train' and c['steps']>0 and c['steps']<=meta['spec']['n'] for c in cases)
        packets.append(dict(name=p.stem,at=at,steps=sum(v['steps'] for v in cases),physical=sum(v['nsub'] for v in cases),digest=sha(p)))
    packets.sort(key=lambda t:t['at'])
    cpu=rows('logs/all-processes.jsonl')
    def section(lo,hi):
        hits=[x for x in packets if lo<=x['at']<=hi]
        assert len(hits)>=3 and hits[-1]['at']-hits[0]['at']>.48*span
        use=[v for v in cpu if v['start']>=lo and v['at']<=hi]
        assert len(use)>=3 and all(v.get('method')=='own_pid_start_ticks_v2' and v['cores']==8 and v['job']=='search' for v in use)
        t=hits[-1]['at']-hits[0]['at']
        return dict(packets=len(hits)-1,seconds=round(t,2),steps_s=round(sum(v['steps'] for v in hits[1:])/t,3),
            physical_s=round(sum(v['physical'] for v in hits[1:])/t,3),
            project_cpu=round(sum(v['total'] for v in use)/len(use),4),windows=len(use))
    v=dict(before=section(a-span,a),restricted=section(a,b),after=section(b,b+span))
    print(v)
    res=dict(candidate=r[0]['candidate'],host='B',method='consecutive completed packets within each interval',pilot=sha(pilot),
             script=sha(__file__),monitor=sha('src/audit_slots.py'),when=[a-span,a,b,b+span],packets=packets,summary=v)
    p=P('logs/audit-slots-checked.json')
    if not p.exists():
        tmp=p.with_suffix('.part')
        tmp.write_text(json.dumps(res,sort_keys=True,indent=2)+'\n');os.replace(tmp,p)
    assert read(p)==res
if __name__=='__main__':compare()
