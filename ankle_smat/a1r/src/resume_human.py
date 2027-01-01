"""Recover only the current human arm. Authority and product checks precede every launch."""
from host_gate import require_worker
require_worker()
from local import *
def resume_human():
    assert H in ('A','B') and not (ROOT/'STOPPED_AFTER_A1R').exists()
    assert read(Q/'campaign.json')['lock']==valid() and read(Q/'campaign.json')['stop_after']=='A1-R'
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    check()
    if (Q/'after-passive.json').exists():
        from wear import require
        assert require('passive')['next']=='final'
        if read(ROOT/'state.json')['stage']=='delivery' or running('final'):return []
        return [launch('wear',['final'],'final')]
    if (Q/'after-bare.json').exists():
        from wear import require
        assert require('bare')['next']=='R3_R4'
        if running('adaptation') or (OUT/'approved-passive.json').exists() or (Q/'freeze-wear').exists():return []
        return [launch('wear',['adapt'],'adapt')]
    if (OUT/'approved-bare.json').exists() or ((Q/'handoff.json').exists() and read(Q/'handoff.json').get('hold_at_boundary')):return []
    if not (Q/'stride.json').exists():return resume()
    from stride_run import verify
    verify()
    queued=[]
    if (Q/'idle.json').exists() and not (OUT/'mpc/summary.json').exists() and not running('idle'):
        queued.append(launch('idle',[],'idle'))
    if not running('stride'):queued.append(launch('stride_run',[],'stride-run'))
    if (Q/'observer.json').exists() and not running('observer'):
        queued.append(launch('observer',[],'observer'))
    return queued
if __name__=='__main__':
    if sys.argv[1:] not in (['--resume','--stop-after','A1-R'],['--start','--stop-after','A1-R']):raise SystemExit(2)
    with lock(WORK/'resume.lock'):print(resume_human())
