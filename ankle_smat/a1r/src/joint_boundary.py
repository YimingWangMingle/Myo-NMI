"""Queue the file-backed sweep fix on B at the existing handoff. Never interrupt an active optimizer."""
from host_gate import require_worker
require_worker()
import joint_account as revision
import joint_run as entry
from basis import sha,read,put,time,os,lock,sys,ROOT
from tasks import OUT,Q,LOG,WORK,check
def message():
    return dict(scope='A1-R',issuer='A',action='evaluate three-contact training branches and unbranched walking together',approved=False,ticket=sha(Q/'joint.json'))
def terms():
    revision.permit()
    return dict(scope='A1-R',issuer='A',mode='bare',trainable='human',stop_after='A1-R',
        updater=sha(__file__),from_ticket=sha(Q/'joint.json'),accounting=sha(Q/'joint-account.json'),worker='B',entry=message())
def verify():
    assert read(Q/'joint-boundary.json')==terms()
def validity():
    check()
    return not any(x.exists() for x in (OUT/'approved-bare.json',Q/'after-bare.json',Q/'paired.json',ROOT/'STOP',ROOT/'STOPPED_AFTER_A1R'))
def fix_running():
    require_worker('B')
    verify()
    old=message();new=dict(old,accounting=sha(Q/'joint-account.json'),amendment=sha(Q/'joint-boundary.json'))
    path=Q/'handoff.json'
    if not validity():return
    with lock(WORK/'joint-boundary.lock'):
        if path.is_file() and read(path)==old:
            state=read(ROOT/'state.json')
            assert state['stage']=='R1_R2' and state['change'].startswith('impact_')
            assert all(entry.running(t) for t in ['supervisor','stride','impact','joint'])
            assert not (LOG/'before-joint-account.json').exists()
            put(LOG/'before-joint-account.json',dict(message=old,digest=sha(path),state=state,at=time.time()))
            assert read(path)==old and validity()
            # The impact worker sees the same boundary. The stale, waiting joint launcher
            # returns at its own normal message check, with no signal or restart.
            put(path,new)
        if not path.is_file() or read(path)!=new:return
        print('armed on B; finish the active impact trial unchanged',time.time(),flush=True)
        while any(entry.running(t) for t in ['impact','joint','supervisor','stride','ppo','observer','transition-audit']):
            if not validity() or not path.exists() or read(path)!=new:return
            time.sleep(4)
        if not validity() or not path.exists() or read(path)!=new:return
        if read(ROOT/'state.json')['stage']!='R1_R2':raise RuntimeError('previous service requires diagnosis')
        verify()
        os.replace(path,LOG/f'maintenance-account-{int(time.time())}.json')
        print('B at safe boundary',time.time(),flush=True)
    revision.resume()
if __name__=='__main__':
    if sys.argv[1:]==['issue']:
        require_worker('A')
        p=Q/'joint-boundary.json'
        if not p.exists():put(p,terms())
        verify()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:fix_running()
    else:raise SystemExit(2)
