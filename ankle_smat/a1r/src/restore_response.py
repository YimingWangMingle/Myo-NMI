"""Resume the human worker that owns a pending block. Preserve real freeze markers."""
from host_gate import require_worker
require_worker()
from resume_human import *
def run_same_arm():
    if H!='A' or not (Q/'response.json').exists() or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():
        return resume_human()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    assert read(Q/'campaign.json')['lock']==valid() and read(Q/'response.json')['authority']==sha(Q/'stride.json')
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    check()
    from response_run import check_grant
    check_grant()
    if (Q/'handoff.json').exists() and read(Q/'handoff.json').get('hold_at_boundary'):return []
    if running('response'):return []
    # A pause may have interrupted the older scheduler before the transition boundary.
    current=read(ROOT/'state.json').get('candidate')
    if current:
        f=OUT/'candidates'/current/'config.json'
        if f.exists() and not read(f).get('response') and not (OUT/'registry'/(current+'.json')).exists():
            return resume_human()
    return [launch('response_run',[],'response-run')]
if __name__=='__main__':
    if sys.argv[1:] not in (['--resume','--stop-after','A1-R'],['--start','--stop-after','A1-R']):raise SystemExit(2)
    with lock(WORK/'resume.lock'):print(run_same_arm())
