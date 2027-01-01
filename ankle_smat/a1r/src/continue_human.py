"""One guarded entry for manual resumes. Use the most recent A-issued worker version."""
from host_gate import require_worker
require_worker()
from balance_run import *
def resume():
    if H!='A' or not (Q/'recover-reserve.json').exists() or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():
        return resume_balance()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    admitted()
    q=read(Q/'recover-reserve.json')
    assert q['source']==sha('src/reserve_bridge.py') and q['grant']==sha(Q/'reserve.json') and q['issuer']=='A'
    if running('balance') or running('ppo') or running('supervisor'):return []
    return [launch('reserve_bridge',[],'reserve-bridge')]
if __name__=='__main__':
    if sys.argv[1:]!=['--resume','--stop-after','A1-R']:raise SystemExit(2)
    with lock(WORK/'resume.lock'):print(resume())
