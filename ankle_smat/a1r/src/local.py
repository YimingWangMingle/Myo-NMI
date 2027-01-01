"""Linux A1-R commands. Resume is idempotent. Never removes a completed stop marker."""
from host_gate import require_worker
require_worker()
from tasks import *
def running(name):
    p=WORK/(name+'.lock')
    try:
        with lock(p):return False
    except BlockingIOError:return True
def launch(file,args,label):
    command=[sys.executable,'-B','src/'+file+'.py',*args]
    with open(LOG/(label+'.log'),'ab') as f:
        process=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL,close_fds=True)
    return process.pid
def info():
    get=lambda p:read(p) if p.exists() else {}
    scores={p.stem:[read(p)['score'][k] for k in ('strict','hard','hits')] for p in sorted((OUT/'registry').glob('*.json'))}
    return dict(host=H,now=time.time(),state=get(ROOT/'state.json'),job=get(LOG/'training.json'),progress=get(LOG/'state.json'),best=get(OUT/'leaders.json'),
        workers={k:running(k) for k in ('first','campaign','ppo','supplement','adaptation','supervisor')},statistics=get(LOG/'meter.json'),free_GiB=round(shutil.disk_usage(ROOT).free/2**30,1),
        stop=(ROOT/'STOP').exists(),completed=(ROOT/'STOPPED_AFTER_A1R').exists(),approved=[m for m in C.values() if (OUT/('approved-'+m+'.json')).exists()],
        spent=sum(read(p)['trained']['actual'] for p in (OUT/'registry').glob('*.json')),scores=scores)
def resume():
    assert H in 'AB' and not (ROOT/'STOPPED_AFTER_A1R').exists()
    assert not (OUT/'approved-passive.json').exists()
    assert valid()==read(Q/'campaign.json')['lock'] and read(Q/'campaign.json')['stop_after']=='A1-R'
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{int(time.time())}.json')
    check()
    started=[]
    if not (LOG/'first-done.json').exists() and not running('first'):started.append(launch('block',['first'],'first'))
    if not (LOG/'audit-done.json').exists() and not running('supplement'):started.append(launch('after_first',[],'supplement'))
    if (ROOT/'src/supervisor.py').exists() and (Q/'service.json').exists():
        if not running('supervisor'):started.append(launch('supervisor',[],'supervisor'))
    elif not running('campaign') and not (OUT/'approved-bare.json').exists():started.append(launch('cycle',['work'],'campaign'))
    return started
def main():
    a=sys.argv[1:]
    if a==['--stop']:put(ROOT/'STOP',dict(scope='A1-R',time=time.time(),why='explicit operator request'));return
    if a==['--status']:print(jsonstr(info()));return
    if a in (['--resume','--stop-after','A1-R'],['--start','--stop-after','A1-R']):
        with lock(WORK/'resume.lock'):print(resume())
        return
    raise SystemExit(2)
if __name__=='__main__':main()
