"""Durable branch worker. A issues the only authority to run. No phase can authorize A2."""
from host_gate import require_worker
require_worker()
from block import *
from selector import *
import signal,contextlib
def grant():
    assert H=='A'
    assert read(Q/'first.json')['issuer']=='A'
    ticket=dict(issuer='A',allowed=['bare'],phase='R1_R2',stop_after='A1-R',stop=read('inputs/lease.json')['stop'],protocol=sha('protocol.yaml'),lock=valid(),
      starts=read(Q/'first.json')['legal'],sequence={'A':['recovery','joint'],'B':['gait','ppo']},seed=P['seed'],time=time.time(),admission='one complete deterministic 24x90 per new policy')
    put(Q/'campaign.json',ticket)
def registry(cid):
    return sorted([read(p) for p in (OUT/'registry').glob('*.json') if read(p)['cid']==cid],key=lambda r:r['time'])
def status(stage,**kw):
    put(ROOT/'state.json',dict(stage=stage,host=H,heartbeat=time.time(),lease=time.time()+180,scope='A1-R',training='human',auto_A2=False,**kw))
def proof(r):
    assert r['score']['passed']
    name=r['candidate'];folder=OUT/'candidates'/name;c=read(folder/'config.json')
    assert sha(folder/'latest.npz')==r['score']['policy'] and sha(folder/'latest.pt')==r['trained']['snapshot']
    check()
    saved=load_ck(torchlib(),folder/'latest.pt')
    for a,b in zip(saved['actor'].values(),weights(folder/'latest.npz'),strict=True):np.testing.assert_array_equal(a.numpy(),b)
    result=validate_candidate(name,c,folder,prefix='reload',screen=False)
    cid=r['cid']
    for i in range(24):
        x,y=[read(folder/k/f'{cid}-{i:02}.json') for k in ('full','reload')]
        assert all(x[k]==y[k] for k in ['q_hash','v_hash','action_hash','errors','gait','strict'])
    assert r['score']==result['score'] and result['score']['passed']
    put(OUT/('approved-'+c['mode']+'.json'),result)
def run_loop():
    check();ticket=read(Q/'campaign.json')
    assert ticket['issuer']=='A' and ticket['stop_after']=='A1-R' and ticket['allowed']==['bare'] and ticket['lock']==valid() and ticket['stop']==read('inputs/lease.json')['stop']
    while not (LOG/'audit-done.json').exists():
        check()
        if (LOG/'first-done.json').exists() and any(r['score']['passed'] for r in registry(2)):break
        for p in (LOG/'supplement.log',LOG/'first.log'):
            if p.exists() and 'Traceback' in p.read_text():raise RuntimeError(str(p))
        status('R1_R2',waiting='matched comparison and training-bank audit')
        time.sleep(12)
    while True:
        check()
        if (Q/'hold-bare').exists() or (OUT/'approved-bare.json').exists():
            status('R1_R2',waiting='coordinator handoff',training_enabled=False);return
        data=registry(2)
        assert all('first-'+a in [r['candidate'] for r in data] for a in ticket['sequence'][H])
        for r in data:
            path=OUT/'candidates'/r['candidate']/'full'
            if not (path/'diagnosis.json').exists():inspect_failures(path,2)
            if r['score']['passed']:
                proof(r);status('R1_R2',waiting='frozen bare approved',training_enabled=False);return
        best=choose(data);put(OUT/'leaders.json',best)
        idx=len(data)-1;stall=0;lo=float('inf')
        for r in data:
            if key(r)<lo-1e-5:lo=key(r);stall=0
            else:stall+=1
        proposal_id=f'bare-{H}-{idx:05}'
        spec=challenge(data,H,idx,stall)
        if stall>=3 and stall%3==0:
            # Reopen and audit exact frozen evaluation data before rolling back.
            ref=next(t for t in data if t['candidate']==spec['parent'])
            f=OUT/'candidates'/ref['candidate']
            verify=evaluate(f/'full',2,f/'latest.npz',False)
            assert verify['strict']==ref['score']['strict'] and verify['hard']==ref['score']['hard']
            put(OUT/'rollback'/(proposal_id+'.json'),dict(from_model=data[-1]['candidate'],to=ref['candidate'],why=spec['evidence'],stall=stall,scope='new branch, optimizer from frozen best, fresh train starts',source=signature()))
        folder=OUT/'candidates'/spec['parent'];parent=folder/'latest.pt';prior=read(folder/'config.json')
        old_teacher=prior.get('teacher','R1_search')
        teacher=OUT/old_teacher if spec['arm'] in ('joint','recovery') else None
        if teacher and idx==1 and (OUT/'R1_transfer/summary.json').exists() and read(OUT/'R1_transfer/summary.json')['difficult']:
            teacher=OUT/'R1_transfer'
            spec.update(change='broader_residual_demos',expected='check transfer of expanded excitation controls on legal starts',params={k:prior[k] for k in spec['params']})
        c=proposal('R1_recovery' if H=='A' else 'R2_gait','bare',spec['arm'],ticket['seed']+idx*101+int(H=='B'),parent,ticket['starts'],ticket_hard(),spec['change'],spec['expected'],**spec['params'])
        if teacher:c['teacher']=teacher.name
        put(OUT/'decisions'/(proposal_id+'.json'),dict(**spec,stall=stall,seed=c['seed'],candidate=proposal_id,host=H))
        status('R1_R2',candidate=proposal_id,leaders=best,stall=stall,scheduled=253952,mode='bare',spent=sum(r['trained']['actual'] for r in data),last=classify(data[-1]))
        run(proposal_id,c,parent,teacher)
def ticket_hard():return read(Q/'first.json')['hard']
def main():
    os.umask(0o077)
    if sys.argv[1:]==['grant']:grant();return
    if sys.argv[1:]!=['work']:raise SystemExit(2)
    with lock(WORK/'campaign.lock'):
        put(WORK/'worker.json',dict(pid=os.getpid(),at=time.time()))
        try:run_loop()
        except InterruptedError as e:
            status('PAUSED',reason=str(e),auto_resume=False)
        except BaseException:
            path=LOG/f'fault-{int(time.time())}.txt';put(path,traceback.format_exc())
            status('BLOCKED',reason=str(path.relative_to(ROOT)),checkpoint='latest safe rollout');raise
if __name__=='__main__':main()
