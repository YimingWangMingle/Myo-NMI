"""Distributed A0 checks. Each host owns its outputs, all inputs are pinned."""
from trials import *
from resources import lease,Monitor,capacity
import subprocess,platform,importlib.metadata as meta
from concurrent.futures import wait,FIRST_COMPLETED
H=os.environ['H']
assert H in ('A','B')
K=A0/'crosscheck'/H

def inspect():
    preflight();field()
    keys=verify_inputs()
    orig=Path.home()/'h2/seed'
    for fn in ['train.npz','wide.npz','challenge.npz','h1_selected.npz']:
        assert sha(orig/fn)==sha(SEED/fn)
    formal={}
    if H=='A':
        p=Path.home()/'c2/results/starts/test.json'
        z=read(p);rules=sha(p.with_suffix('.rules'))
        assert z['rules']==rules and z['bins']==[5]*6 and len(set(z['sources']))==30
        assert min(z['sources'])>=3650 and max(z['sources'])<4480
        formal=dict(lock_sha=sha(p),recorded_bank_digest=z['digest'],counts=z['bins'],rules=rules,
                    present=p.with_suffix('.npz').exists(),data_opened=False)
    import torch
    torch.set_num_threads(1)
    assert torch.__version__==P['environment']['torch']
    cp=A0/'checkpoints/human.pt'
    assert sha(cp)==read(cp.with_suffix('.sha.json'))['digest']
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    assert ck['step']==P['environment']['H1_extra']+P['environment']['H1_parent']
    h,_=host();_,wr=h.inputs()
    for arr1,arr2 in zip(wr,ck['actor'].values()):np.testing.assert_array_equal(arr1,arr2.numpy())
    code={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.yaml','.py')}
    put(K/'preflight.json',dict(resources=capacity(),split=keys,formal_metadata=formal,
          cpu=platform.machine(),h1=sha(cp),keys=sorted(ck.keys()),steps=ck['step'],code=code,
          packages={s:meta.version(s) for s in ('numpy','mujoco','torch','matplotlib','pillow')}))

def task(desc):
    role,idx=desc
    if role=='old':
        h,_=host();b,w=h.inputs()
        rec=h.run(idx,b,w,0,4500,K/'legacy')
        return dict(old=idx,ticks=round(rec['elapsed_s']*50))
    if role=='short':
        r,_,v,z=simulate(idx,2,'wide',5)
        compressed(K/(idx+'.npz'),qpos=v['qpos'],action=v['action'],vgrf_N=v['vgrf_N'],force=z[:,:,7])
        return dict(short=idx,ticks=r['ticks'])
    if role=='test':
        _,an=host()
        f=(an.KIT/'verify.py' if idx=='v11' else A/'test_bridge.py')
        s=subprocess.run([sys.executable,'-B',str(f)],cwd=f.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        put(K/(idx+'.log'),s.stdout.decode())
        if s.returncode or b'Ran 7 tests' not in s.stdout:raise RuntimeError(idx)
        return dict(check=idx,ticks=0)
    if role=='bench':
        import bench
        bench.sweep()
        return dict(sweep=True,ticks=0)
    if role=='moving':
        import bench
        bench.moving()
        return dict(moving=True,ticks=0)
    r=job(role,idx)
    return r

def run():
    lease(600);inspect()
    role='passive' if H=='A' else 'bare'
    q=[('test','v11' if H=='A' else 'bridge')]+[('short',m) for m in ('bare','phase')]
    q+=[('old',m) for m in (['passive','pulse'] if H=='A' else ['bare','mass'])]
    if H=='A':q.append(('bench',0))
    q+=[(role,i) for i in [2]+[k for k in range(24) if k!=2]]
    if H=='A':q.append(('moving',0))
    done=read(K/'queue.json') if (K/'queue.json').exists() else {}
    q=[d for d in q if str(d) not in done]
    watch=Monitor(K/'cpu.jsonl');n=watch.c['workers']
    pending={};start=time.monotonic();total=0
    with ProcessPoolExecutor(n) as pool:
        while q or pending:
            lease(120)
            while q and len(pending)<n:
                d=q[0]
                if d[0]=='moving' and not paths('passive',2)[0].exists():break
                q.pop(0);pending[pool.submit(task,d)]=d
            if not pending:raise RuntimeError('missing prerequisite')
            finished,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for f in finished:
                d=pending.pop(f);r=f.result();total+=r['ticks']
                done[str(d)]=r
                put(K/'queue.json',done)
                print(d,r['ticks'],len(done),round(time.monotonic()-start,2),flush=True)
            watch.record(total,len(pending),'queue tail' if not q else '')
    watch.record(total,0,'complete',True)
    table(K/'baseline.csv',[r for r in done.values() if 'mode' in r])
    put(K/'finished.json',dict(count=len(done),seconds=time.monotonic()-start,steps=total))

if __name__=='__main__':
    with lock(ROOT/'ops/locks/cross'):
        run()
