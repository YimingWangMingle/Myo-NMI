"""Create an isolated A0-R workspace from a read-only private input tree."""
from pathlib import Path as F
import hashlib,json,os,shutil,sys
import numpy as np
def read(p):return json.loads(F(p).read_text())
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    p=F(p);p.parent.mkdir(parents=True,exist_ok=True)
    s=json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2)+'\n'
    if p.is_file():assert p.read_text()==s,str(p)
    else:p.write_text(s)
def copy(p,q):
    q=F(q);q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():shutil.copyfile(p,q)
    assert digest(p)==digest(q)
def prepare(base,kits):
    base=base.resolve();a=base/'inputs/private/AnkleIntro'
    files={}; used={}
    for v,k in kits.items():
        rt=F('runtime')/v
        files[v]={f.name:digest(f) for f in sorted(k.iterdir()) if f.is_file() and not f.name.startswith('.')}
        names=['exosuit.json','verify.py','exosuit.py','metrics.py']+(['demo.py','integration.py'] if v=='14' else [])
        for n in names:
            copy(k/n,rt/'kit'/n)
            if v=='11':assert digest(k/n)==digest(next((base/'inputs').glob('*MyoSuite*v1.1*'))/n)
        used[v]={n:files[v][n] for n in names}
        b=rt/'private/AnkleIntro';copy(a/'demo.py',b/'demo.py')
        # Only redirect the host's package locator. The vendor modules stay byte identical.
        lines=(a/'ankle.py').read_text().splitlines(keepends=True)
        assert sum(x.startswith('KIT = ') for x in lines)==1
        bridge=''.join('KIT = HERE.parents[1] / "kit"\n' if x.startswith('KIT = ') else x for x in lines)
        (b/'ankle.py').write_text(bridge)
        copy(a/'vendor/SMAT-Exo/configs/stage1_baseline_gait.json',b/'vendor/SMAT-Exo/configs/stage1_baseline_gait.json')
        copy(a.parent/'H2/Results/A/results/identity.json',b.parent/'H2/Results/A/results/identity.json')
    save('logs/originals.json',dict(packages={v:dict(path=str(p.resolve()),files=files[v]) for v,p in kits.items()},
             host_original={n:digest(a/n) for n in ('ankle.py','demo.py')},required=used))
    save('inputs/versions.json',used)
    for p in (base/'A0/configs/field').rglob('*'):
        if p.is_file() and not p.name.startswith('.'):copy(p,F('inputs/field')/p.relative_to(base/'A0/configs/field'))
    for n in ['dev_reference.json','dev_reference.npz','starts/dev.npz','starts/cohort.json','starts/rule.json']:
        copy(base/'reference'/n,F('reference')/n)
    for n in ('common.py','gait.py','trials.py','resources.py','protocol.yaml'):
        copy(base/'src/ankle_smat'/n,F('runtime/eval')/n)
    pol='sequential-056-bare';p=base/'A1/checkpoints/A'/pol
    for n in ('latest.pt','latest.npz','latest.sha.json','progress.json','config.json'): copy(p/n,F('inputs/policy')/n)
    ev=base/'A1/evaluation/A'/pol;g=read(ev/'gate.json')
    assert g['weights']==digest(p/'latest.npz') and g['starts']==digest('reference/starts/cohort.json') and g['input_speed']==.9
    assert digest('reference/dev_reference.npz')==g['reference'] and g['protocol']==digest('runtime/eval/protocol.yaml')
    assert digest(p/'latest.pt')==read(p/'latest.sha.json')['digest']
    assert read(p/'latest.sha.json')['steps']-7995392-151552==4063232
    save('inputs/policy/previous.json',dict(gate=g,records=[{k:read(ev/'90'/f'{i:02}.json')[k] for k in ('index','nsub','strict','hard','fall','init_hash','speed_m_s','lateral_m','trajectory')}for i in range(24)]))
    sources={}
    for key,f,s in [('A0',base/'A0/trajectories/passive-02.npz',read(base/'A0/evaluation/moving.json')['sha256']),('A56',ev/'90/18.npz',read(ev/'90/18.json')['trajectory'])]:
        assert digest(f)==s
        target=F('inputs')/(key+'.npz')
        with np.load(f,allow_pickle=False) as z:
            a=z['physics'];assert len(a)==108000 and np.array_equal(a[:-1,:,1],a[1:,:,0])
            args=dict(q=np.vstack([a[:,:,0],a[-1,:,1]]),hit=z['hit'])
            if key=='A0':args.update(span=a[:,:,9],force=a[:,:,7])
            if not target.exists():np.savez_compressed(target,**args)
            with np.load(target) as y:assert all(np.array_equal(y[k],args[k]) for k in args)
            sources[key]=dict(archive=s,extracted=digest(target),events=hashlib.sha256(z['hit'].tobytes()).hexdigest(),source=str(f.relative_to(base)))
    cohort=read('reference/starts/cohort.json')
    assert digest('reference/starts/dev.npz')==cohort['sha256'] and digest('reference/starts/rule.json')==cohort['rule']
    save('inputs/paths.json',sources)
    save('inputs/lease.json',{'stop':read(base/'ops/lease.json')['stop']})
    with np.load('reference/starts/dev.npz') as b:
        assert set(b['split'])=={'dev'} and b['source'].tolist()==cohort['source']
        starts=[hashlib.sha256(x.tobytes()).hexdigest() for x in b['state']]
    assert len(set(starts))==24
    save('inputs/start-lock.json',dict(starts=starts,source=cohort['source'],seeds='deterministic; no RNG / PPO',seed_hash=hashlib.sha256(b'deterministic-0').hexdigest()))
    print('verified',g['job'],g['input_speed'],len(starts),len(files['11']),len(files['14']),sources['A0']['archive'][:10])
if __name__=='__main__':prepare(F(sys.argv[1]),dict(zip(('11','14'),map(F,sys.argv[2:]),strict=True)))
