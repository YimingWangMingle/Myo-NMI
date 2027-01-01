import sys as _a1sys
from pathlib import Path as _A1Path
_a1sys.path.insert(0,str(_A1Path(__file__).resolve().parents[1]/"src"))
from host_gate import require_worker
require_worker()
import os,hashlib,json,shutil,subprocess
from pathlib import Path as F
import numpy as np
def load(f):return json.loads(F(f).read_text())
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(f,d):
    f=F(f)
    s=json.dumps(d,ensure_ascii=False,indent=2,sort_keys=True)+'\n'
    if f.exists():assert f.read_text()==s,f
    else:f.write_text(s)
def copy(f,g):
    g=F(g);g.parent.mkdir(parents=True,exist_ok=True)
    if not g.exists():shutil.copyfile(f,g)
    assert sha(f)==sha(g)
def init(z,p,v):
    base='7aac647344e51e025e7e0140cecdec9aa678e0a6'
    assert load(z/'logs/delivery.json')['commit']==base and load(z/'state.json')['status']=='STOPPED_AFTER_A0R'
    assert subprocess.check_output(['git','-C','checkout','rev-parse','HEAD'],text=True).strip()==base
    assert (p/'STOP').exists() and (z/'STOPPED_AFTER_A0R').exists()
    files=load(z/'lock.json')['files']
    for name in ['inputs/field','inputs/policy','inputs/start-lock.json','inputs/lease.json','runtime/14','runtime/eval','reference']:
        a=z/name
        for f in ([a] if a.is_file() else a.rglob('*')):
            if not f.is_file() or f.name.startswith('.'):continue
            k=str(f.relative_to(z))
            assert k in files and sha(f)==files[k],k
            copy(f,k)
    orig=load(z/'logs/originals.json')['packages']['14']['files']
    assert orig=={x.name:sha(x) for x in v.iterdir() if x.is_file() and not x.name.startswith('.')}
    for k,d in orig.items():copy(v/k,F('runtime/14/kit')/k)
    for k in load(z/'inputs/versions.json')['14']:assert sha(F('runtime/14/kit')/k)==orig[k]
    train=p/'inputs/private/H2/Results/A/seed/train.npz'
    assert sha(train)==load('runtime/14/private/H2/Results/A/results/identity.json')['assets']['train.npz']
    copy(train,'inputs/train.npz')
    with np.load(train) as x,np.load('reference/starts/dev.npz') as y:
        assert len(x['state'])==96 and set(x['split'])=={'train'} and len(y['state'])==24 and set(y['split'])=={'dev'}
        assert set(x['source']).isdisjoint(y['source']) and not set(map(bytes,x['state']))&set(map(bytes,y['state']))
    with np.load('reference/dev_reference.npz') as x:
        tol=x['steady_tol'];assert np.array_equal(tol.round(4),[17.8156,7.4583,7.8093,.0712,15.6372,.1276,.0289])
        assert x['steady_subjects_curves'].shape[0]==7
    assert load('inputs/policy/latest.sha.json')['steps']==12210176
    assert sha('inputs/policy/latest.pt')==load('inputs/policy/latest.sha.json')['digest']
    baseline={}
    for cid in [2,3,5]:
        for i in range(24):
            f,=z.glob(f'trajectories/closed/*/closed-14-{cid:02}-{i:02}.json')
            r=load(f)['result']
            baseline[f'{cid}-{i}']={k:r[k] for k in ('host','index','mode','source','init_hash','q_hash','v_hash','action_hash','fall','elapsed_s','strict','complete','hard','hard_force','hard_human','errors','gait')}
    save('inputs/controls.json',baseline)
    copy('checkout/ankle_smat/human_train.py','runtime/ppo_original.py')
    for k in ('common.py','gait.py','trials.py','resources.py','protocol.yaml'):
        assert F('checkout/ankle_smat',k).read_bytes().rstrip()==F('runtime/eval',k).read_bytes().rstrip(),k
    config=load('runtime/eval/protocol.yaml')
    save('protocol.yaml',dict(scope='A1-R',stop_after='A1-R',stages=['R0_baseline','R1_recovery','R2_gait','R3_mass','R4_passive','final'],
        trainable=['human_actor','human_critic'],command_N=[0,0],device='v1.4',base=base,policy='sequential-056-bare',inherited=4063232,source_steps=8146944,
        observation=67,excitation=26,normalizer=config['environment']['normalizer'],Hz=[1200,50],speed=.90,per_action=24,
        train=96,dev=24,screen_dev=[0,4,8,12,16,20],seed=142056,screen_train=[0,16,32,48,64,80],screen_seconds=[5,30],sealed=['30 formal starts','3 independent people'],
        reference='7 development subjects, shared reward and selection',tol=tol.tolist(),gate=config['gates']['strict'],evaluation='ankle-1.1',strict_min=22,hard_max=0,natural_min=7,seconds=90,
        conditions={'2':'bare','3':'mass','5':'passive'},ppo={k:config['ppo'][k] for k in ('rollout','horizon','aligned_steps','epochs','batch','gamma','gae','grad_norm','clip','kl')},
        search=['training reward','BC','CEM horizon and residual basis','train reset distribution','Adam learning rate','PPO KL early stop','seed','regularization'],
        rule='Single frozen policy per condition. Exact medians of worse sides, complete cases only. Independent aggregate and full reload required. No automatic A2.',
        curriculum='Mass-only direct full 1.04 kg if intermediate inertia scaling cannot be verified. No device optimization.'))
    paths={str(f):sha(f) for n in ('inputs','reference','runtime') for f in F(n).rglob('*') if f.is_file() and not f.name.startswith('.')}
    save('inputs.lock.json',dict(files=paths,full_v14=orig,protocol=sha('protocol.yaml'),spec=sha('logs/protocol.md'),git=base,a0r=sha(z/'lock.json'),version='ankle-1.1',policy=sha('inputs/policy/latest.npz')))
    print('locked',len(paths),len(orig),len(baseline),sha('inputs.lock.json'))
if __name__=='__main__':init(*(F(os.environ[n]) for n in ('Z','P','V')))
