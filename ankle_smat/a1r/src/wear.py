"""Human-only mass-only training wrapper, unmodified official models for all scoring."""
from host_gate import require_worker
require_worker()
import copy
from basis import *
from intervention import CycleLane
from cycle import proof,registry,status
from selector import choose,inspect_failures,classify,deviations
from block import proposal,run,validate_candidate
from tasks import Q,OUT,WORK,LOG,check,simulate
import intervention,ppo
LEVELS=(.26,.52,.78,1.04)
def build_course(kg):
    if kg not in LEVELS:raise ValueError('mass course disabled')
    _,demo,ex=load();cfg=copy.deepcopy(ex.read_config())
    parts=cfg['installation_reference']['payload_per_side']
    fraction=kg/1.04
    for part in parts:part['mass_kg']*=fraction
    e=demo.Trial('mass',bank('train'),cfg)
    assert not e.suit and e.nsub==24 and e.m.opt.timestep==DT
    return e
def verify_course():
    official=make('mass','train');m=official.m
    base=make('bare','train').m.body_mass.sum();proofs={}
    ids=[m.body(f'ankle_{n}_{s}').id for n in ['pack','band','brace'] for s in 'rl']
    for kg in LEVELS:
        e=build_course(kg);q=e.m
        assert abs(q.body_mass.sum()-base-kg)<1e-10
        for k in ['body_pos','body_ipos','body_quat','body_iquat','body_parentid','geom_pos','jnt_range','geom_size','geom_solref','actuator_gainprm']:
            np.testing.assert_array_equal(getattr(m,k),getattr(q,k))
        scales=np.ones(m.nbody);scales[ids]=kg/1.04
        np.testing.assert_allclose(q.body_mass,scales*m.body_mass,rtol=1e-14,atol=1e-15)
        np.testing.assert_allclose(q.body_inertia,scales[:,None]*m.body_inertia,rtol=1e-14,atol=1e-15)
        if kg==1.04:
            for env in (e,official):env.reset(0)
            act=load()[1].actor(weights(T/'latest.npz'),obs(official))
            for env in (e,official):env.step(act,np.zeros(2))
            np.testing.assert_array_equal(e.d.qpos,official.d.qpos);np.testing.assert_array_equal(e.d.qvel,official.d.qvel)
        proofs[str(kg)]=dict(delta=q.body_mass.sum()-base,mass=arr(q.body_mass),inertia=arr(q.body_inertia))
    assert valid()
    return proofs
class CourseLane(CycleLane):
    def __init__(self,mode):
        super().__init__(mode)
        if mode=='mass':
            from adapt import init_lane
            self.e=build_course(float(os.environ['MASS_COURSE_KG']))
            self.e.reset(0);init_lane(self)
def awarded(folder,mode):
    cid=2 if mode=='bare' else 5
    s=read(folder/'full/result.json');v=read(folder/'reload/result.json')
    assert s['score']==v['score'] and s['score']['passed'] and s['score']['cid']==cid
    assert s['score']['n']==24 and s['score']['strict']>=22 and s['score']['hard']==0 and s['score']['hits']==7
    wh=sha(folder/'latest.npz');r=read(folder/'trained.json')
    assert r['snapshot']==sha(folder/'latest.pt')==read(folder/'latest.sha.json')['digest']
    assert s['score']['policy']==wh==r['model'] and read(folder/'config.json')['lock']==valid()
    return wh
def cross(mode):
    if mode not in ('bare','passive'):raise ValueError('mode')
    path=ROOT/'exchange'/('approved-'+mode)
    wh=awarded(path,mode)
    actor=load()[1];inputs=np.array(actor.IDENTITY['human_in'],np.float32)
    result=dict(weights=wh,action=arr(actor.actor(weights(path/'latest.npz'),inputs)),trajectories={})
    for cid in C:
        r=simulate(cid,0,seconds=.5,policy=path/'latest.npz')
        result['trajectories'][cid]=[r[k] for k in ('q_hash','v_hash','action_hash')]
    put(LOG/(mode+'-cross.json'),result);print(hashlib.sha256(jsonstr(result).encode()).hexdigest())
def issue(mode):
    assert H=='A' and mode in ('bare','passive')
    path=ROOT/'exchange'/('approved-'+mode);wh=awarded(path,mode)
    records=read(ROOT/'exchange'/(mode+'-cross.json'))
    assert records['A']==records['B']==read(LOG/(mode+'-cross.json')) and records['A']['weights']==wh
    put(Q/('after-'+mode+'.json'),dict(issuer=H,approved=mode,sha=wh,lock=valid(),until=read('inputs/lease.json')['stop'],next='R3_R4' if mode=='bare' else 'final',scope='A1-R',at=time.time()))
def require(mode):
    check()
    q=read(Q/('after-'+mode+'.json'))
    assert q['scope']=='A1-R' and q['issuer']=='A' and q['approved']==mode and q['lock']==valid()
    assert q['sha']==awarded(ROOT/'exchange'/('approved-'+mode),mode) and q['until']>time.time()
    return q
def course():
    with intervention.lock(WORK/'adaptation.lock'):
        ticket=require('bare')
        assert ticket['next']=='R3_R4'
        intervention.install();ppo.Lane=CourseLane
        parent=ROOT/'exchange/approved-bare/latest.pt'
        t=read(Q/'first.json');put(LOG/'course-validation.json',verify_course())
        n=0
        if H=='A':
            for k,kg in enumerate(LEVELS):
                if (Q/'freeze-wear').exists():return
                check();os.environ['MASS_COURSE_KG']=str(kg)
                name=f'mass-A-{k+1:02}';n+=1
                c=proposal('R3_mass','mass','gait',t['seed']+n,parent,t['legal'],[],f'mass_{kg:g}','preserve stable gait with inertially consistent training-only mass')
                c.update(course_kg=kg,intervention=dict(cycle=1.,pre=.75))
                status('R3_mass',level=kg,candidate=name,reference=ticket['sha'])
                if not (OUT/'registry'/(name+'.json')).exists():run(name,c,parent)
                r=read(OUT/'registry'/(name+'.json'))
                # Compare in the original 1.04 kg environment. Carry forward the best full-mass performer.
                rows=registry(3)
                pick=choose(rows)['balanced'];parent=OUT/'candidates'/pick/'latest.pt'
                put(OUT/'course'/(name+'.json'),dict(kg=kg,selection=pick,explanation='one complete matched rollout budget per level, carry forward the best official 1.04 kg validation parent',result=r['score']))
        while not (Q/'freeze-wear').exists() and not (OUT/'approved-passive.json').exists():
            check();rows=registry(5);n=len(rows)+(4 if H=='A' else 0)+1
            for r in rows:
                if r['score']['passed']:
                    proof(r);status('R4_passive',training_enabled=False,waiting='handoff and cross-platform audit');return
            change='passive-v14';kw={};extra=dict(cycle=1.,pre=.75);effect='adapt to unchanged mass, damping and recoil'
            if rows:
                lead=choose(rows);best=lead['balanced'];parent=OUT/'candidates'/best/'latest.pt'
                failures=inspect_failures(parent.parent/'full',5)
                diag=classify(next(r for r in rows if r['candidate']==best))
                put(OUT/'passive-review'/(str(n)+'.json'),dict(leaders=lead,diagnosis=diag,failures=failures))
                if diag['errors']['speed'] and n%4==1:
                    kw['speed']=4.+(n%7);change='pace';effect='recover step length and forward speed'
                elif diag['errors']['alternating'] and n%4==2:
                    kw['reward']=dict(weights=[1.8,.8,1.6,.6,.6,.25,.35,.5,1.+n%5,.2],focus=.0,gain=1.);change='repeated_contact';effect='reduce repeated toe contacts'
                elif (diag['hard'] or diag['early']) and n%4==3:
                    kw['rom']=4.+n%12;change='passive_limit';effect='preserve ankle range under load'
                else:
                    extra.update(cycle=(n%9+1)*.45);change='whole_stride';effect='recalibrate loading in a changed passive state'
            name=f'passive-{H}-{n:05}'
            c=proposal('R4_passive','passive','gait',t['seed']+n,parent,t['legal'],[],change,effect,**kw)
            c.update(intervention=extra,command_N=[0.,0.],arm='mass_course' if H=='A' else 'direct',matched_budget=n*253952)
            status('R4_passive',candidate=name,reference=ticket['sha'],arm=c['arm'],budget=n*253952)
            run(name,c,parent)
def replay_final():
    with intervention.lock(WORK/'final.lock'):
        assert require('passive')['next']=='final'
        require('bare')
        for mode in ('bare','passive'):
            path=ROOT/'exchange'/('approved-'+mode)
            for cid in C:
                status('final',training_enabled=False,replay=[mode,cid])
                r=validate_candidate('approved-'+mode,read(path/'config.json'),path,condition_id=cid,prefix='cross-'+str(cid),screen=False)
                put(OUT/'final'/f'{mode}-{cid}.json',r)
        status('delivery',training_enabled=False,science_gate='PENDING_CROSS_CHECK')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['validate-mass']:print(jsonstr(verify_course()))
    elif a==['adapt']:course()
    elif a==['final']:replay_final()
    elif len(a)==2 and a[0] in ('cross','issue'):{'cross':cross,'issue':issue}[a[0]](a[1])
    else:raise SystemExit(2)
