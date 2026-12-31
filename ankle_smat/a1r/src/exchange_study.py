"""Search only the feedback weights. Paired-contact measurements identify probe directions."""
from exchange_basis import *
def plan_exchange(path,v,j,seed):
    c=plan_tone(path,v,j,seed)
    influence=set(i for r in witnesses() for i in r['used'])
    keep=[k for k in c['normal'] if k not in influence]
    work=[k for k in c['normal'] if k in influence]
    k=j%4
    c.update(normal=keep[:-20]+work+keep[-20:],groups=EXCHANGE,stage2=sha('src/exchange_study.py'),velocity_fit=sha('src/tone_study.py'),
       local_response=sha('src/paired_loading.py'),projection=sha('src/exchange_basis.py'),perturbation=sha('queue/paired-loading.json'),
       which=j%2,stretch=[54.,58.,62.,55.][k],shift=[0.,-.95,1.75,-2.24,.77,-1.41][j%6],
       method_detail='simultaneous forefoot loading, opposite push and preserved velocity on training trajectories',
       focus=['sharing','unloading','braking','support'][k],scale=[.105,.136,.152,.091][k],radius=[.237,.266,.204,.195][k],
       regularization=[.047,.16,.36,.095,.74,.22][j%6],epochs=[51,56,59,55][k],
       gap=[1.6,2.9,1.9,2.15][k],angle_weight=[2.35,1.64,3.8,3.1][k],
       weights=[[.12,2.8,.21,4.,1.24,.47,.81],[.13,2.2,.22,4.9,.8,.31,.77],[.23,4.1,.26,3.2,1.3,.52,.74],[.18,3.3,.31,3.8,1.1,.53,.69]][k])
    return c
def validate_exchange(c):
    active.validate_stance(dict(c,groups=LABELS))
    assert c['stage2']==sha('src/exchange_study.py') and c['velocity_fit']==sha('src/tone_study.py') and c['framework']==sha('src/anchor_study.py')
    assert c['projection']==sha('src/exchange_basis.py') and c['local_response']==sha('src/paired_loading.py')
    assert c['perturbation']==sha('queue/paired-loading.json')
    assert len(EXCHANGE)==len(LABELS)==28 and c['groups']==EXCHANGE and c['which'] in [0,1]
    assert c['ancestor'] is None and c['split']=='train' and c['trainable']=='human' and c['mode']=='bare'
    assert c['population']==40 and 0<c['regularization']<=1 and abs(c['shift'])<=3. and 49<=c['stretch']<=68 and c['gap']>0
    assert all(set(v['used'])<=set(c['normal'][:-20]) for v in witnesses())
def design_exchange(rng,m,gen,mu,cov,top,d,c,M):
    if not gen:return cohort.restrict(direct(),M,c['radius'])
    x=design_tone(rng,m,gen,mu,cov,top,d,c,M)
    if gen%3==2:
        a=c['which']
        for j,ids in enumerate([[a,a+8],[3,4,11,12],[3,5,11,18],[16,17,18,19],[2,3,4],[11,12],[16,18,19],[18]]):
            shift=np.zeros(28);shift[ids]=rng.uniform(.13,.41)/(len(ids)**.35)
            x[8+j]=top+shift;x[24+j]=top-shift
    if gen%6==4:x[6:8]=top+.24*direct()[rng.choice(39,2,replace=False)+1]
    return cohort.restrict(np.clip(x,-2.,2.),M,c['radius'])
def exchange_loss(r,y,c):
    if not r['ok']:return 90.+17.*(1.-r['steps']/r['limit'])+7.*int(r['clearance']<-1.e-8)
    x=y[:808].reshape(2,4,101)
    # Same time grid, unshifted bilateral force and angle RMSE. The trailing response is not inferred by subtraction.
    def worst(a):return np.sqrt(np.mean(a**2,1)).max()
    share=(worst(x[:,3,0:10])+.98*worst(x[:,3,48:62]))*.5
    bend=worst(x[:,1,5:40])
    base=loss_tone(r,y,c)
    return float(min(84.,.75*base+c['gap']*share+c['angle_weight']*bend))
def rank_exchange(data,c,count):
    r=rank_tone(data,c,count)
    normal=[u for u,y in data[:count] if u['ok']]
    if len(normal)>=5:
        a=np.array([[u['err'][1],u['err'][3],u['speed'],abs(u['drift']),u['repeated']] for u in normal])
        center=a.mean(0)
        extra=center[0]*.69+center[1]*19.+abs(center[2]-.9)*16+center[3]*1.05+center[4]*2.8
    else:extra=38.
    return dict(r,loss=float(.74*r['loss']+extra))
def select_exchange(rows,c):
    base=rows[0]
    def value(t):
        return t['loss']+.64*t['hard']+.41*(10-t['safe'])+.27*(8-t['recovery'])
    allowed=[i for i,r in enumerate(rows) if r['eligible']>=base['eligible']-1 and r['hard']<=base['hard']+1 and r['safe']>=base['safe']-2]
    return min(allowed,key=lambda i:value(rows[i]))
@contextmanager
def install_exchange():
    patches=[(cohort,'loss_one',exchange_loss),(previous_search,'validate_branch',validate_exchange),(previous_search,'fit_branch',fit_exchange),
        (previous_search,'sample',design_exchange),(previous_search,'rank_branch',rank_exchange),(previous_search,'select_branch',select_exchange),(active,'evolve',evolve_tone)]
    backup=[(m,k,getattr(m,k)) for m,k,v in patches]
    try:
        for m,k,v in patches:setattr(m,k,v)
        yield
    finally:
        for m,k,v in backup:setattr(m,k,v)
def search_exchange(folder,path,c):
    validate_exchange(c);check()
    with install_exchange():return previous_search.refine_search(folder,path,c)
