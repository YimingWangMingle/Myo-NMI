"""Search repeated front and rear action changes in the original 67-input actor."""
from impact_basis import *
import grid_study as previous
import support_archive as archive
import contextlib
fit_grid=previous.recruitment
from provenance import producer,evidence_digest
def settings(path,v,j,seed):
    c=previous.settings(path,v,j,seed);k=j%4
    # The additional pilot windows are all among normal[0:45]. Reserve two further independent sets.
    reserve=[i for i in c['normal'] if i not in v['normal'][:45]][-20:]
    c['normal']=[i for i in c['normal'] if i not in reserve]+reserve
    c.update(family=sha('src/impact_study.py'),outer=sha('src/impact_run.py'),basis=sha('src/impact_basis.py'),example=sha(SOURCE),
        method='project repeated heel approach and load transfer from reversible short action changes',
        focus=['front','trailing','matched','response'][k],offset=[1,0,0,-1][k],amplitude=[.58,.56,.64,.48][k],
        observed=[.24,.0,.47,.20][k],guard=[.76,.52,.55,.47][k],ridge_fit=[.00028,.00034,.00018,.00027][k],
        radius=[.31,.32,.328,.28][k],scale=[.077,.109,.093,.079][k],epochs=[96,90,108,96][k],
        weights=[[.26,2.8,.4,4.85,1.09,.8,.96],[.21,2.04,.44,4.4,1.22,.82,1.12],[.25,3.52,.38,4.64,1.39,.97,1.05],[.31,2.89,.49,4.1,1.68,.9,1.08]][k])
    return c
def validate(c,*,archived=False):
    def source(p):return producer(p,'grid' if p in ('src/support_archive.py','src/contact_grid.py') else 'impact') if archived else sha(p)
    assert c['basis']==source('src/impact_basis.py') and c['example']==sha(SOURCE)
    assert c['family']==source('src/impact_study.py') and c['outer']==source('src/impact_run.py')
    assert c['offset'] in (-1,0,1) and 0.<=c['observed']<.9 and .1<=c['amplitude']<=.75
    assert set(c['normal'][-20:]).isdisjoint(read('queue/stride.json')['normal'][:45])
    v=read('queue/stride.json')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8 and c['count']==32
    assert c['signal_sha']==sha(REF) and c['signals']==signals_reference()
    assert c['archive']==source('src/support_archive.py') and c['packet']==source('src/contact_grid.py')
    assert sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert set(c['normal'][-20:]).isdisjoint(v['normal'][:27])
    assert 260<=c['frames']<=380 and c['starts'] in (2,3) and c['window'] in (8,10,12)
    assert c['epochs']%c['window']==0 and 88<=c['epochs']<=108 and len(c['weights'])==7 and min(c['weights'])>0.
    assert .12<=c['radius']<=.4 and .03<=c['scale']<=.14 and 0.<c['guard']<.8 and .0001<=c['ridge_fit']<=.001 and abs(c['shift'])<.08
    evidence()
def fit_basis(w,seq,c):
    beta,info,x=fit_grid(w,seq,c)
    change,diag,X=project(w,seq,c)
    # Replace one weakly weighted template per bin. Eight axes vary on either side of landing.
    beta[::13]=change
    assert beta.shape==(104,26,129) and np.isfinite(beta).all()
    return beta,dict(info,impact=diag),X
def directions(k):
    v=np.zeros((5,DIM))
    v[:,::13]=np.array([[0.,1.,1.,0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,1.,1.,0.],
                  [0.,1.,1.,0.,0.,1.,1.,0.],[.3,1.,.65,.34,.23,.46,.77,.42],[0.,1.,1.,0.,0.,-.45,-.55,0.]])
    return np.roll(v,k%len(v),axis=0)
def evolution(take,book,c,rng,g,M,velocity,scale):
    # Re-score signed versions of the paired perturbation alongside the ordinary feedback search.
    leader=frontiers(book)[[0,1,0,2,3,4,0,1,3,0][g%10]]
    origin=leader['parameters']
    def structured(label,z):
        if label=='sample':
            assert z.shape==(20,DIM)
            p=directions(g//2)
            if g==0:steps=np.vstack([p,p*.48])
            else:
                steps=z[:10]-origin
                steps[:5]=p*[.31,.66,.23,.15,.37][g%5]+steps[:5]*.55
                steps[5:,::13]*=2.
            if g==0:steps*=np.r_[np.array([.86,.43,.51,.48,.53]),np.array([.62,.3,.36,.47,.56])][:,None]
            z[:]=cf.restrict(np.clip(origin+np.vstack([steps,-steps]),-3.45,3.45),M,c['radius'])
        return take(label,z)
    return archive.evolve(structured,book,c,rng,g,M,velocity,scale)
def search_panel(round_no,book,pool,c,rng,M):
    vel=np.zeros(DIM);scale=c['scale']*(.82 if round_no%2 else 1.)
    steps=[]
    for g in range(c['window']):
        old=vel.copy()
        vel,scale,rec=evolution(lambda label,z:pool(label,g,z),book,c,rng,g,M,vel,scale)
        rec['improved']=rec['loss']<rec['initial']
        if not rec['improved']:
            rec['applied']=-1;vel=.62*old;scale=max(.009,rec['scale']*.78)
        steps.append(rec)
    return steps,frontiers(book)
def nominate(results):
    a=results[0]
    options=[k for k,b in enumerate(results) if b['eligible']>=a['eligible'] and b['hard']<=a['hard']
        and b['safe']>=a['safe'] and b['recovery']>=a['recovery']-1]
    def quality(i):
        q=results[i]
        if q['median'] is None:return q['loss']+400.
        m=q['median']
        return .58*q['loss']+4.2*m[3]/P['tol'][3]+2.2*m[1]/P['tol'][1]+.87*m[4]/P['tol'][4]
    return min(options,key=quality)
@contextlib.contextmanager
def adaptation():
    # The worker is single-writer. Bind just the four search hooks for this call and restore them even on failure.
    swaps=dict(validate=validate,recruitment=fit_basis,propose=search_panel,nominate=nominate)
    saved={k:getattr(previous,k) for k in swaps}
    try:
        for k,f in swaps.items():setattr(previous,k,f)
        yield
    finally:
        for k,f in saved.items():setattr(previous,k,f)
def optimization(folder,path,c):
    validate(c)
    with adaptation():
        return previous.optimization(folder,path,c)
def install_impact():
    prior.optimization=optimization
    prior.install_deep()
