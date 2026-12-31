"""Trajectory studies in reduced moment coordinates. All effects go through the existing muscle policy."""
from axis_basis import *
import guarded_transfer as protection
import transfer_fit as cohort
from functools import partial
def canonical_candidates():
    v=np.zeros((8,len(NAMES_AXIS)))
    v[1,1:5]=.4;v[2,:3]=.4
    v[3,[0,1,2,3,4,10,13,14,15]]=np.array([1.,.8,.46,.88,.62,.5,.6,.5,.4])*.4
    v[4]=v[3]*.55;v[5,[10,13,14,15]]=[.2,.3,.16,.08]
    v[6,[0,1,2,7,10,12]]=[.11,.18,.15,-.1,.15,.18]
    v[7,[2,3,4,5,11,12,13]]=[.35,.22,.15,.2,.13,-.12,.24]
    return v
def generation(rng,m,gen,mu,cov,top,delta,c,M):
    z=protection.base_population(rng,m,gen,mu,cov,top,delta,c,M)
    templates=canonical_candidates()
    if gen==0:z[:8]=templates
    elif gen%4==1:
        ids=[1,2,3,5]
        for j,a in enumerate(ids):
            z[6+j]=top+.31*templates[a]
            z[10+j]=top-.31*templates[a]
    elif gen%4==3:
        for j,a in enumerate([.84,1.13,1.31]):z[6+j]=a*top
    return cohort.restrict(np.clip(z,-1.5,1.5),M,c['radius'])
def load_loss(row,y,c):
    v=protection.cost_with_clearance(row,y,c)
    if not row['ok']:return v
    if not row.get('release'):return v
    # Charge the worse loaded knee against the fixed unshifted reference, and retain swing.
    d=y[:808].reshape(2,4,101)
    load=np.sqrt(np.mean(d[:,1,:47]**2,1))
    swing=np.sqrt(np.mean(d[:,1,52:94]**2,1))
    phase=np.sqrt(np.mean(d[:,3,42:61]**2,1))
    touchdown=np.sqrt(np.mean(d[:,3,np.r_[:6,95:101]]**2,1))
    return v+float(np.array([np.max(load),np.max(swing),np.max(phase),np.max(touchdown)])@c['shape'])
def configure_axes():
    protection.install_guarded()
    cohort.CHANNELS=NAMES_AXIS
    cohort.tb=SimpleNamespace(actor=apply_axes)
    cohort.loss_one=load_loss;cohort.population=generation
    assert cohort.wf.packet is checked_packet
def plan_axes(path,v,j,seed):
    c=protection.plan_guarded(path,v,j,seed)
    mode=j%4
    c.update(operator=sha('src/axis_study.py'),mechanics=sha('src/muscle_axis.py'),geometry=sha('src/axis_basis.py'),groups=NAMES_AXIS,
        focus=['recruitment','compliance','impact','loading'][mode],regularization=[.55,1.45,.23,.9,.12][j%5],epochs=[42,48,54,37][mode],
        radius=[.098,.138,.155,.085][mode],scale=[.095,.15,.13,.086][mode],timing=[.96,.95,.98,.94][mode],knots=[1,2,1,3,2][j%5],
        auxiliary=[[.8,1.25,2.],[.6,1.5,4.],[.9,2.1,1.4],[1.25,.85,4.6]][mode],
        shape=[[1.8,.32,.52,.36],[2.9,.4,.3,.26],[.7,.5,.5,.9],[3.4,.66,.31,.24]][mode])
    return c
def axes_rules(c):
    protection.validate(c)
    assert c['mechanics']==sha('src/muscle_axis.py') and c['geometry']==sha('src/axis_basis.py') and c['operator']==sha('src/axis_study.py')
    assert c['groups']==NAMES_AXIS and len(c['shape'])==4 and min(c['shape'])>=0
def study_axes(folder,path,c):
    axes_rules(c)
    cohort.fit_transfer=partial(fit_axes,anchor=c['regularization'])
    return cohort.transfer_search(folder,path,c)
