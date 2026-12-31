"""Add a penalty for short recontacts in training and protect the initial motions of the parent."""
from toe_release import *
from types import SimpleNamespace
import toe_release as release
from functools import partial
from training_buffer import align,serialize_sweep
def checked_packet(job):
    i,n,w=job
    return packet_release((i,n,align(w)))
base_cost=lineage.loss_one
base_population=lineage.population
base_rules=lineage.rules
def cost_with_clearance(row,v,c):
    cost=base_cost(row,v,c)
    if not row['ok']:return cost
    d=row.get('release')
    if d is None:return cost+5.
    toe,impact,bend=c['auxiliary']
    return cost+toe*d['toe_risk']+impact*d['collision']+bend*(.35*d['locked']+.65*d['bend'])
def sample_clearance(rng,m,gen,mu,cov,top,delta,c,M):
    a=base_population(rng,m,gen,mu,cov,top,delta,c,M)
    if gen==0:
        for j,x in enumerate([[.6,0.],[-.6,0.],[0.,.84],[.8,.7],[.3,1.35]],8):
            a[j]=0.;a[j,-2:]=x
    if gen>1 and gen%4==1:
        # Re-measure the response to signed perturbations around the new leader.
        for j,x in enumerate([[.2,0.],[-.2,0.],[0.,.32],[0.,-.32]],6):
            a[j]=top;a[j,-2:]+=x
    return restrict(np.clip(a,-2.15,2.15),M,c['radius'])
def plan_guarded(path,v,j,seed):
    c=lineage.transfer_plan(path,v,j,seed)
    mode=j%4
    c.update(guarded=sha('src/guarded_transfer.py'),profile=sha('src/toe_release.py'),mesh=sha('src/contact_events.py'),groups=CHANNELS+['swing_clearance','support_flexion'],
        regularization=[1.5,.44,3.8,.95,.16][j%5],auxiliary=[[.95,1.4,1.6],[.75,1.3,4.8],[1.65,2.45,.8],[2.6,.85,1.4]][mode],
        focus=['contact','loading','impact','clearance'][mode],scale=[.28,.36,.24,.42][mode],epochs=[31,43,39,35][mode],radius=[.14,.19,.125,.17][mode])
    return c
def validate(c):
    base_rules(c)
    assert c['guarded']==sha('src/guarded_transfer.py') and c['profile']==sha('src/toe_release.py') and c['mesh']==sha('src/contact_events.py')
    assert c['regularization']>=0 and len(c['auxiliary'])==3 and min(c['auxiliary'])>=0
def install_guarded():
    lineage.CHANNELS=CHANNELS+['swing_clearance','support_flexion']
    lineage._original_sweep=serialize_sweep
    lineage.wf=SimpleNamespace(packet=checked_packet,residual=wf.residual,inverse_fit=wf.inverse_fit)
    lineage.tb=SimpleNamespace(actor=new_actor)
    lineage.rules=validate;lineage.loss_one=cost_with_clearance;lineage.population=sample_clearance
    ForkingPickler.dumps(checked_packet);ForkingPickler.dumps(serialize_sweep)
def guarded_search(folder,path,c):
    validate(c)
    lineage.fit_transfer=partial(prepare,anchor=c['regularization'])
    return lineage.transfer_search(folder,path,c)
