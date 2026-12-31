"""Estimate how proposed policies alter the measured knee reaction and the signed seven gait errors."""
from moment_probe import *
import tangent_fit as constrained
def pairs(rng,k,sigma):
    d=rng.normal(size=(12,44))
    # Rotate groups of isolated and coupled changes, and retain full-rank exploration.
    for j in range(6):
        d[j,:34]*=.4
        d[j,34:]*=1.35
        if j%2==0:d[j,34+((k+j)%10)]+=1.78
        if j%2==1:d[j,22+(k+j)%12]+=1.55
    d[6:9,11:22]=0.
    d[9:11,:11]=0.
    d[10:]*=.6
    return sigma*d
def residuals(groups,c):
    y=np.array([[v for r,v in g] for g in groups])
    root=constrained.transfer(y,c['weights'])
    knee=np.array([[r['knee'] for r,v in g] for g in groups])
    assert knee.shape==(len(groups),y.shape[1],2,4)
    k,z=c['stop_cost']
    stop=(knee[...,0]-4.)/32.
    locked=knee[...,1]
    angle=(knee[...,2]-10.)/8.
    df=(knee[...,3]-7.)/6.
    values=np.stack([stop*np.sqrt(k),locked*np.sqrt(z),angle*1.65,df*.6],-1)
    return root,values.reshape(len(groups),-1)/np.sqrt(2*y.shape[1])
def propose_update(center,pop,d,c):
    assert len(pop)==24 and d.shape==(12,44)
    ix=[j for j in range(12) if all(r['ok'] for r,v in pop[j]+pop[j+12])]
    report=dict(pairs=len(ix),fit=False)
    if len(ix)<4 or not all(r['ok'] for r,v in center):return None,report
    groups=[center]+[pop[j] for j in ix]+[pop[j+12] for j in ix]
    motion=np.array([signals(g) for g in groups])
    lhs=.5*(motion[1:len(ix)+1]-motion[1+len(ix):])
    delta=-.4*np.clip(motion[0],[-1.5,-.75],[1.5,.75])
    gait,reaction=residuals(groups,c)
    updates=[]
    for j in range(3):
        data=gait if j==0 else np.hstack((gait,reaction*(1. if j==1 else 2.4)))
        u,v=np.split(data[1:],2)
        foot=.5*(u-v);bias=.5*(u+v)-data[0]
        reg=.5*np.sum(bias*bias,1)+.033*np.sum(foot*foot,1)+.005
        gram=foot@foot.T+np.diag(reg);grad=-foot@data[0]
        free,change=constrained.tangent(gram,grad,lhs,delta)
        same=constrained.tangent(gram,grad,lhs,np.zeros(2))[1]
        for coeff in (free,change,same):
            value=coeff@d[ix]
            updates.append(value*min(1.,1.8/(np.linalg.norm(value)+1.e-9)))
    report.update(fit=True,signals=motion[0],change=delta,mean_stop=float(np.mean([np.array(r['knee'])[:,0] for r,v in center])))
    return np.array(updates),report
def moment_step(take,state,c,rng,k,M):
    z=state['actor'];prev=state['path'];base=state['base'];sigma=state['scale']
    d=pairs(rng,k,sigma)
    def limit_size(x):return cf.restrict(np.clip(x,-2.6,2.6),M,c['radius'])
    points=limit_size(z+np.vstack((d,-d)))
    group=take('paired',points)
    delta,info=propose_update(base,group,.5*(points[:12]-points[12:]),c)
    costs=[score(g,c) for g in group]
    if delta is None:
        vote=points[np.argsort(costs)[:4]].mean(0)-z
        add=.79*vote+.3*prev+rng.normal(size=(8,44))*sigma*.55
    else:
        add=np.stack([delta[1],delta[3],delta[4],delta[5],delta[7],1.85*delta[4],.57*delta[7],.69*delta[5]+.59*prev])
    new=limit_size(z+add)
    rows=take('test',new)
    costs=np.r_[costs,[score(g,c) for g in rows]]
    j=int(np.argmin(costs))
    reference=score(base,c)
    accept=bool(costs[j]<reference-1.e-6)
    best=(group+rows)[j] if accept else base
    update=np.vstack((points,new))[j] if accept else z
    assert score(best,c)<=reference
    pressure=[np.array(r['knee'])[:,0] for r,y in best if r['ok']]
    info.update(index=j if accept else -1,scale=sigma,first=reference,loss=score(best,c),summary=profile(best),costs=costs,
            reaction=float(np.mean(pressure)) if pressure else None)
    scale=sigma*(1.1 if accept and j<24 else .984 if accept else .82)
    return dict(actor=update,path=.63*prev+.82*(update-z),base=best,scale=float(np.clip(scale,.016,.214))),info
def rank_finish(rows,c):
    from deep_study import rank_check
    q=rank_check(rows,c);mid=[r for r,v in rows[:10] if good(r)]
    moment=float(np.mean([np.mean(np.asarray(r['knee'])[:,0]) for r in mid])) if mid else None
    bonus=0. if moment is None else .44*c['stop_cost'][0]*np.clip((moment-46.)/46.,-.91,.56)
    return dict(q,reaction=moment,loss=q['loss']+float(bonus))
