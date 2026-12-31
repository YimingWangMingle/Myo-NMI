"""Search a sustained stance response while protecting speed, direction and alternation."""
from stance_basis import *
import pulse_study as earlier
import stance_basis as stance
from pulse_study import cohort,protection
from functools import partial
def plan_stance(path,v,j,seed):
    c=earlier.pulse_plan(path,v,j,seed)
    k=j%4
    c.update(groups=LABELS,mechanism=sha('src/hold_probe.py'),calibration=sha('src/stance_basis.py'),design=sha('src/stance_study.py'),
        focus=['yield','bend','carry','release'][k],regularization=[.11,.32,.055,.91,.43,.16,.062][j%7],knots=[1,1,2,1,3][j%5],
        radius=[.255,.365,.282,.34][k],scale=[.13,.155,.12,.162][k],epochs=[30,36,32,28][k],pulse_count=0,
        auxiliary=[[1.3,1.1,3.5],[1.,1.3,7.5],[2.4,1.6,2.7],[1.45,.72,4.9]][k],
        shape=[[1.23,.45,.42,.52],[1.93,.65,.42,.36],[.86,.52,.71,.69],[1.72,.48,.48,.38]][k],
        weights=[[.1,2.25,.36,2.5,.5,.43,.52],[.15,3.2,.23,1.7,.48,.28,.41],[.12,1.72,.19,3.25,.63,.4,.67],[.12,3.,.3,2.2,.48,.28,.49]][k],
        gain=[4.4,6.4,2.9,4.8][k],moment=[.24,.18,.25,.28][k])
    return c
def validate_stance(c):
    protection.validate(c)
    assert c['groups']==LABELS and c['mechanism']==sha('src/hold_probe.py') and c['calibration']==sha('src/stance_basis.py') and c['design']==sha('src/stance_study.py')
    assert c['pairing']==sha('src/pulse_study.py') and c['pulse_count']==0 and c['population']==40
    assert c['knots'] in (1,2,3) and c['ridge']>0 and c['gain']>0 and len(c['shape'])==4
def templates():
    z=np.zeros((40,len(LABELS)));e=np.eye(len(LABELS))[:12]
    z[1:13]=e*.68;z[13:25]=e
    z[25:31]=e[[0,1,2,6,9,10]]*1.28
    z[31,[0,2,15,16,17,21]]=[.47,.4,.34,.38,.31,.22]
    z[32,[2,6,14,16,17,18]]=[.65,.27,.12,.34,.32,.24]
    z[33,[4,6,10,16]]=[.31,.34,.24,.4]
    z[34,[1,9,11,15,17]]=[.55,.18,.22,.21,.12]
    z[35,[0,1,15,16]]=[.38,.42,.23,.38]
    z[36,[1,2,8,13]]=[.4,.41,.27,.29]
    z[37,[9,11,12,13,16]]=[.79,.29,.23,.34,.28]
    z[38,[0,2,13,19,20,21]]=[.25,.33,.07,.28,.24,.31]
    z[39,[0,1,9,16,18]]=[.28,.29,.29,.24,.21]
    return z
def population(rng,m,gen,mu,cov,top,d,c,M):
    if gen==0:return cohort.restrict(templates(),M,c['radius'])
    assert m==40 and len(mu)==len(LABELS)
    unit=np.linalg.qr(rng.standard_normal((len(mu),16)),mode='reduced')[0].T
    shift=np.sqrt(len(mu))*unit@np.linalg.cholesky(cov).T
    shift*=np.array([1.,.62,1.32,.83]*4)[:,None]
    local=np.vstack([top,mu,top+.43*d,top+d,top+1.7*d,top-.34*d,.77*top,1.16*top])
    z=np.vstack([local,top+shift,top-shift])
    z[6]=top*.77
    if gen%3==0:z[7]=templates()[rng.integers(31,40)]
    if gen%4 in (1,3):
        # Probe the two signs of the same change on both training cases, never per-start commands.
        for j in range(4):
            delta=np.zeros(len(LABELS))
            delta[j+24]=.18 if j<2 else .38
            z[8+j]=top+delta;z[24+j]=top-delta
    if gen%4==2:
        for j in range(4):
            delta=np.zeros(len(LABELS));delta[rng.integers(0,12)]=.23
            z[8+j]=top+delta;z[24+j]=top-delta
    return cohort.restrict(np.clip(z,-1.9,1.9),M,c['radius'])
def objective(row,y,c):
    if not row['ok']:return 65.+14.*(1.-row['steps']/row['limit'])+6.*int(row['clearance']< -1.e-8)
    r=earlier.load_loss(row,y,c)
    # Estimate long-term signed displacement on training starts. Initial offsets are retained in evaluation.
    speed=abs(row['speed']-.9);t=row['steps']/HZ
    dr=abs(row['drift'])
    r+=23.*max(0.,speed-.044)+5.2*max(0.,dr-(.13+.008*t))+.9*dr+1.2*row['repeated']
    if row.get('release'):
        a=row['release']
        r+=c['gain']*max(0.,a['locked']-.45)+c['moment']*a['scrape']
    return float(min(60.,r))
def evolve(z,pairs,mu,cov,path,c,gen):
    if gen>0:return earlier.adapt(z,pairs,mu,cov,path,c,gen)
    n=len(pairs)//len(z)
    costs=np.array([cohort.grade(pairs[i*n:(i+1)*n],c) for i in range(len(z))])
    idx=int(np.argmin(costs))
    # Unpaired trial families are not used to estimate a difference quotient.
    return z[idx].copy(),cov,path,z[idx].copy(),z[idx]*.16,dict(likelihood=costs.tolist(),idx=idx,spread=np.sqrt(np.diag(cov)),improvement=float(costs[0]-costs[idx]),pairs=0,linear_estimate=0.)
def rank(rows,c,count):
    head=rows[:count];tail=rows[count:]
    def safe(r):
        return r['ok'] and .805<=r['speed']<=.995 and r['repeated']==0 and abs(r['drift'])<=.20+.015*r['steps']/HZ
    a=int(sum(safe(r) for r,v in head));b=int(sum(safe(r) for r,v in tail))
    hard=int(sum(r['clearance']< -1.e-8 for r,v in rows))
    loss=cohort.grade(head,c)
    side=np.mean([objective(r,v,c) for r,v in tail]) if tail else 0.
    return dict(safe=a,recovery=b,hard=hard,shape=loss,loss=float(loss+.085*side),all=[r for r,v in rows])
def pick(valid,c):
    base=valid[0]
    def penalty(d):
        return d['loss']+1.25*max(0,base['safe']-d['safe'])+.47*max(0,base['recovery']-d['recovery'])+1.8*max(0,d['hard']-base['hard'])
    allowed=[i for i,q in enumerate(valid) if c['guard']=='shape' or (q['hard']<=base['hard'] and q['safe']>=base['safe'] and q['recovery']>=base['recovery'])]
    return min(allowed,key=lambda i:penalty(valid[i]))
def configure_stance():
    protection.install_guarded();cohort.CHANNELS=LABELS;cohort.tb=SimpleNamespace(actor=stance.net)
    cohort.loss_one=objective;cohort.rules=validate_stance;cohort.population=population;cohort.adapt_population=evolve
    cohort.ranked=rank;cohort.select_index=pick
    assert cohort.wf.packet is checked_packet
def study_stance(folder,path,c):
    validate_stance(c);check()
    assert H in ('A','B') and sha(path)==c['parent']
    cohort.fit_transfer=partial(fit_long,guard=c['regularization'])
    return cohort.transfer_search(folder,path,c)
