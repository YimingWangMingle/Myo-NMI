"""Use single-checkpoint scores only. Diagnostics change proposals, never the acceptance rule."""
from basis import *
from tasks import OUT,LOG,WORK,Q
def deviations(s):
    y=s['ratio']
    if y is None or s['missing']:return (100.,100.)
    return (max(y),sum(max(0,x-1) for x in y))
def vector(r):
    s=r['score']
    return [s['hard']+s['invalid_state'],24-s['strict'],len(s['early']),*deviations(s)]
def key(r):
    h,n,u,m,z=vector(r)
    return 3*min(h,8)+2*n+.6*u+2*min(m,12)+min(z,15)
def choose(data):
    assert len(data) and len({r['candidate'] for r in data})==len(data)
    def dominates(a,b):
        x,y=vector(a),vector(b)
        return all(i<=j for i,j in zip(x,y)) and any(i<j for i,j in zip(x,y))
    pareto=[a for a in data if not any(dominates(b,a) for b in data)]
    def best(k):return min(pareto,key=lambda r:(k(r),key(r),r['candidate']))['candidate']
    elite=dict(safest=best(lambda r:vector(r)[:2]),stable=best(lambda r:vector(r)[1:3]),humanlike=best(lambda r:vector(r)[3:]),balanced=best(key))
    return dict(front=[x['candidate'] for x in pareto],**elite)
def classify(r):
    s=r['score'];labels=list(s['failed'].values());errors={k:sum(k in l for l in labels) for k in ('speed','alternating','both_5s','drift','hard','fall')}
    worst=None if s['ratio'] is None else LABELS[int(np.argmax(s['ratio']))]
    return dict(early=len(s['early']),errors=errors,worst=worst,ratios=s['ratio'],counts=s['counts'],hard=s['hard'],valid=s['n']==24,strict=s['strict'])
def inspect_failures(folder,cid):
    windows=[];stats=[]
    for i in range(24):
        p=folder/f'{cid}-{i:02}.npz';r=read(p.with_suffix('.json'))
        if r['strict']:continue
        with np.load(p) as z:
            phys=z['physics'][:,:,1];angle=np.maximum(phys-.349,-1.134-phys)
            crossed=np.flatnonzero(angle.max(1)>1e-8)
            when=int(crossed[0]) if len(crossed) else len(phys)-1
            feet=np.argwhere(z['hit'][501:])
            repeat=np.flatnonzero(np.diff(feet[:,1])==0) if len(feet)>1 else []
            if not len(crossed) and len(repeat):when=(501+int(feet[repeat[0]+1,0]))*24
            lo=max(0,when//24-15);hi=min(len(z['time']),when//24+11)
            q=z['qpos'][lo:hi];a=z['act'][lo:hi];grf=z['vgrf_N'][lo:hi]
            points=z['points'][lo:hi]
            windows.append(np.c_[np.full(len(q),i),z['time'][lo:hi],q[:,[0,1,2,11,12,28,29]],a,grf,points[:,[5,10],2]])
            stats.append(dict(index=i,cause=r['errors'],time=when/1200,initial_violation=bool((angle[0]>1.e-8).any()),repeated=len(repeat),speed=r['speed_m_s'],min_toe=points[:,[5,10],2].min(),first_violation=int(crossed[0]) if len(crossed) else None))
    if windows:compressed(folder/'failure-windows.npz',windows=np.vstack(windows),columns=np.array(['dev','s','pelvis_x','pelvis_height','pelvis_z','knee_r','ankle_r','knee_l','ankle_l']+[f'act{i}' for i in range(26)]+['grf_R','grf_L','toe_R','toe_L']))
    put(folder/'diagnosis.json',stats)
    return stats
def challenge(rows,role,round_id,stall):
    # Each local proposal changes one named intervention relative to its parent's training recipe.
    portfolio=choose(rows);pool={r['candidate']:r for r in rows}
    parent=portfolio['balanced']
    if stall>=3:parent=portfolio['balanced']
    elif round_id%3==2:parent=portfolio['safest' if role=='A' else 'humanlike']
    r=pool[parent];d=classify(r);c=read(OUT/'candidates'/parent/'config.json')
    reward=dict(c['reward']);w=list(reward['weights']);params={k:c[k] for k in ('lr_h','kl_stop','mix','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity')}
    k=round_id+int(role=='B')+stall
    arm=c['variant'];e=d['errors']
    if not c['natural']:
        arm='joint' if c['recover'] else 'gait';name='introduce_causal_gait';why='test full-foot and rhythm objectives from stable parent'
    elif role=='A' and c['recover'] and k%5 in (0,1) and (d['early'] or d['hard']):
        if k%5==0:
            params['keep']=min(16.,params['keep']*1.8)
            name='retain_normal';why='reduce forgetting on the legal training bank'
        else:
            params['bc_steps']=max(36,int(params['bc_steps']*.6))
            name='shorter_bc';why='reduce drift after recovery pretraining'
    elif ((e['alternating']>2 or e['speed']>2) and k%3==1) or k%8==5:
        j=8 if e['alternating']>e['speed'] else 3
        w[j]=min(8.,1.7*w[j]);name='rhythm_'+str(j);why='reduce repeated contacts and off-cadence steps'
    elif d['hard'] and k%4==3:
        params['rom']=min(40.,params['rom']*1.65);name='prioritize_rom';why='raise the training cost for approaching the unchanged ankle stop'
    elif d['worst']=='vGRF_BW' and k%6==2:
        w[0]=min(15.,w[0]*1.6);name='loading_flexion';why='improve knee compliance at foot strike'
    elif d['worst']=='vGRF_BW' and k%6==4:
        w[2]=min(15.,w[2]*1.65);name='vertical_curve';why='reduce whole-foot force error at fixed event alignment'
    elif k%7==0:
        params['lr_h']=max(.5e-6,params['lr_h']*.65);name='small_update';why='protect retained gait with smaller actor updates'
    else:
        start=[0.,.45,.85,.15][(round_id//2+int(role=='B'))%4]
        reward.update(focus=start,gain=1.8+.25*(round_id%5));name='force_window_'+str(start);why='test the contribution of a specific force interval'
    reward['weights']=w;params['reward']=reward
    return dict(parent=parent,arm=arm,params=params,change=name,expected=why,evidence=d,rollback=stall>=3,leaders=portfolio)
