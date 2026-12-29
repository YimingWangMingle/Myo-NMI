"""A1 unassisted and passive evaluation, including full joint envelope at every integration step."""
from cohort import clean_bank
from gait import compare,condition,target,LABELS
from trials import *
from resources import lease,capacity,Monitor
import functools,math
from concurrent.futures import wait,FIRST_COMPLETED
STAGE=ROOT/'A1'
H=os.environ.get('H','local')
SH=STAGE/'evaluation'/H
START=ROOT/'reference/starts/cohort.json'
@functools.lru_cache(None)
def starts(name):return clean_bank() if name=='dev' else bank(name)

def actor_weights(path):
    with np.load(path,allow_pickle=False) as z:
        arrays=tuple(z[f'p{i}'] for i in range(6))
    assert arrays[0].shape==(256,67) and arrays[-1].shape==(26,)
    return arrays

def extra(z,physics):
    on=z['on']
    time=z['time'];idx=np.flatnonzero(time>=10)
    if len(idx)<100:return None
    points=z['points'];Hpos=points[:,[4,9],:];toe=points[:,[5,10],:]
    hit=z['hit']
    ans=[]
    dq=physics[:,:,1]-physics[:,:,0];power=dq*physics[:,:,2]/DT
    for j in range(2):
        events=np.flatnonzero(hit[:,j]&(time>=10))
        copies=[]
        for a,b in zip(events[:-1],events[1:]):
            lo,hi=(int(z['phys_index'][i]) for i in (a,b))
            active=time[a:b];sel=~on[a:b,j]
            contact=np.flatnonzero(on[a:b,j])
            if not np.any(sel) or not len(contact):continue
            p=power[lo:hi,j];ank=int(np.argmax(p))
            peak=np.argmax(z['act'][a:b,13*j:13*(j+1)],axis=0)/(b-a)
            copies.append([float(np.max(toe[a:b,j,2][sel])),float(np.max(p)),ank/len(p),*peak])
        ans.append(np.mean(copies,axis=0).tolist() if copies else None)
    return ans
def evaluate_one(task):
    folder,mode,policy,digest,index,sec,feat,group,save=task
    lease(100)
    f=folder/f'{index:02}.json';npz=f.with_suffix('.npz')
    if f.exists():
        prev=read(f)
        assert prev['policy']==digest and prev['input_speed']==feat and prev['horizon_s']==sec and prev['group']==group and prev['mode']==mode
        if save:assert sha(npz)==prev['trajectory']
        return prev
    if sha(policy)!=digest:raise ValueError('weights changed')
    old=actor_weights(policy)
    r,_,v,z=simulate(mode,index,seconds=sec,starts=starts(group),policy=old,speed_input=feat)
    r.update(group=group,policy=digest,horizon_s=sec,input_speed=feat,host=H,legacy=(feat==1.25))
    if sec==90:
        for key,win in [('steady',(10,90)),('early',(0,10))]:
            g=compare(v,r['mass_kg'],win,key)
            r[key]=None if g is None else {k:g[k] for k in ['worst','per_side','over','strides','width_double','scalars']}
        r['auxiliary']=extra(v,z)
    if save:
        compressed(npz,**v,physics=z,col=np.array(COLS))
        r['trajectory']=sha(npz)
    if r['fall']:
        compressed(folder/'tails'/npz.name,**{k:v[k][-101:] for k in ('time','points','qpos','qvel','command_N','vgrf_N','act','action')})
    put(f,r)
    return read(f)
def grading(rows):
    out=condition(rows)
    out.update(complete=sum(t['nsub']==108000 for t in rows),source='clean-dev-v1',
          speed_errors=sum('speed' in t['errors'] for t in rows),
          drift_errors=sum('drift' in t['errors'] for t in rows),
          alternating_errors=sum('alternating' in t['errors'] for t in rows),
          contact_errors=sum('both_5s' in t['errors'] for t in rows),
          startup_falls=sum(t['fall'] and t['elapsed_s']<10 for t in rows),
          max_excursion=max(t['ankle_over_deg'] for t in rows),
          mean_excursion=np.mean([t['ankle_over_deg'] for t in rows]),
          force_errors=sum(t['hard_force'] for t in rows))
    z=[t for t in rows if t['nsub']==108000]
    out['finish_mean_abs_drift']=float(np.mean([abs(t['lateral_m']) for t in z])) if z else None
    out['finish_mean_speed']=float(np.mean([t['speed_m_s'] for t in z])) if z else None
    out['development_pass']=out['walk'] and out['gait'] and not out['force_errors']
    out['residual']=float(np.mean([abs(r['speed_m_s']-.9)*10+abs(r['lateral_m'])+r['ankle_over_deg']*.4+
           (np.minimum(10,np.array(r['steady']['worst'])/target()['tol']).mean() if r.get('steady') else 10.) for r in rows]))
    out['rank']=[int(out['development_pass']),out['strict'],-out['fall'],-out['hard'],
                -out['drift_errors']-out['speed_errors']-out['alternating_errors']-out['contact_errors'],-out['residual']]
    return out
def batch(name,mode,policy,feat,group='dev',workers=None,short=True,save=True):
    lease(480);field()
    out=SH/name
    count=capacity()['workers'] if workers is None else workers
    digest=sha(policy)
    if (out/'gate.json').exists():
        rec=read(out/'gate.json')
        if rec['weights']!=digest or rec['input_speed']!=feat or rec['mode']!=mode:raise ValueError('changed job')
        return rec
    watch=Monitor(out/'resources.jsonl')
    n=0;start=time.monotonic()
    ids=read(START)['short']
    with ProcessPoolExecutor(count) as pool:
        for sec in ([5,30,90] if short else [90]):
            lease(180)
            folder=out/str(sec)
            jobs=ids if sec<90 else range(len(starts(group)['source']))
            pending=set(pool.submit(evaluate_one,(folder,mode,policy,digest,i,sec,feat,group,save and sec==90)) for i in jobs)
            rows=[]
            while pending:
                completed,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                for f in completed:
                    r=f.result();rows.append(r);n+=r['ticks']
                watch.record(n,len(pending),'fixed six' if sec<90 else ('tail' if len(pending)<count else ''))
            rows.sort(key=lambda q:q['index'])
            table(folder/'episodes.csv',rows)
            print(name,sec,len(rows),'falls',sum(x['fall'] for x in rows),'seconds',round(time.monotonic()-start,1),flush=True)
    watch.record(n,0,'complete',True)
    rec=grading(rows)
    rec.update(mode=mode,weights=digest,input_speed=feat,seconds=time.monotonic()-start,group=group,
               starts=sha(START),reference=sha(ROOT/'reference/dev_reference.npz'),protocol=sha(HERE/'protocol.yaml'),job=name)
    put(out/'gate.json',rec)
    return read(out/'gate.json')

def calibrate():
    preflight();field();lease(300)
    assert read(A0/'gate.json')['physics']
    p=STAGE/'configs'/f'benchmark-{H}.json'
    if p.exists():return
    cp=SEED/'h1_selected.npz'
    n=capacity()['workers'];mode='bare' if H=='A' else 'passive'
    records=[];head=0
    for width in sorted(set([max(1,n-2),n])):
        task=SH/'calibration'/str(width)
        dest=range(head,head+width);head+=width
        t=time.monotonic()
        with ProcessPoolExecutor(width) as pool:
            vals=list(pool.map(evaluate_one,[(task,mode,cp,sha(cp),i,5,1.25,'train',False) for i in dest]))
        dur=time.monotonic()-t
        records.append(dict(workers=width,elapsed=dur,steps=sum(x['ticks'] for x in vals),sps=sum(x['ticks'] for x in vals)/dur))
    put(p,records);print('training-source profile',records,flush=True)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/A1'):
        calibrate()
        mode='bare' if H=='A' else 'passive'
        for val in (1.25,.90):
            g=batch(f'baseline-{mode}-{val}',mode,SEED/'h1_selected.npz',val)
            print(mode,val,g['complete'],g['strict'],g['hard'],flush=True)
