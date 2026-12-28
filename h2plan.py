"""Prespecified H2 design. E3 selector has access to calibration records only."""
from h2core import *

def lock():
    active()
    info=sha(R/'identity.json')
    rows=get(R/'sources.json')
    assert rows==sources()
    cfg=get(R/'wave.json')
    pre=get(R/'smoke.json')
    assert pre['verified'] and pre['core']==sha(SRC/'h2core.py') and pre['identity']==info and pre['wave']==sha(R/'wave.json')
    code={n:sha(SRC/n) for n in ('h2core.py','h2plan.py','h2prep.py','walker.py','p0.py','p0r_conf.py','c1signal.py','interval.cc','interval.so','h2env.sh')}
    rho={c:arr(x) for c,x in schedules().items()}
    meta=dict(h1_base=BASE,added=7995392,inputs=FILES,identity=info,code=code,sources=sha(R/'sources.json'),seed=5601,
        strata='np.random.default_rng(5601), bins floor(fraction*6), sorted source, choose 4 each without replacement',
        capacity_order=CAP,minimum_lr=LOW,schedule_sha=rho,capacity='LR at k/50, u=[0,0,1,1,.35] at [0,20,50,60,90]',
        wave=cfg,shield='Walker unmodified (RL, x4 Nm, startup 1s, 32 Nm/s, ROM)',device_order='R,L',
        human_input_speed=1.25,target=.90,control=50,physics=1200,seconds=90,
        epoch='disjoint H1 wide, C2 challenge Normal Passive only, train calibration only. No formal test.',
        strict='p0.compute and p0r_conf.hard, all gaps>50 separately. No retries for actual failures.',
        endpoint='1,200 Hz sum act^2 dt / dx; all, selected four, remaining 22. No nonpositive distance.',
        preplanned=['Mild Phase v Passive','lookup v uniform by capacity'],threshold=.03,minimum_pairs=10,
        paired='same source, both strict; speed matched again in each window, 100*(1-Jtest/Jref)',
        windows=[[0,90],[20,90],[50,60],[0,5],[5,20],[0,20],[20,50],[60,90]],
        bootstrap='paired source percentiles, two-sided 95%, 10000, default_rng(5601) per comparison',
        positive='lower bound >0, strict not lower, falls not higher, no worse paired MAE around .90, no severe violations',
        order=ACT,selection='train only vs Phase. No severe. Max strict, completed, all conditions n>=10, equal-condition mean gain, coverage, earlier listed. Missing mean ranks last.',
        observation='after 20 s only: no loss Normal, equal Bilateral, greater R Mild, greater L Mirrored; swap cue in diagnostic',
        video='same source per display, common complete then closest to median completed Passive abs_dy then lower index; else longest minimum. Failure nearest median fall overall wide.',
        expected=dict(wide=816,challenge=12,train=480))
    protocol=hashobj(meta)
    put(R/'protocol.json',meta,True)
    tasks=[]
    for row in rows:
        split=row['split']
        for c in CAP:
            ctl=([P] if c==CAP[0] else []) if split=='challenge' else (
                (ACT if split=='train' else ALL) if c in CAP[:4] else ([P] if split=='wide' else []))
            for a in ctl:
                t=dict(row,cap=c,ctl=a)
                phase=('cal' if split=='train' else 'challenge' if split=='challenge' else
                       'base' if a==P and c==CAP[0] else 'e1' if a==P else 'e2' if a in (F,Y,M) else 'e3')
                experiments='calibration' if phase=='cal' else 'challenge' if phase=='challenge' else '+'.join(
                    e for e,v in [('E1',a==P),('E2',c in CAP[:4] and a in ALL[:4]),('E3',c in CAP[:4] and a in [P]+ACT)] if v)
                key=hashobj([protocol,t,rho[c],FILES['h1_selected.npz'],FILES['nominal.npz'] if a==M else None])
                tasks.append(dict(t,id=uid(t),key=key,protocol=protocol,queue=phase,experiments=experiments))
    assert len(set(t['key'] for t in tasks))==len(set(t['id'] for t in tasks))==len(tasks)==1308
    assert [sum(e in t['experiments'] for t in tasks) for e in ('E1','E2','E3')]==[144,384,576]
    assert {q:sum(t['split']==q for t in tasks) for q in meta['expected']}==meta['expected']
    put(R/'tasks.json',tasks,True)
    table(R/'manifest.csv',tasks,True)
    put(R/'locked.json',dict(protocol=protocol,tasks=sha(R/'tasks.json'),manifest=sha(R/'manifest.csv')),True)
    print('locked',sha(R/'locked.json'),flush=True)

def tasks():
    lm=get(R/'locked.json')
    m=get(R/'protocol.json')
    assert lm['protocol']==hashobj(m) and lm['tasks']==sha(R/'tasks.json') and lm['manifest']==sha(R/'manifest.csv')
    assert m['identity']==sha(R/'identity.json') and m['wave']==get(R/'wave.json')
    assert all(sha(SRC/n)==v for n,v in m['code'].items()) and all(sha(S/n)==v for n,v in FILES.items())
    return get(R/'tasks.json')

def eligible(x,y,p=''):
    return (x['passed'] and y['passed'] and x.get(p+'J') is not None and y.get(p+'J') is not None
        and y[p+'J']>0 and abs(x[p+'speed']-y[p+'speed'])<=.03)
def select(rows):
    assert len(rows)==480 and all(r['split']=='train' and r['ctl'] in ACT for r in rows)
    ids=sorted({r['source'] for r in rows})
    z={(r['source'],r['cap'],r['ctl']):r for r in rows}
    assert len(ids)==24 and len(z)==480
    def rank(caps):
        scores=[]
        for a in ACT:
            counts=[]
            means=[]
            used=[]
            for c in caps:
                pairs=[(z[i,c,a],z[i,c,Y]) for i in ids]
                vals=[100*(1-x['J']/y['J']) for x,y in pairs if eligible(x,y)]
                counts.append(len(vals))
                means.append(float(np.mean(vals)) if vals else None)
                used.extend(x for x,y in pairs)
            gain=float(np.mean(means)) if None not in means else None
            scores.append(dict(ctl=a,severe=sum(v['severe'] for v in used),passed=sum(v['passed'] for v in used),
                              full=sum(v['completed'] for v in used),sufficient=min(counts)>=10,n=counts,
                              means=means,mean=gain,coverage=sum(counts)))
        good=[s for s in scores if not s['severe']]
        best=max(good,key=lambda s:(s['passed'],s['full'],s['sufficient'],s['mean'] if s['mean'] is not None else -np.inf,
                                    s['coverage'],-ACT.index(s['ctl'])))['ctl'] if good else None
        return dict(chosen=best,scores=scores)
    rows=sorted(rows,key=lambda x:x['id'])
    return dict(calibration_sha=hashobj(rows),protocol=rows[0]['protocol'],uniform=rank(CAP[:4]),
                lookup={c:rank([c]) for c in CAP[:4]})
def choose():
    # No wide directory traversal or outcome reads.
    cal=[r for r in tasks() if r['split']=='train']
    rows=[]
    for t in cal:
        x=R/'runs'/t['id']
        f=x/'metrics.json'
        assert (x/'ok').read_text()==sha(f)
        v=get(f)
        assert t['key']==v['key'] and v['split']=='train' and v['trace_sha']==sha(x/'trace.npz')
        rows.append(v)
    result=select(rows)
    put(R/'choice.json',result,True)
    print('train choice',sha(R/'choice.json'),flush=True)

def observe(rho,swap=False):
    x,y=1.-rho[:,0],1.-rho[:,1]
    if swap:x,y=y,x
    return np.select([(x==0)&(y==0),x<y,x>y],CAP[:3],default=CAP[3])

if __name__=='__main__':
    {'lock':lock,'choose':choose}[sys.argv[1]]()

