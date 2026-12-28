"""Validate each immutable physical trace, then audit the two-host join."""
from h2core import *
from h2plan import tasks,select,observe
import itertools

WINDOWS=[(0,90),(20,90),(50,60),(0,5),(5,20),(0,20),(20,50),(60,90)]
def win(a,b):
    return '' if (a,b)==(0,90) else 'w%d_%d_'%(a,b)
def each(r,curves):
    p=R/'runs'/r['id']
    assert sha(p/'trace.npz')==r['trace_sha'] and (p/'ok').read_text()==sha(p/'metrics.json')
    fp=R/'audited'/(r['id']+'.json')
    token=hashobj([sha(SRC/'h2audit.py'),r])
    if fp.exists() and get(fp)['key']==token:return get(fp)['record']
    with np.load(p/'trace.npz',allow_pickle=False) as z:t={k:z[k] for k in z.files}
    m=r['controls']
    assert all(np.isfinite(v).all() for v in t.values())
    assert t['qpos'].shape==(m+1,64) and t['human'].shape==(m,26)
    assert np.array_equal(t['rho'],curves[r['cap']][:m])
    assert np.max(abs(t['rho'][:,:,None]-t['read']))<4e-16
    assert r['resets']==1 and r['steps']==sum(map(int,t['steps'])) and (r['completed'] != r['fall'])
    if r['completed']:assert m==4500 and r['steps']==108000
    assert np.max(abs(t['motor']-t['cmd']))<1.e-6
    if r['ctl']==P:assert not t['motor'].any() and not t['cmd'].any()
    else:assert bool(np.max(abs(t['motor']))>1e-5)==r['active_ok']
    assert r['severe']==bool(hard(r)) and abs(r['slew']-r['actual_slew'])<1.e-5
    np.testing.assert_allclose(t['time'][1:],np.cumsum(t['steps'])/1200,atol=1.e-7,rtol=0)
    np.testing.assert_allclose(t['I'][:,0],t['I'][:,1:].sum(1),atol=1e-12,rtol=0)
    np.testing.assert_allclose(t['I'][:,0],t['interval'][:,8]*t['steps']/1200,atol=1e-12,rtol=0)
    np.testing.assert_allclose(t['I'][:,1],t['muscle'][:,GROUP].astype('f8').sum(1),rtol=1e-6)
    np.testing.assert_allclose(t['I'][:,0],t['muscle'].astype('f8').sum(1),rtol=1e-6)
    np.testing.assert_allclose((t['power']*t['steps'][:,None]/1200).sum(),r['pos_work']+r['neg_work'],atol=1e-7)
    assert bool(t['interval'][:,1:3].max()>50)==r['gap50']
    per={}
    for a,b in WINDOWS:
        k=win(a,b)
        if k and r['steps']<b*1200:continue
        d=r[k+'distance']
        if d>0:
            mat=t['muscle'][a*50:b*50].sum(0,dtype='f8')/d
            assert abs(mat.sum()-r[k+'J'])<1.e-6*max(1,r[k+'J'])
            per[k]=mat.tolist()
    rec=dict(id=r['id'],per=per,peak_abs_hip=float(abs(t['hip']).max()),
             hip_rms_R=np.sqrt(np.mean(t['hip'][:,0]**2)),hip_rms_L=np.sqrt(np.mean(t['hip'][:,1]**2)),
             power_hip_sampled_W=float(t['hipPower'].sum(1).mean()),
             peak_raw_Nm=4*np.max(abs(t['raw'])),peak_command_Nm=np.max(abs(t['cmd'])),
             positive_distance=bool(r['distance']>0),rows=m)
    put(fp,dict(key=token,record=rec))
    return rec

def worker():
    curves=schedules()
    rec=get(R/f'records-{H}.json')
    out=[each(r,curves) for r in rec]
    put(R/f'checked-{H}.json',out)
    events=[json.loads(line) for line in (ROOT/'logs/events.jsonl').read_text().splitlines()]
    hist={a:sum(e['action']==a for e in events) for a in ('start','exception','done','corrupt_or_partial')}
    hist.update(worker_seconds=sum(e['wall'] for e in events if e['action']=='done'),
                first=min(e['epoch'] for e in events),last=max(e['epoch'] for e in events),n=len(out))
    put(R/f'work-{H}.json',hist)
    print('audited',H,hist,flush=True)

def join():
    active()
    ts=tasks()
    ident=[get(R/f'{h}.{q}.json') for q in ('before','after') for h in 'AB']
    assert len({i['identity'] for i in ident})==1
    assert ident[0]['identity']==sha(R/'identity.json')
    err={k:float(np.ptp(np.asarray([a[k] for a in ident]),axis=0).max()) for k in
         ('human_in','device','human_action','exo_action')}
    assert max(err.values())==0.
    inp=[r for h in 'AB' for r in get(R/f'records-{h}.json')]
    chk=[r for h in 'AB' for r in get(R/f'checked-{h}.json')]
    ids={r['id']:r for r in inp}
    aux={r['id']:r for r in chk}
    assert len(inp)==len(ids)==len(chk)==len(aux)==len(ts)==1308 and set(ids)==set(aux)
    for t in ts:
        assert all(t[k]==ids[t['id']][k] for k in t)
    assert get(R/'choice.json')==select([v for v in inp if v['split']=='train'])
    cross=get(R/'crosscheck.json')
    assert len(cross)==2 and {v['index'] for v in cross}=={1,19}
    for v in cross:
        a=ids[v['id']]
        assert v['trajectory']==a['trajectory'] and v['key']==a['key'] and a['host']!=v['host']
    assert get(R/'reproduced.json')['passed']==22
    prefixes={}
    for v in inp:
        key=(v['source'],Y if v['ctl'] in ACT else v['ctl'])
        assert prefixes.setdefault(key,v['prefix'])==v['prefix'],v['id']
    choice=get(R/'choice.json')
    lookup={c:q['chosen'] for c,q in choice['lookup'].items()}
    exchange={}
    for c,rho in schedules().items():
        if c not in CAP[:4]:continue
        for swap in (False,True):
            state=observe(rho,swap)
            assert np.all(state[:1001]=='Normal')
            alt=CAP[3-CAP.index(c)] if swap and c in CAP[1:3] else c
            assert np.all(state[1001:]==alt)
            chosen=lookup[alt]
            if chosen is not None:
                # For k<=1000 all five have exactly the Phase action. Thereafter the observed
                # label is constant, so the causal blend, history and commands are identical by induction.
                assert all(lookup[k]==chosen for k in state[1001:])
            exchange[(c,swap)]=chosen
    times={h:get(R/f'work-{h}.json') for h in 'AB'}
    assert sum(v['done'] for v in times.values())>=1310
    audit=dict(errors=err,n=len(inp),prefix_groups=len(prefixes),all_prefixes_equal=True,
               cross_host_equal=[r['id'] for r in cross],identity=ident[0]['identity'],
               assignments=times,wall_s=max(v['last'] for v in times.values())-min(v['first'] for v in times.values()),
               equivalent_control_steps=4*2*4500,lookup=lookup,swap={c:exchange[c,True] for c in CAP[:4]},
               unique=1308,logical=1596,reused=288,period=24,smoke=16,cross=2,
               protocol=ids[ts[0]['id']]['protocol'],code={x.name:sha(x) for x in SRC.glob('h2*') if x.is_file()})
    return [ids[t['id']] for t in ts],aux,audit
if __name__=='__main__':worker()

