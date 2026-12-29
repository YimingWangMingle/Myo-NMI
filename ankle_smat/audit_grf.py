"""Paired audit retaining old trajectories and checking independent generalized reaction."""
from trials import *
def run():
    field()
    h,_=host();b,w=h.inputs()
    e=environment('bare',b);e.reset(1)
    m=e.m;d=e.d;ids=foot_ids(m);wrench=np.zeros(6)
    samples=[];joint=m.joint('pelvis_ty')
    for i in range(250):
        world=np.zeros(3);force=vertical(m,d,ids);split={}
        for j,c in enumerate(d.contact):
            a,b=c.geom
            if (a in ids)==(b in ids):continue
            mj.mj_contactForce(m,d,j,wrench)
            g=(1 if b in ids else -1)*(c.frame.reshape(3,3).T@wrench[:3]);world+=g
            label=m.geom(a if b in ids else b).name
            split[label]=split.get(label,0.)+g[2]
        if abs(force.sum()-world[2])>1e-7:raise ValueError('vertical mismatch')
        samples.append(dict(t=i/HZ,R=force[0],L=force[1],**split,
                            residual_N=abs(d.qfrc_constraint[joint.dofadr[0]]-d.xaxis[joint.id]@world)))
        e.step(h.actor(w,e.observe()),np.zeros(2))
    table(A0/'evaluation/contact_balance.csv',samples)
    assert max(r['residual_N'] for r in samples)<1e-6
    rows=[]
    for f in sorted((A0/'evaluation/closed').glob('*.json')):
        r=read(f)['summary'];mode=r['mode'];i=r['index']
        p=paths(mode,i)[1];prev=ROOT.parent/'ankle-v1'/p.relative_to(ROOT)
        prev_record=read(ROOT.parent/'ankle-v1'/f.relative_to(ROOT))
        if sha(prev)!=prev_record['sha256'] or sha(p)!=read(f)['sha256']:raise ValueError('trajectory digest')
        with np.load(p) as z,np.load(prev) as old:
            same=np.array_equal(z['qpos'],old['qpos'])
            if mode!='phase' and not same:raise ValueError('unexpected motion change')
            bw=r['mass_kg']*9.81
            def ratio(q):
                return float(np.mean(q['vgrf_N'][500:].sum(axis=1))/bw) if len(q['time'])==4501 else None
            rows.append(dict(mode=mode,i=i,identical_state=same,completed=r['nsub']==108000,
                 old_BW=ratio(old),new_BW=ratio(z),old_R=int(old['hit'][:,0].sum()),new_R=int(z['hit'][:,0].sum()),
                 old_L=int(old['hit'][:,1].sum()),new_L=int(z['hit'][:,1].sum()),old=sha(prev),current=sha(p)))
    assert len(rows)==36
    table(A0/'evaluation/correction.csv',rows)
    shared=[r for r in rows if r['completed'] and r['mode']!='phase' and r['old_BW'] is not None]
    rec=dict(reason='include ground-plane welded to world as well as terrain',
             max_generalized_error_N=max(r['residual_N'] for r in samples),first=samples[0],n=len(rows),matched_finish=len(shared),
             unchanged_controls=sum(r['mode']!='phase' and r['identical_state'] for r in rows),
             mean_BW=[np.mean([r[key] for r in shared]) for key in ('old_BW','new_BW')])
    put(A0/'evaluation/correction.json',rec);print(rec)
if __name__=='__main__':run()
