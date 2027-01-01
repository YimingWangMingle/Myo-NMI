"""Offline event diagnosis. Reconstruct mesh heights at logged poses, without stepping the model."""
from host_gate import require_worker
require_worker()
from basis import *
import functools
def locations(m,g):
    idx=m.geom_dataid[g]
    assert m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH and idx>=0
    j=m.mesh_vertadr[idx]
    return np.array(m.mesh_vert[j:j+m.mesh_vertnum[idx]],dtype=float)
def minimum(m,d,q,geoms,vertices):
    d.qpos[:]=q
    mj.mj_kinematics(m,d);mj.mj_fwdPosition(m,d)
    return [np.min(v@d.geom_xmat[g].reshape(3,3)[2]+d.geom_xpos[g,2]) for g,v in zip(geoms,vertices,strict=True)]
def missed(on,hits,start):
    ev=np.argwhere(hits[start:]);ev[:,0]+=start
    dup=np.flatnonzero((np.diff(ev[:,1])==0)|(np.diff(ev[:,0])==0))
    out=[]
    for j in dup:
        a,side=ev[j];b=ev[j+1,0]
        if b<=a:continue
        before=np.flatnonzero(on[:a,side])
        if not len(before):continue
        g=before[-1]+1
        out.append(dict(first=int(a),next=int(b),gap=int(b-a),side=int(side),prev_off=int(g),off=int(a-g),duration=int(on[a:b,side].sum()),
               since_other=int(a-ev[j-1,0]) if j else None))
    return out
def diagnose(name):
    root=Path('servers',name[6],'output/candidates',name)
    receipt=read(f'logs/{name[6]}-candidates-{name}-sync.json')
    assert receipt['verified'] and sha(root/'latest.npz')==receipt['files']['latest.npz']
    e=make('bare','train');m=e.m;d=mj.MjData(m)
    observed=[];n=0;durations=[]
    for i in range(24):
        p=root/f'full/2-{i:02}.npz';r=read(p.with_suffix('.json'))
        assert r['archive']==receipt['files'][f'full/2-{i:02}.npz'] and r['policy']==receipt['files']['latest.npz']
        if not r['complete']:continue
        n+=1
        with np.load(p) as data:
            on,hit=data['on'],data['hit']
            examples=missed(on,hit,501)
            if not examples:continue
            q=data['qpos'];forces=data['vgrf_N'];sites=data['points']
            for sample in examples:
                s=sample['side'];a=sample['first'];tx=sample['prev_off']
                limb='rl'[s]
                geoms=[m.geom(b+'_'+limb+'_geom_1').id for b in ['calcn','toes','talus']]
                vertices=[locations(m,g) for g in geoms]
                idx=np.arange(max(0,a-10),min(len(q),a+10))
                heights=np.asarray([minimum(m,d,q[t],geoms,vertices) for t in idx])*1000.
                signal=np.c_[idx-a,forces[idx,s],forces[idx,1-s],heights,sites[idx,4+5*s,2]*1000,sites[idx,5+5*s,2]*1000,
                             -np.degrees(q[idx,11+17*s]),np.degrees(q[idx,12+17*s])]
                sample.update(dev=i,archive=r['archive'],signals=signal,columns=['frame','load_N','other_N','heel_mesh_mm','toe_mesh_mm','talus_mesh_mm',
                  'heel_site_mm','toe_site_mm','knee_deg','ankle_deg'])
                observed.append(sample)
    stats=dict(name=name,model=receipt['files']['latest.npz'],complete=n,events=len(observed),affected=len(set(x['dev'] for x in observed)),split='dev',evaluation_only=True,
        source=sha('src/contact_events.py'),items=observed)
    put('logs/contact-events-'+name+'.json',stats)
    print(name,n,stats['affected'],stats['events'],[(v['off'],v['duration'],v['gap'],v['since_other']) for v in observed[:6]])
    if observed:print(np.round(observed[0]['signals'][5:14],1))
if __name__=='__main__':
    assert require_worker() in ('A','B')
    for n in sys.argv[1:]:diagnose(n)
