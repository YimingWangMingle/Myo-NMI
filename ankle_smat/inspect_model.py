"""Inspect the compiled muscles, verify the H1 action and read the paired A0 preview."""
from trials import *
def check():
    preflight()
    meta=read(A0/'manifest/muscle_preview.figure.json')
    i=meta['index'];p,zp=paths('phase',i)
    assert meta['source']==sha(zp)==read(p)['sha256']
    e=environment('phase',bank('wide'));e.reset(i);m=e.m
    _,w=host()[0].inputs()
    for field,kind in [('dyntype',mj.mjtDyn.mjDYN_MUSCLE),('gaintype',mj.mjtGain.mjGAIN_MUSCLE),
                       ('biastype',mj.mjtBias.mjBIAS_MUSCLE),('trntype',mj.mjtTrn.mjTRN_TENDON)]:
        assert np.all(getattr(m,'actuator_'+field)==kind)
    assert (m.nu,m.na,m.ntendon)==(26,26,26)
    assert set(m.actuator_trnid[:,0])==set(range(m.ntendon))
    assert np.array_equal(m.actuator_actadr,np.arange(m.na))
    with np.load(zp) as v:
        k=round(meta['source_s']*HZ);n=int(v['phys_index'][k])
        assert abs(v['time'][k]-meta['source_s'])<1.e-7 and n==k*24
        a=host()[0].actor(w,v['obs'][k])
        np.testing.assert_allclose(a,v['action'][k],rtol=0.,atol=2e-6)
        excitation=.5+.5*a
        assert np.all((excitation>=0)&(excitation<=1))
        out=[]
        for j in range(m.nu):
            out.append(dict(index=j,muscle=m.actuator(j).name,tendon_id=int(m.actuator_trnid[j,0]),
              excitation=excitation[j],activation=v['act'][k,j],activation_20ms_later=v['act'][k+1,j],
              signed_actuator_force_N=v['muscle_force_N'][k,j]))
        snap=dict(index=i,t=meta['source_s'],trajectory=sha(zp),policy=meta['checkpoint'],
             code=sha(__file__),protocol=P['version'],muscles=m.nu,meshes=m.nmesh,tendons=m.ntendon,
             target_RL_N=v['command_N'][k],actual_RL_N=v['physics'][n,:,7],ankle_RL_Nm=v['physics'][n,:,3],
             right_soleus=out[11],verified=['muscle dynamics','gain','bias','tendon transmission','policy replay'])
        assert snap['right_soleus']['muscle']=='soleus_r'
        table(ROOT/'model/muscles.csv',out)
        put(ROOT/'model/summary.json',snap)
        return snap
if __name__=='__main__':print(jsonstr(check()))
