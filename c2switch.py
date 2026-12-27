"""Start-switch diagnostics. Never open the test bank."""
import multiprocessing as mp
from types import SimpleNamespace
from c2common import *
import starts_bank as bank
DIR=R/'diagnostics'
def initgen():
    global wide,old,now
    bank.initialize(SimpleNamespace(human=S/'human.npz',seconds=9,input_speed=1.25,align=False))
    now=actor(S/'human.npz');old=actor(S/'generator.npz')
    wide=readbank(starts('wide'))
    # Ensure the larger frozen actor sees its path channel after a fresh reset.
    orig=bank.w.reset
    def reset(*args,**kwargs):
        orig(*args,**kwargs);bank.w.path_width=bank.w.human[0].shape[1]
    bank.w.reset=reset
def launch(w,h,source,tick):
    w.human=h;w.reset(source,1.25)
    for i in range(tick):
        assert not w.step()
def advance(w):
    rows=[]
    for k in range(100):
        done=w.step()
        rows.append(np.r_[w.save(),w.obs(),w.path_prev,w.path_vy,w.out,w.feet(),p0.loads(w)])
        if done:break
    return np.stack(rows)
def trace(w,rng):
    s=snapshot(w,rng)
    pos=w.d.body('pelvis').xpos.copy()
    vel=np.array([w.d.joint('pelvis_t'+c).qvel[0] for c in 'xyz'])
    leg=list(w.feet());strap=p0.loads(w,True)
    base=advance(w)
    restore(w,s,rng)
    replay=advance(w)
    np.testing.assert_array_equal(base,replay)
    restore(w,s,rng)
    w.path_reset();w.path_width=w.human[0].shape[1]
    diff=abs(w.obs()-s['observation']).max()
    altered=advance(w)
    return dict(steps=len(base),replay_max=float(abs(replay-base).max()),state=arrsha(s['state']),
        path_reset_obs_delta=diff,path_reset_state_delta_1=float(abs(base[0]-altered[0]).max()),
        path_reset_state_delta_common=float(abs(base[:len(altered)]-altered[:len(base)]).max()),
        regenerated_steps=len(altered),support=leg,v=vel.tolist(),act=s['act'].tolist(),initial_y=float(pos[1]),
        line=s['attrs']['line_y'],path_speed=s['attrs']['path_vy'],previous=s['attrs']['path_prev'],
        cuff_rl=strap,gap_rl=s['out'][1:3].tolist(),target=float(s['observation'][64]))
def match(i):
    budget(12);w=bank.w;rng=np.random.default_rng(6100+i)
    source=int(wide['source'][i]);phase=float(wide['fraction'][i])
    launch(w,old,source,int(wide['tick'][i]))
    np.testing.assert_array_equal(w.save(),wide['state'][i])
    info=dict(index=i,source=source,phase=phase,old=trace(w,rng))
    w.human=now
    cyc,check=bank.collect(source);info['generation']=check
    if not cyc:return info,None
    row=cyc[0];length=row['end']-row['start']
    tick=row['start']+int(round(length*phase))
    if tick>=row['end']:return info,None
    launch(w,now,source,tick)
    e=dict(state=w.save().copy(),history=w.hist.copy(),source=source,tick=tick,
           fraction=(tick-row['start'])/length,phase=(source+tick*.9/1.28)%w.length,split='paired')
    assert abs(e['fraction']-phase)<=.5/length+1e-9
    info.update(new=trace(w,rng),fraction=e['fraction'])
    return info,e
def main():
    initgen()
    with mp.get_context('fork').Pool(N) as pool:values=pool.map(match,range(24),chunksize=1)
    dump(DIR/'switch.json',[a for a,b in values])
    indices=[i for i,(a,b) in enumerate(values) if b is not None]
    print('current generated',len(indices),'of 24, exact continuation checked',flush=True)
    if not indices:return
    z={k:np.stack([(v or values[indices[0]][1])[k] for a,v in values]) for k in values[indices[0]][1]}
    np.savez_compressed(DIR/'aligned.npz',valid=indices,**z)
    for key,f in [('current-old','generator'),('current-current','human')]:
        out=DIR/key
        p0.init();p0.cache['paired']=z
        with mp.get_context('fork').Pool(N) as pool:
            rows=pool.map(p0.episode,[('paired',i,'passive',out,S/(f+'.npz'),None,1.25,'screen') for i in indices],chunksize=1)
        dump(out/'summary.json',rows)
        print(key,len(rows),sum(r['completed'] for r in rows),sum(r['passed'] for r in rows),flush=True)
if __name__=='__main__':main()
