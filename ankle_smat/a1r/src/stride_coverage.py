"""Quantify the part of each signed, same-side stride profile hidden by the two short exchange windows."""
from host_gate import require_worker
require_worker()
from force_modes import *
from share_window import STEPS
def support(g,h,start,delta):
    # An interior stride is compared to both ipsilateral and contralateral heel windows.
    # Include both bracketing samples for linear interpolation, and both neighboring cycles.
    onsets=np.flatnonzero(h[g] & (np.arange(len(h[g]))>=start))
    earlier=np.flatnonzero(h.any(0))
    intervals=[]
    for a,b in zip(onsets[:-1],onsets[1:]):
        span=b-a
        if not (32<=span<=95 and h[1-g,a:b].sum()==1 and not h[1-g,a]):continue
        knots=np.linspace(a,b,101)
        distance=np.stack([np.abs(x[:,None]-earlier[None,:]-delta) for x in (np.floor(knots),np.ceil(knots))])
        # Return a conservative envelope of potential direct window coverage.
        intervals.append(np.any(distance<=.5*(int(STEPS[-1])-int(STEPS[0])),axis=(0,2)))
    return intervals
def energy(y,cover):
    assert y.shape==cover.shape and y.shape[-2:]==(2,101) and y.ndim==4
    assert np.isfinite(y).all() and np.isfinite(cover).all() and 0.<=np.min(cover)<=np.max(cover)<=1.
    common=np.broadcast_to(np.mean(y,(0,1),keepdims=True),y.shape)
    eps=y-common;total=(y*y).sum((0,1,3))
    assert np.all(total>0.)
    norm=lambda x:x.sum((0,1,3))/total
    np.testing.assert_allclose(norm(common**2)+norm(eps**2),1.,atol=1.e-12)
    return dict(common=norm(common**2),outside=norm(y*y*(1.-cover)),uncovered=1.-cover.mean((0,1,3)),
        middle=norm(y*y*((np.arange(101)>=20)&(np.arange(101)<46))),bias=common[0,0],rms=np.sqrt((y**2).mean((0,1,3))))
def coverage():
    require_worker('B')
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and valid()==sha('inputs.lock.json')
    path=Path('logs/force-modes');src=read(path/'summary.json')
    assert src['code']==sha('src/force_modes.py') and sha(path/'residuals.npz')==src['raw']
    assert src['split']=='train' and src['input']==valid()
    rows=[]
    for v in src['results']:
        tag=v['tag'];p=Path('logs','impact-'+tag)
        assert sha(p/'summary.json')==v['source'] and tag in TAGS
        st=read(p/'summary.json')
        with np.load(path/'residuals.npz') as f:y=f[tag][:,:,[1,3]]
        assert len(y)==len(v['cases']) and st['split']=='train' and st['tag']==tag
        cover=[];count=0
        for i,r in enumerate(v['cases']):
            old=next(o for o in st['records'] if o['i']==r['i'])
            assert old['split']=='train' and old['hash']==arr(bank('train')['state'][r['i']])
            data=p/f"{r['i']:02d}.npz"
            assert sha(data)==old['archive']
            with np.load(data) as d:
                hit=events(d['force'][::24])[1].T
            mask=[]
            for j in [0,1]:
                u=support(j,hit,100,.5*(STEPS[0]+STEPS[-1]))
                if not u:raise RuntimeError((tag,i,j))
                count+=len(u);mask.append(np.mean(u,axis=0))
            cover.append(mask)
        cov=np.repeat(np.asarray(cover)[:,:,None,:],2,axis=2)
        a=energy(y,cov)
        print(tag,len(y),count,*(np.round(a[k],3) for k in ('common','outside','middle','uncovered')),flush=True)
        rows.append(dict(tag=tag,starts=len(y),n=count,**a))
    out=Path('logs/stride-coverage.json')
    pkt=dict(code=sha(__file__),data=sha(path/'summary.json'),examined=rows,steps=STEPS,
        inputs=valid(),ppo=False,split='train',physical=0,worker=H)
    if out.is_file():assert read(out)==json.loads(jsonstr(pkt))
    else:put(out,pkt)
if __name__=='__main__':coverage()
