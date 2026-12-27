"""Render recorded development traces only. The nominal reference is never a Robust result."""
import os, math, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from p0video import graphics, image_at, encode, label, FG, SUB, GOLD, AQUA, BAD, BG
from c2common import R,S,N,sha,p0,dump,get,budget,lock
from c1signal import SCALE
D=R/'meeting'
MODES={'revised':'C1   /   True context','fixed':'C1   /   Fixed context',
       'fatnom':'C1   /   Nominal PPO','fatpass':'Passive   /   No torque','passive':'Passive   /   Normal capacity'}
COLORS=[AQUA,'#98bffe',GOLD,'#d2c0ff']
def put(d,x,y,s,n=16,c=FG,b=False):
    label(d,x,y,s,n,c,b)
def trace(folder,r):
    a=folder/('%s-%02d'%(r['mode'],r['index']))/'trace.npz'
    assert sha(a)==r['trace_sha']
    with np.load(a) as z:t={k:z[k] for k in ('time','state','pose','capacity','cmd','interval','exo_in')}
    n=len(t['cmd']);tm=t['time']
    assert n+1==len(t['state'])==len(tm) and abs(tm[-1]-r['seconds'])<1e-6 and r['resets']==1
    np.testing.assert_allclose(t['cmd'],t['interval'][:,3:5],atol=1e-6)
    np.testing.assert_allclose(tm[:-1],np.arange(n)/50,atol=1e-6)
    t['xy']=t['pose'][:,:2]-t['pose'][0,:2]
    t.update(r=r,n=n)
    return t
def readout(t,k):
    r=t['r'];j=max(0,k-1);dt=t['time'][k]
    v=t['xy'][k,0]/dt if k else 0.
    status='WALKING'
    if k==t['n']:
        status='FALL' if r['fall'] else ('PASS' if r['passed'] else 'OUT OF LIMITS')
    actual='%.3f    %.3f'%tuple(t['capacity'][j])
    obs='%.3f    %.3f'%tuple(1+SCALE*t['exo_in'][j,4:]) if r['mode'] in ('fixed','revised') else 'No signal'
    torque='%+.2f    %+.2f'%tuple(t['cmd'][j,::-1])
    return status,dt,[('Capacity',actual),('Observed',obs),('Motor Nm',torque),
                      ('Speed',f'{v:.3f} m/s'),('Drift',f"{t['xy'][k,1]:+.3f} m")]
def canvas(title,subtitle,tm):
    im=Image.new('RGB',(1280,720),'#0a1928');d=ImageDraw.Draw(im)
    put(d,19,15,title,23,FG,True);put(d,20,49,subtitle,15,SUB)
    put(d,1114,23,'%05.2f s'%tm,26,AQUA,True)
    return im,d
def render_tasks(pool,tracks,start,count,w,h):
    cache={}
    for offset in range(start,start+count,24):
        budget(15)
        ticks=list(range(offset,min(offset+24,start+count)))
        ids=[[(i,min(2*(j+1),t['n'])) for i,t in enumerate(tracks)] for j in ticks]
        keys=list(dict.fromkeys(p for row in ids for p in row if p not in cache))
        tasks=[(False,w,h,tracks[i]['state'][k]) for i,k in keys]
        for p,pixels in zip(keys,pool.imap(image_at,tasks,chunksize=2)):
            cache[p]=Image.fromarray(pixels)
        for j,row in zip(ticks,ids):
            yield j,[(tracks[i],k,cache[(i,k)]) for i,k in row]
        cache={p:cache[p] for p in ids[-1] if p[1]==tracks[p[0]]['n']}
def grid(pool,tracks,count):
    end=max(t['r']['seconds'] for t in tracks)
    for j,items in render_tasks(pool,tracks,0,count,320,243):
        tm=min((j+1)/25,end)
        im,d=canvas('Myo-NMI    /    Capacity loss and recovery     ·     C1 reference policies',
          'Development start 00   /   Same physical schedule   /   C2 Robust PPO excluded from this diagnostic',tm)
        for i,(t,k,pix) in enumerate(items):
            x=14+(i%2)*630;y=76+(i//2)*297
            d.rounded_rectangle((x,y,x+619,y+287),radius=9,fill=BG)
            status,dt,vals=readout(t,k)
            put(d,x+13,y+12,MODES[t['r']['mode']],19,COLORS[i],True)
            put(d,x+326,y+14,status+'    %05.2f s'%dt,16,AQUA if status in ('WALKING','PASS') else BAD,True)
            im.paste(pix,(x+5,y+40))
            put(d,x+341,y+53,'LEFT   /   RIGHT',14,SUB,True)
            for m,(name,value) in enumerate(vals):
                yy=y+82+m*38
                put(d,x+341,yy,name,16,SUB);put(d,x+443,yy,value,16,FG,True)
            if status=='FALL':
                d.rectangle((x+5,y+245,x+324,y+282),fill='#622e3b')
                put(d,x+16,y+253,'FALL   /   last state held',17,FG,True)
        d.rectangle((14,672,1264,676),fill='#263f54')
        d.rectangle((14,672,14+1250*tm/90,676),fill=AQUA)
        put(d,16,689,'Physical capacity and policy input are shown separately.   Speed is cumulative.   Drift is signed.   Simulation only.',16,SUB)
        yield im
def failure(pool,t,start,count):
    for j,items in render_tasks(pool,[t],start,count,752,520):
        _,k,pix=items[0];status,tm,vals=readout(t,k)
        im,d=canvas('Myo-NMI    /    Unassisted fall     ·     Development replay',
            'Normal capacity   /   Median-duration fall on the 24-start development bank   /   Termination at %.2f s'%t['r']['seconds'],tm)
        im.paste(pix,(16,85));x=789
        put(d,x,96,'Passive exoskeleton',25,FG,True)
        put(d,x,143,'START %02d     /     '%t['r']['index']+status,21,BAD if status=='FALL' else GOLD,True)
        put(d,x,207,'LEFT   /   RIGHT',16,SUB,True)
        for m,(name,value) in enumerate(vals):
            put(d,x,250+m*49,name,19,SUB);put(d,x+176,250+m*49,value,20,FG,True)
        put(d,x,510,'Min height this step',18,SUB)
        put(d,x+227,510,'%.6f m'%t['interval'][k-1,0],19,BAD if status=='FALL' else FG,True)
        put(d,x,555,'Fall threshold    < 0.70 m',19,SUB)
        d.rectangle((16,632,1264,637),fill='#263f54')
        d.rectangle((16,632,16+1248*tm/t['r']['seconds'],637),fill=BAD)
        put(d,16,655,'Continuous excerpt ending at termination.    No restart.    Speed is cumulative.    Simulation only.',18,SUB)
        yield im
def run(mode):
    budget(120)
    D.mkdir(exist_ok=True)
    if mode=='reference':
        out=D/'c1-dev';modes=list(MODES)[:4]
        lock(D/'reference-lock.json',dict(split='dev',index=0,modes=modes,human=sha(S/'human.npz')))
        rows=p0.batch('dev',[0],modes,out,S/'human.npz',{'revised':S/'context.npz',
            'fixed':S/'context.npz','fatnom':S/'nominal.npz'},workers=N,save=True)
        tracks=[trace(out,r) for r in rows]
        assert len({r['start_sha'] for r in rows})==1
        for t in tracks:
            np.testing.assert_allclose(t['capacity'],max(tracks,key=lambda x:x['n'])['capacity'][:t['n']])
        assert [t['r']['mode'] for t in tracks]==modes
        count=(max(t['n'] for t in tracks)+1)//2
        with mp.get_context('fork').Pool(max(1,N-2),initializer=graphics) as pool:
            verified=encode(D/'c1-reference.mp4',grid(pool,tracks,count),count)
    elif mode=='failure':
        decision=get(R/'selection.json')
        assert not decision['qualified']
        rows=get(R/'selected'/'summary.json')
        drops=sorted([r for r in rows if r['fall']],key=lambda r:(r['seconds'],r['index']))
        case=drops[(len(drops)-1)//2]
        h=R/'selected'/'human.npz';out=D/'fall';i=case['index']
        lock(D/'failure-lock.json',dict(index=i,human=sha(h),case=case['start_sha'],event=case['seconds']))
        r=p0.batch('wide',[i],['passive'],out,h,{},workers=1,save=True)[0]
        for name in ('start_sha','human','steps','fall','passed'):assert r[name]==case[name]
        for name in ('seconds','speed','dy'):np.testing.assert_allclose(r[name],case[name],atol=1e-9,rtol=0)
        t=trace(out,r);end=(t['n']+1)//2;start=max(0,end-300);count=end-start
        with mp.get_context('fork').Pool(max(1,N-2),initializer=graphics) as pool:
            verified=encode(D/'passive-failure.mp4',failure(pool,t,start,count),count)
        verified.update(first_tick=start*2,termination=r['seconds'],index=i)
    else:raise ValueError(mode)
    dump(D/(mode+'-verified.json'),verified);print(mode,verified)
if __name__=='__main__':
    # When timeout creates a new process group, an interactive decoder can stop on SIGTTIN.
    with open(os.devnull,'rb') as null:
        os.dup2(null.fileno(),0)
    run(sys.argv[1])
