"""Faithful OSMesa replays at the original clock. No forward simulation."""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1')
import sys,math,json,subprocess as sp,multiprocessing as mp
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from p0video import font,FG,SUB,AQUA,BAD,GOLD,BG
from video import camera,palette,verify
from walker import Walker,mj,STATE
from p0r_auto import dump,get,sha,iso
from c2common import R,N

def put(d,x,y,txt,n=25,col=FG,b=False):
    d.text((x,y),txt,font=font(n,b),fill=col,anchor='lt')
def init():
    global w,render
    w=Walker()
    palette(w.m);w.m.vis.quality.offsamples=0;w.m.vis.quality.shadowsize=256
    w.m.vis.global_.offwidth=max(1250,w.m.vis.global_.offwidth)
    w.m.vis.global_.offheight=max(960,w.m.vis.global_.offheight)
    render={}
def world_guides(scene,x,centre,path):
    # Add graphics only after mj_forward. These geometries never enter the model.
    def geom(kind,size,pos,rgba):
        if scene.ngeom>=scene.maxgeom:raise RuntimeError('overlay geometry limit')
        item=scene.geoms[scene.ngeom]
        mj.mjv_initGeom(item,kind,np.asarray(size,dtype=np.float64),np.asarray(pos,dtype=np.float64),
            np.eye(3,dtype=np.float64).reshape(9),np.asarray(rgba,dtype=np.float32))
        scene.ngeom+=1
        return item
    for offset in (-1.,0.,1.):
        color=(.99,.68,.15,1.) if offset else (.05,.15,.25,1.)
        geom(mj.mjtGeom.mjGEOM_BOX,[6.,.012,.001],[x,centre+offset,.006],color)
    for left,right in zip(path,path[1:]):
        a=np.array([*left,.026]);b=np.array([*right,.026])
        if np.linalg.norm(b-a)<1.e-6:continue
        item=geom(mj.mjtGeom.mjGEOM_CAPSULE,[.01,.01,.01],a,(.02,.92,.79,1.))
        mj.mjv_connector(item,mj.mjtGeom.mjGEOM_CAPSULE,.013,a,b)

def picture(data):
    state,width,height,overlay=data
    if (width,height) not in render:
        render[width,height]=mj.Renderer(w.m,height=height,width=width)
    v=render[width,height]
    mj.mj_setState(w.m,w.d,state,STATE);mj.mj_forward(w.m,w.d)
    c=camera();c.lookat[:]=w.d.body('pelvis').xpos
    c.distance=2.86;c.lookat[2]=.93;c.azimuth=90.
    if overlay is not None:
        centre,path=overlay
        c.elevation=-89.9;c.distance=3.85;c.lookat[1]=centre;c.lookat[2]=.65
    v.update_scene(w.d,camera=c)
    if overlay is not None:world_guides(v.scene,c.lookat[0],centre,path)
    for k in ('mjRND_SHADOW','mjRND_REFLECTION','mjRND_FOG'):
        v.scene.flags[getattr(mj.mjtRndFlag,k)]=0
    return v.render()
class Track:
    def __init__(self,root,r,name):
        self.r=r;self.name=name
        file=root/('passive-%02d'%r['index'])/'trace.npz'
        assert sha(file)==r['trace_sha'] and r['resets']==1 and r['peak_actual_torque']==0
        with np.load(file) as z:
            assert not z['cmd'].any() and not z['interval'][:,3:5].any()
            self.state=z['state'];self.time=z['time'];self.world=z['pose'][:,:2];self.xy=self.world-self.world[0]
            self.gap=np.maximum.accumulate(z['interval'][:,1:3].max(1))
        self.n=len(self.state)-1;self.frames=(self.n+1)//2
        np.testing.assert_allclose(self.time[:-1],np.arange(self.n)/50,atol=1.e-6)
        assert abs(self.time[-1]-r['seconds'])<1.e-6
    def label(self,k):
        if k<self.n:return 'WALKING',AQUA
        if self.r['fall']:return 'FALL   /   %.2f s   ·   last state'%self.time[-1],BAD
        return ('STRICT PASS',AQUA) if self.r['passed'] else ('OUTSIDE LIMITS',GOLD)
    def metadata(self):
        return dict(name=self.name,source=self.r['source'],index=self.r['index'],policy=self.r['human'],
            trace=self.r['trace_sha'],start=self.r['start_sha'],seconds=self.r['seconds'],passed=self.r['passed'],fall=self.r['fall'])
def panel(d,t,k,x,y):
    status,color=t.label(k)
    put(d,x,y,t.name,31,FG,True);put(d,x,y+56,status,27,color,True)
    tm=t.time[k];v=t.xy[k,0]/tm if tm>0 else 0
    for j,(key,value) in enumerate([('Time',f'{tm:.2f} s'),('Mean speed',f'{v:.3f} m/s'),
           ('Lateral offset',f'{t.xy[k,1]:+.3f} m'),('Peak strap gap',f'{t.gap[max(0,k-1)]:.2f} mm')]):
        put(d,x,y+127+j*66,key,24,SUB)
        put(d,x+240,y+127+j*66,value,26,FG,True)
def plot(d,t,k,rect):
    x,y,W,h=rect
    d.rounded_rectangle((x,y,x+W,y+h),radius=12,fill='#0b192a')
    put(d,x+20,y+17,'World path   /   metres',22,SUB,True)
    lim=max(1.5,math.ceil(abs(t.xy[:,1]).max()+.05));dist=max(81,math.ceil(t.xy[:,0].max()))
    tx=lambda m:x+35+int((W-60)*m/dist)
    ty=lambda m:y+int(h*.55-m*(h*.32)/lim)
    for a in (-1,1):
        d.line((tx(0),ty(a),tx(dist),ty(a)),fill='#986648',width=2)
        put(d,x+2,ty(a)-8,f'{a:+}',17,GOLD)
    d.line((tx(0),ty(0),tx(dist),ty(0)),fill=SUB,width=2)
    pts=[(tx(px),ty(py)) for px,py in t.xy[:k+1:max(1,k//650)]]
    end=(tx(t.xy[k,0]),ty(t.xy[k,1]))
    d.line(pts+[end],fill=AQUA,width=4)
    d.ellipse((end[0]-6,end[1]-6,end[0]+6,end[1]+6),fill=FG)
    put(d,x+25,y+h-28,'0',17,SUB);put(d,x+W-66,y+h-28,str(dist)+' m',17,SUB)
def frames(pool,tracks,first,count,mode):
    pair=len(tracks)>1
    width,height=(895,632) if pair else (1200,890)
    held={}
    for start in range(first,first+count,12):
        ids=range(start,min(start+12,first+count))
        keys=list(dict.fromkeys((i,min((j+1)*2,t.n)) for j in ids for i,t in enumerate(tracks)))
        order=[p for p in keys if p not in held]
        jobs=[]
        for i,k in order:
            u=tracks[i];overlay=None
            if mode=='top':
                overlay=(float(u.world[0,1]),u.world[max(0,k-180):k+1:3].copy())
            jobs.append((u.state[k],width,height,overlay))
        imgs=dict(held)
        for key,a in zip(order,pool.imap(picture,jobs,chunksize=1)):imgs[key]=Image.fromarray(a)
        for j in ids:
            im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
            t=tracks[0];k=min((j+1)*2,t.n)
            header={'full':'Continuous walking','compare':'Matched start   /   first 30 seconds','top':'World-frame path','failure':'Failure replay','preview':'Development preview','test':'Render check'}[mode]
            put(d,36,27,'Myo-NMI    /    H1     ·     '+header,38,FG,True)
            put(d,35,87,'Passive Exo    ·    Motors 0 Nm    /    Normal capacity    /    Start %02d    /    0.90 m/s target'%t.r['index'],24,SUB)
            put(d,1610,35,'%.2f s'%min((j+1)/25,max(u.r['seconds'] for u in tracks)),41,AQUA,True)
            for i,u in enumerate(tracks):
                s=min((j+1)*2,u.n)
                if pair:
                    x=35+945*i
                    im.paste(imgs[i,s],(x,148))
                    status,col=u.label(s)
                    put(d,x,811,u.name,31,FG,True)
                    put(d,x+390,815,status,26,col,True)
                    tm=u.time[s]
                    put(d,x,875,'%.2f s     /     %.3f m/s     /     offset %+.3f m'%(tm,u.xy[s,0]/tm,u.xy[s,1]),26)
                    put(d,x,931,'Peak strap %.2f mm    ·    Final: %s'%(u.r['gap'] if s==u.n else u.gap[s-1],
                        ('fall %.2f s'%u.r['seconds'] if u.r['fall'] else ('pass' if u.r['passed'] else 'outside limits'))),24,SUB)
                else:
                    im.paste(imgs[i,s],(32,140));panel(d,u,s,1270,172);plot(d,u,s,(1260,590,628,340))
                    if mode=='failure':put(d,1273,958,'Fall at %.4f s'%u.r['seconds'],26,BAD,True)
                    elif mode=='top':
                        put(d,1273,949,'Navy centreline    /    Gold guides at ±1 m',22,GOLD)
                        put(d,1273,986,'Turquoise    /    Recorded pelvis path',22,AQUA)
                    else:put(d,1273,958,'Reference line at initial Y   /   limits ±1 m',22,GOLD)
            if mode=='failure' and k>=t.n:
                put(d,1273,998,'Frozen at the last recorded state',21,SUB)
            pos=min(1.,(j-first+1)/(t.frames-first)) if mode=='failure' else (j-first+1)/count
            d.rectangle((32,1050,1888,1056),fill='#344c65');d.rectangle((32,1050,32+1856*pos,1056),fill=AQUA)
            yield im
        held={p:imgs[p] for p in keys if p[1]==tracks[p[0]].n}
def movie(pool,out,mode,tracks,start,count):
    rec=dict(type=mode,first_frame=start,frames=count,tracks=[u.metadata() for u in tracks])
    if mode=='top':rec.update(fixed_initial_y=True,view='world-centred',path='recorded pelvis positions')
    if mode=='failure':rec.update(freeze_frames=75,simulation_end=tracks[0].r['seconds'])
    target=out.with_suffix('.mp4');info=out.with_suffix('.json')
    if target.is_file() and info.exists():
        old=get(info);assert old['request']==rec and sha(target)==old['sha256']
        return old
    tmp=out.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24',
         '-r','25','-i','-','-c:v','libx264','-threads','2','-crf','18','-preset','veryfast','-g','25',
         '-bf','0','-sc_threshold','0','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with sp.Popen(cmd,stdin=sp.PIPE) as p:
        for j,im in enumerate(frames(pool,tracks,start,count,mode)):
            p.stdin.write(im.tobytes())
            if j in (0,count//2,count-1):im.save(out.parent/(out.name+f'.{j}.jpg'),quality=92)
        p.stdin.close();assert p.wait()==0 and j+1==count
    check=verify(tmp,count)
    tmp.replace(target);check.update(request=rec);dump(info,check)
    return check
def choose(rows):
    ok=sorted([r for r in rows if r['passed']],key=lambda r:(abs(r['dy']),r['index']))
    if ok:return ok[(len(ok)-1)//2]
    return max(rows,key=lambda r:(r['seconds'],-r['index']))
def render(mode,folder=None,label=None,output=None):
    root=R/'baseline' if folder is None else Path(folder)
    rows=get(root/'summary.json');base=get(R/'baseline/summary.json')
    case=choose(rows);t=Track(root,case,label or 'C1   /   baseline')
    out=R/('media' if mode=='final' else 'previews')/(label.replace(' ','-') if label else mode)
    if output is not None:out=Path(output)
    out.mkdir(exist_ok=True,parents=True)
    res=[]
    workers=min(N-2,6) if mode=='final' else 2
    with mp.get_context('fork').Pool(max(workers,1),initializer=init) as pool:
        if mode in ('test','preview'):
            res.append(movie(pool,out/'preview',mode,[t],0,min(t.frames,25 if mode=='test' else 250)))
        else:
            b=next(v for v in base if v['index']==case['index']);assert b['start_sha']==case['start_sha']
            ref=Track(R/'baseline',b,'C1   /   baseline')
            res.append(movie(pool,out/('01_full_90s' if case['passed'] else '01_longest_not_passed'),'full',[t],0,t.frames))
            res.append(movie(pool,out/'02_meeting_30s','compare',[ref,t],0,750))
            res.append(movie(pool,out/'03_top_view','top',[t],0,t.frames))
            fail=sorted((r for r in rows if r['fall']),key=lambda r:r['seconds'])
            cases=fail or sorted((r for r in base if r['fall']),key=lambda r:r['seconds'])
            u=Track(root if fail else R/'baseline',cases[(len(cases)-1)//2],label if fail else 'Historical C1 failure')
            first=max(0,u.frames-375)
            res.append(movie(pool,out/'04_failure','failure',[u],first,u.frames-first+75))
    manifest=dict(recorded=iso(),mode=mode,rule='lower median absolute endpoint drift of strict passes or longest if none, matched baseline, lower median-duration fall or historical C1. The last recorded failure state is held for three seconds.',videos=res)
    dump(out/'video_manifest.json',manifest);print(mode,len(res),out.name)
if __name__=='__main__':
    with open(os.devnull,'rb') as fd:os.dup2(fd.fileno(),0)
    render(*sys.argv[1:])
