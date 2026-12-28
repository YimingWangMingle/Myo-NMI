"""Offline OSMesa playback of recorded qpos. No policy, integration or time interpolation."""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1')
import multiprocessing as mp
import subprocess as sp
from PIL import Image,ImageDraw
from h2core import *
from video import camera,palette,verify
from p0video import font

O=R/'report'
V=O/'videos'
V.mkdir(exist_ok=True,parents=True)
BG='#0C1C2B'
PANEL='#152D42'
GRID='#2C4960'
FG='#F5F9FB'
MUTED='#AFC9DA'
CYAN='#53E1CD'
GOLD='#FFCF77'
BAD='#FF947C'
FILES_OUT={'meeting':'01_meeting_30s','capacity':'02_capacity_90s','assist':'03_assistance_4way',
           'context':'04_context_comparison','failure':'05_failure'}
LABEL={'capacity':'Capacity change','assist':'Four controllers','context':'Capacity lookup','failure':'Failure review'}
COL={'capacity':'E1','assist':'E2','context':'E3','failure':'QC'}
def txt(d,at,s,n=24,c=FG,b=False,anchor='lt'):
    d.text(at,str(s),font=font(n,b),fill=c,anchor=anchor)
def load_meta():
    with (O/'conditions.csv').open() as f:
        totals={(r['cap'],r['ctl']):r for r in csv.DictReader(f) if r['split']=='wide'}
    return get(O/'selection.json'),get(O/'selected.json'),totals

def init_render():
    global w,views
    w=Walker()
    palette(w.m)
    w.m.vis.global_.offwidth=max(1100,w.m.vis.global_.offwidth)
    w.m.vis.global_.offheight=max(940,w.m.vis.global_.offheight)
    w.m.vis.quality.offsamples=0
    w.m.vis.quality.shadowsize=256
    views={}
def render_frame(job):
    qpos,width,height=job
    if (width,height) not in views:views[width,height]=mj.Renderer(w.m,height=height,width=width)
    w.d.qpos[:]=qpos
    mj.mj_forward(w.m,w.d)
    c=camera()
    c.azimuth=90.
    c.distance=2.94
    c.lookat[:]=w.d.body('pelvis').xpos
    c.lookat[2]=.91
    v=views[width,height]
    v.update_scene(w.d,camera=c)
    for opt in ('mjRND_SHADOW','mjRND_REFLECTION','mjRND_FOG'):
        v.scene.flags[getattr(mj.mjtRndFlag,opt)]=0
    return v.render()

class Track:
    def __init__(self,r,group):
        self.r=r
        self.id=r['id']
        self.group=group
        f=R/('runs' if r['host']==H else 'foreign')/self.id/'trace.npz'
        assert sha(f)==r['trace_sha']
        with np.load(f,allow_pickle=False) as z:
            self.t={k:z[k] for k in ('qpos','pose','time','motor','rho','interval','I')}
        self.n=len(self.t['time'])-1
        self.xy=self.t['pose'][:,:2]-self.t['pose'][0,:2]
        self.cost=np.r_[0.,np.cumsum(self.t['I'][:,0])]
        self.gaps=self.t['interval'][:,1:3].max(1)
        self.peak=np.maximum.accumulate(self.gaps)
        assert self.n==r['controls']
    def annotation(self,k):
        t=self.t
        j=max(0,k-1)
        a=max(0,k-50)
        dt=t['time'][k]-t['time'][a]
        v=(self.xy[k,0]-self.xy[a,0])/dt if dt else None
        dx=self.xy[k,0]
        J=self.cost[k]/dx if dx>=.5 else None
        return [t['time'][k],v,self.xy[k,1],J,t['rho'][j],t['motor'][j,::-1],self.gaps[j],self.peak[j]]
    def meta(self):
        return {k:self.r[k] for k in ('id','index','source','start_sha','ctl','cap','trace_sha','trajectory','fall',
                                       'seconds','controls','passed','gap','key')}
def phase(t):
    return 'Baseline' if t<20 else 'Decline' if t<50 else 'Minimum' if t<60 else 'Recovery'
def status(tr,k):
    if k==tr.n:
        if tr.r['fall']:return 'FALL  •  frozen at %.3f s'%tr.r['seconds'],BAD
        return ('STRICT PASS',CYAN) if tr.r['passed'] else ('COMPLETE  /  failed criteria',GOLD)
    if k and tr.peak[k-1]>50:return 'WALKING  /  gap > 50 mm',BAD
    return 'WALKING',CYAN
def capacity(d,x,y,width,rho):
    for j,side in enumerate('LR'):
        color=[CYAN,GOLD][j]
        u=y+34*j
        txt(d,(x,u),f'{side}   {100*rho[j]:5.1f}%',20,color,True)
        b=x+128
        d.rounded_rectangle((b,u+5,x+width,u+15),radius=4,fill=GRID)
        d.rounded_rectangle((b,u+5,b+(width-128)*rho[j],u+15),radius=4,fill=color)

def metrics(d,tr,k,x,y,width,dy=35,scale=1.):
    t,v,drift,J,rho,tau,gap,peak=tr.annotation(k)
    capacity(d,x,y,width,rho)
    fields=[('Speed  ·  m/s','N/A' if v is None else f'{v:.3f}'),
            ('Lateral  ·  m',f'{drift:+.3f}'),
            ('Motor L / R  ·  N·m',f'{tau[0]:+.2f} / {tau[1]:+.2f}'),
            ('Gap / max  ·  mm',f'{gap:.1f} / {peak:.1f}'),
            ('J to date  ·  s/m','N/A' if J is None else f'{J:.3f}')]
    for j,(lab,val) in enumerate(fields):
        z=y+79+j*dy
        txt(d,(x,z),lab,int(19*scale),MUTED)
        txt(d,(x+width,z),val,int(21*scale),BAD if j==3 and peak>50 else FG,True,'rt')
    label,color=status(tr,k)
    txt(d,(x,y+82+len(fields)*dy),label,int(19*scale),color,True)
    txt(d,(x+width,y+82+len(fields)*dy),f'{t:05.2f} s',int(19*scale),FG,True,'rt')

def panel(canvas,tr,k,img,slot,kind,plan):
    d=ImageDraw.Draw(canvas)
    large=kind=='capacity'
    solo=kind=='failure'
    x=34 if solo else 34+935*(slot%2)
    y=124 if large or solo else 124+(slot//2)*441
    wd=1852 if solo else 917
    height=866 if large or solo else 427
    d.rounded_rectangle((x,y,x+wd,y+height),radius=14,fill=PANEL)
    code='Nominal PPO' if tr.r['ctl']==M else tr.r['ctl']
    if kind=='context':
        role='Reference' if plan.get('unavailable') else ('Uniform' if slot%2==0 else 'Lookup')
        title=tr.r['cap']+'   /   '+role+'   ·   '+code
    else:title=tr.r['cap']+'   /   '+code
    txt(d,(x+20,y+18),title,26 if large else 23,FG,True)
    txt(d,(x+wd-19,y+19),f"Strict   {tr.group['passed']} / 24",21,CYAN,True,'rt')
    canvas.paste(img,(x+16,y+63))
    if large:
        t,v,drift,J,rho,tau,gap,peak=tr.annotation(k)
        xx=x+497
        metrics(d,tr,k,xx,y+96,393,53,1.08)
        txt(d,(xx,y+551),'CAPACITY   /   LEFT AND RIGHT',17,MUTED,True)
        for i,color in enumerate([CYAN,GOLD]):
            pts=[(xx+390*u/4500,y+617+118*(1-tr.t['rho'][u,i])/.06) for u in range(0,tr.n,10)]
            if len(pts)>1:d.line(pts,fill=color,width=3)
        hpos=xx+390*k/4500
        d.line((hpos,y+604,hpos,y+752),fill=FG,width=2)
        txt(d,(xx,y+775),'0 s',18,MUTED)
        txt(d,(xx+390,y+775),'90 s',18,MUTED,False,'rt')
    elif solo:
        xx=x+1085
        metrics(d,tr,k,xx,y+95,708,65,1.35)
        txt(d,(xx,y+598),'RECORDED EVENT',20,MUTED,True)
        txt(d,(xx,y+650),f"Pelvis below 0.70 m at {tr.r['seconds']:.3f} s",26,BAD,True)
        txt(d,(xx,y+712),f"Minimum height  {tr.r['min_height']:.6f} m",23)
        txt(d,(xx,y+755),f"Maximum strap gap  {tr.r['gap']:.2f} mm",23)
    else:metrics(d,tr,k,x+476,y+77,418,39)
def compose(kind,plan,tracks,keys,images,time_now):
    im=Image.new('RGB',(1920,1080),BG)
    d=ImageDraw.Draw(im)
    txt(d,(35,20),'MYO-NMI    /    H2    /    '+COL[kind],18,CYAN,True)
    txt(d,(34,55),'No eligible curve' if plan.get('unavailable') else LABEL[kind],35,GOLD if plan.get('unavailable') else FG,True)
    txt(d,(490,63),'Start %02d    •    Scripted capacity / Simulation'%plan['index'],23,MUTED)
    mode='0.5× slow motion' if kind=='failure' else '1× real time'
    txt(d,(1880,19),mode+'    /    '+phase(time_now),20,GOLD,True,'rt')
    txt(d,(1881,55),f'{time_now:05.2f} s',38,FG,True,'rt')
    for i,(tr,key) in enumerate(zip(tracks,keys)):
        panel(im,tr,key[1],images[key],i,kind,plan)
    msg='Speed over last 1 s   •   J = cumulative squared activation / distance   •   gap = larger side'
    if kind=='failure':msg='Recorded 50 Hz poses played at 25 fps. The final state is held after the fall.'
    if plan.get('fallback'):msg='No common completion. Longest joint duration shown. Falls are frozen at the last measured state.'
    if plan.get('unavailable'):msg='All five curves failed calibration. No uniform or lookup policy selected. Reference trials only.'
    txt(d,(36,1016),msg,20,MUTED)
    txt(d,(1877,1016),'L / R   •   0.90 m/s target',20,FG,True,'rt')
    d.rectangle((36,1056,1884,1062),fill=GRID)
    d.rectangle((36,1056,36+1848*min(1,time_now/90),1062),fill=CYAN)
    return im
def frames(pool,kind,plan,tracks,seq):
    size=(455,770) if kind=='capacity' else (1036,780) if kind=='failure' else (433,344)
    old={}
    for j in seq:
        if not j%200:active()
        keys=[(tr.id,min(j,tr.n)) for tr in tracks]
        jobs={key:(tr.t['qpos'][key[1]],*size) for tr,key in zip(tracks,keys) if key not in old}
        old.update({key:Image.fromarray(a) for key,a in zip(jobs,pool.map(render_frame,jobs.values(),chunksize=1))})
        now=tracks[0].t['time'][min(j,tracks[0].n)] if kind=='failure' else j/50.
        yield compose(kind,plan,tracks,keys,old,now)
        old={key:old[key] for tr,key in zip(tracks,keys) if key[1]==tr.n}
def ffcheck(file,n):
    result=verify(file,n)
    m=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,pix_fmt,width,height,avg_frame_rate','-of','json',str(file)]))['streams'][0]
    assert (m['codec_name'],m['pix_fmt'],m['width'],m['height'],m['avg_frame_rate'])==('h264','yuv420p',1920,1080,'25/1')
    result['stream'].update(m)
    result['full_decode']=True
    return result
def encode(kind,req,seq):
    name=FILES_OUT[kind]
    file=V/(name+'.mp4')
    marker=V/(name+'.json')
    if marker.exists() and file.exists():
        prev=get(marker)
        if prev['request']==req and sha(file)==prev['sha256']:return prev
    tmp=V/(name+'.part.mp4')
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25',
         '-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-preset','veryfast','-g','25','-bf','0',
         '-sc_threshold','0','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    start=time.monotonic()
    n=req['frames']
    with sp.Popen(cmd,stdin=sp.PIPE) as proc:
        for j,im in enumerate(seq):
            proc.stdin.write(im.tobytes())
            if j in (0,n//2,n-1):im.save(V/(name+'.%04d.jpg'%j),quality=93)
        proc.stdin.close()
        assert proc.wait()==0 and j+1==n
    rec=ffcheck(tmp,n)
    tmp.replace(file)
    rec.update(request=req,elapsed=time.monotonic()-start,file=file.name)
    put(marker,rec)
    print(kind,n,'verified',int(rec['elapsed']),'s',flush=True)
    return rec

def excerpts(reqs):
    for item in reqs:
        a=item['first_frame']
        b=a+item['frames']
        proc=sp.Popen(['ffmpeg','-v','error','-threads','2','-i',str(V/item['file']),'-vf',
                       f'trim=start_frame={a}:end_frame={b}', '-f','rawvideo','-pix_fmt','rgb24','-'],stdout=sp.PIPE)
        for j in range(b-a):
            data=proc.stdout.read(1920*1080*3)
            im=Image.frombytes('RGB',(1920,1080),data)
            d=ImageDraw.Draw(im)
            d.rectangle((31,1009,1485,1045),fill=BG)
            txt(d,(36,1015),item['caption'],21,GOLD,True)
            yield im
        assert proc.wait()==0
def common():
    return dict(human=FILES['h1_selected.npz'],nominal=FILES['nominal.npz'],renderer=sha(SRC/'h2media.py'),
                protocol=hashobj(get(R/'protocol.json')),fps=25,selection=sha(O/'selection.json'))
def meeting():
    parts=[]
    for i,(name,t) in enumerate(zip(('capacity','assist','context'),(17,50,72)),1):
        v=get(V/(FILES_OUT[name]+'.json'))
        assert sha(V/v['file'])==v['sha256']
        title='No eligible curve. Reference trials only.' if v['request']['plan'].get('unavailable') else LABEL[name]
        parts.append(dict(file=v['file'],sha=v['sha256'],first_frame=t*25,frames=250,tracks=v['request']['tracks'],
                          caption=f'EXCERPT {i} / 3     •     {t}–{t+10} s     /     {title}     •     strict passes per 24 starts'))
    encode('meeting',dict(**common(),frames=750,parts=parts),excerpts(parts))
    all_clips=[get(V/(a+'.json')) for a in FILES_OUT.values()]
    for rec in all_clips:
        assert sha(V/rec['file'])==rec['sha256'] and rec['full_decode']
    put(O/'video_manifest.json',dict(files=all_clips,rule=get(O/'selection.json'),recorded='qpos at 50 Hz, simulation only'))
def movie(pool,kind,preview=False):
    plans,recs,group=load_meta()
    p=plans[kind]
    ts=[Track(recs[k],group[recs[k]['cap'],recs[k]['ctl']]) for k in p['ids']]
    if kind=='failure':
        n=ts[0].n
        seq=list(range(max(0,n-350),n+1))+[n]*50
    else:seq=list(range(0,4500,2))
    if preview:
        sample=[seq[-1] if kind=='failure' else seq[1300]]
        next(frames(pool,kind,p,ts,sample)).save(ROOT/('preview-'+kind+'.jpg'),quality=93)
        return
    req=dict(**common(),plan=p,tracks=[t.meta() for t in ts],frames=len(seq),first_step=seq[0],last_step=seq[-1],
             speed=.5 if kind=='failure' else 1.,freeze_frames=50 if kind=='failure' else 0)
    encode(kind,req,frames(pool,kind,p,ts,seq))
def main():
    active()
    if sys.argv[1]=='meeting':return meeting()
    with mp.Pool(max(1,min(4,N-2)),initializer=init_render) as pool:
        for name in sys.argv[1:]:
            if name=='preview':
                for kind in LABEL:movie(pool,kind,True)
            else:movie(pool,name)
if __name__=='__main__':main()

