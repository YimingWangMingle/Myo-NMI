"""Offline state playback. Neither simulation nor interpolation of missing frames."""
from trials import *
from functools import lru_cache
from PIL import Image,ImageFont,ImageDraw
import subprocess,re,math
NAMES={'bare':'No exo','mass':'Mass only','passive':'Zero command','pulse':'Alternating 40 N','constant':'Constant 40 N','phase':'Phase 40 N'}
NAVY='#10273B';GRAY='#536A78'; RED='#C1482A'; BLUE='#176897';TEAL='#00756E';PALE='#E5EDF1';GOLD='#D58327'
COL=[RED,BLUE];FPS=30
def ffmpeg():
    if shutil.which('ffmpeg'):return shutil.which('ffmpeg')
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
@lru_cache(maxsize=80)
def font(size,bold=False):
    for f in (['/System/Library/Fonts/Supplemental/Arial Bold.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if bold else
             ['/System/Library/Fonts/Supplemental/Arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']):
        if Path(f).exists():return ImageFont.truetype(f,size)
    return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',size,index=1 if bold else 0)
def txt(d,x,y,s,size=24,c=NAVY,b=False,anchor='lt'):
    d.text((x,y),str(s),font=font(size,b),fill=c,anchor=anchor)
def line(d,pts,c,w):d.line(pts,fill=c,width=w,joint='curve')
def circle(d,pt,r,c):
    x,y=pt;d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def median_index():
    src=[read(p)['summary'] for p in sorted((A0/'evaluation/closed').glob('*.json'))]
    total={}
    for i in sorted({s['index'] for s in src}):
        group=[s for s in src if s['index']==i]
        if len(group)==6 and min(s['nsub'] for s in group)>=108000:
            total[i]=np.median([abs(r['lateral_m']) for r in group])
    if not total:raise ValueError('select a recorded failure')
    med=np.median(list(total.values()))
    return min(total,key=lambda i:abs(total[i]-med))
def stream(m,i):
    p,zp=paths(m,i);r=read(p)
    if sha(zp)!=r['sha256']:raise ValueError('source')
    with np.load(zp) as z:
        v={k:z[k] for k in ('time','points','phys_index','command_N','on','qpos','hit')}
        v['response']=z['physics'][np.maximum(0,z['phys_index'].astype(int)-1)][:,:,[7,10,3,8]]
        v['response'][0]=0
        v['response_cmd']=np.vstack([np.zeros((1,2)),v['command_N'][:-1]])
        x=v['points'][:,0,0];y=v['points'][:,0,1]
        v['pos']=np.c_[x-x[0],y-y[0]]
        k=np.arange(len(x));before=np.maximum(0,k-50)
        v['speed']=(x-x[before])/np.maximum(v['time']-v['time'][before],1e-8)
        v['speed'][0]=z['qvel'][0,0]
    return dict(**v,r=r['summary'],digest=r['sha256'])
def draw_person(d,x,y,w,h,v,k):
    p=v['points'][k];sc=min(w/1.65,h/1.22);base=y+h-14
    def screen(a):return int(x+w/2+(a[0]-p[0,0])*sc),int(base-a[2]*sc)
    line(d,[(x,base),(x+w,base)],'#8DA5AF',3)
    for world in np.arange(round(p[0,0])-2,round(p[0,0])+2,.25):
        a=int(x+w/2+(world-p[0,0])*sc)
        if x<a<x+w:line(d,[(a,base),(a-4,base+8)],'#B7CAD1',2)
    line(d,[screen(p[1]),screen(p[0]),screen(p[6])],NAVY,11);circle(d,screen(p[0]),10,NAVY)
    for j in [1,0]:
        pts=[screen(a) for a in p[1+j*5:6+j*5]]
        hip,knee,ank,heel,toe=pts
        c=COL[j]
        line(d,[hip,knee,ank,heel,toe],c,max(6,int(sc*.034)))
        line(d,[ank,toe],c,max(3,int(sc*.016)))
        for a in pts[:3]:
            circle(d,a,max(7,int(sc*.026)),c)
            circle(d,a,max(3,int(sc*.013)),'white')
        if v['on'][k,j]:line(d,[(heel[0],base+4),(toe[0],base+4)],TEAL,6)
def plan(d,x,y,w,h,v,k):
    pos=v['pos'];scale=w/2.4
    def screen(a):return (round(x+w*.72+(a[0]-pos[k,0])*scale),round(y+h*.5-(a[1]-pos[k,1])*scale))
    d.rounded_rectangle((x,y,x+w,y+h),radius=9,fill='#F2F6F8')
    def ok(a):return x+5<a[0]<x+w-5 and y+5<a[1]<y+h-5
    start=max(0,k-150)
    pp=[screen(s) for s in pos[start:k+1] if ok(screen(s))]
    if len(pp)>1:line(d,pp,NAVY,3)
    for j in (0,1):
        for f in [*(np.flatnonzero(v['hit'][start:k,j])+start),k]:
            a,b=[screen(s[:2]-v['points'][0,0,:2]) for s in v['points'][f,[4+5*j,5+5*j]]]
            if ok(a) and ok(b):
                line(d,[a,b],COL[j] if f==k else ['#DC9D89','#89B1CD'][j],8)
                circle(d,a,4,COL[j])
    circle(d,screen(pos[k]),6,NAVY)
    txt(d,x+10,y+8,'TOP   /   2.4 m',15,GRAY,True)
def progress(d,x,y,w,v,k,large):
    unit=30 if large else 22
    dy=67 if large else 46
    for j,s in enumerate(SIDES):
        t=y+j*dy;c=COL[j]
        F,stroke,tau,pas=v['response'][k,j]
        req=v['response_cmd'][k,j]
        txt(d,x,t,s,unit,c,True)
        txt(d,x+w*.06,t,f'{req:3.0f} / {F:5.1f} N',unit,NAVY,True)
        txt(d,x+w*.40,t,f'{stroke:4.1f} mm',unit,GRAY)
        txt(d,x+w*.67,t,f'{tau:+5.2f} Nm',unit,GRAY)
        if v['on'][k,j]:circle(d,(x+w*.975,t+unit*.47),6,TEAL)
        a=x+w*.06;b=t+unit+6
        line(d,[(a,b),(x+w,b)],PALE,6)
        if F:line(d,[(a,b),(a+.94*w*F/100,b)],c,7)
        dx=a+.94*w*req/100
        line(d,[(dx,b-6),(dx,b+6)],NAVY,3)
def panel(d,x,y,w,h,v,t,large=False):
    k=min(len(v['time'])-1,int(np.searchsorted(v['time'],t+1e-9,'right'))-1)
    k=max(0,k)
    r=v['r'];x+=20;y+=16;w-=40;h-=25
    txt(d,x,y,NAMES[r['mode']],38 if large else 28,NAVY,True)
    txt(d,x+w,y+2,'FALL' if r['fall'] else ('PASS' if r['strict'] else 'STRICT FAIL'),26 if large else 21,TEAL if r['strict'] else RED,True,'rt')
    if large:
        draw_person(d,x,y+64,w*.54,h-86,v,k)
        left=x+w*.56;ww=w*.44
        txt(d,left,y+83,'TOP VIEW    /    heel contacts',21,GRAY,True)
        plan(d,left,y+122,ww,226,v,k)
        txt(d,left,y+385,'Speed  (1 s)             Lateral              Forward',23,GRAY)
        s=v['speed'][k];dx,dy=v['pos'][k]
        for u,val in enumerate((f'{s:.2f} m/s',f'{dy:+.2f} m',f'{dx:.2f} m')):
            txt(d,left+u*ww*.34,y+423,val,38,NAVY,True)
        txt(d,left,y+528,'Command / measured        Stroke            Ankle torque',22,GRAY,True)
        progress(d,left,y+571,ww,v,k,True)
        text=' / '.join(r['errors']) or 'all gates passed'
        txt(d,left,y+740,'Final result',21,GRAY,True)
        txt(d,left,y+778,text,22,RED,True)
    else:
        draw_person(d,x,y+57,w*.45,h-69,v,k)
        left=x+w*.47;ww=w*.53
        plan(d,left,y+50,ww,117,v,k)
        dx,dy=v['pos'][k];s=v['speed'][k]
        txt(d,left,y+193,f'{s:.2f} m/s     y {dy:+.2f} m     x {dx:.1f} m',23,NAVY,True)
        txt(d,left,y+248,'Cmd / measured           Stroke            Torque',18,GRAY,True)
        progress(d,left,y+284,ww,v,k,False)
        if r['fall']:txt(d,left,y+386,f"End of record    {r['elapsed_s']:.3f} s",18,RED,True)
def spec():
    idx=median_index()
    modes=['bare','mass','passive','pulse']
    return dict(meeting=(modes,idx,0,36,1.),full90=(['phase'],idx,0,90,1.),
           slow=(['phase'],idx,12,4,.25),failure=(modes,0,0,None,.125))
def verify(path,n):
    p=subprocess.run([ffmpeg(),'-nostdin','-hide_banner','-xerror','-i',str(path),'-an','-f','null','-'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    s=p.stdout.decode(errors='replace')
    frames=re.findall(r'frame=\s*(\d+)',s)
    if p.returncode or not frames or int(frames[-1])!=n or not all(x in s for x in ['h264','yuv420p','1920x1080','30 fps']):
        raise RuntimeError(s[-400:])
    return dict(decoded_frames=n,seconds=n/FPS,format='MP4/H.264 yuv420p 1920x1080 30 fps',sha256=sha(path))
def render(key,preview=False):
    modes,idx,start,duration,speed=spec()[key]
    vv=[stream(m,idx) for m in modes]
    dur=duration or max(v['time'][-1] for v in vv)
    n=round(dur*FPS/speed)
    path=A0/'videos'/(key+'.mp4')
    tmp=path.with_suffix('.partial.mp4')
    meta=A0/'manifest'/(key+'.json')
    if not preview and meta.exists() and path.exists() and read(meta)['sha256']==sha(path):return
    top={'meeting':'Four synchronized conditions','full90':'Phase controller   /   continuous 90 s','slow':'Stroke and tension   /   slow motion','failure':'Early fall   /   end frames held'}[key]
    canvas=Image.new('RGB',(1920,1080),'#EBF1F4');d=ImageDraw.Draw(canvas)
    d.rectangle((0,0,1920,113),fill=NAVY)
    txt(d,46,20,'MYO-NMI     /     A0     +     FROZEN H1',20,'#93DAD1',True)
    txt(d,46,57,top,37,'white',True)
    txt(d,46,1032,'SIDE + TOP    /    recorded landmarks',21,GRAY,True)
    txt(d,548,1032,'R   right',21,RED,True);txt(d,700,1032,'L   left',21,BLUE,True)
    txt(d,854,1032,'Contact',21,TEAL,True)
    txt(d,1040,1032,f'Target  0.90 m/s      |      Dev {idx:02}      |      Simulation only      |      {speed:g}x',22,NAVY,True)
    boxes=[(34,132,1852,872)] if len(vv)==1 else [(32+(i%2)*936,132+(i//2)*444,920,428) for i in range(4)]
    for x,y,w,h in boxes:d.rounded_rectangle((x,y,x+w,y+h),radius=16,fill='white')
    if not preview:
        proc=subprocess.Popen([ffmpeg(),'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    for frame in ([min(n-1,321)] if preview else range(n)):
        t=start+frame*speed/FPS
        if key=='failure' and frame==n-1:t=dur
        img=canvas.copy();d=ImageDraw.Draw(img)
        txt(d,1872,36,f'{t:06.2f}  /  {start+dur:.2f} s',42,'white',True,'rt')
        line(d,[(0,111),(int(1920*(frame+1)/n),111)],'#5BE2C3',5)
        for box,v in zip(boxes,vv):panel(d,*box,v,t,len(vv)==1)
        if preview:
            img.resize((1152,648),Image.Resampling.LANCZOS).save(ROOT/'ops'/(key+'.png'));return
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError('encode')
    rec=verify(tmp,n);os.replace(tmp,path)
    put(meta,dict(**rec,filename=path.name,source_s=[start,start+dur],playback=speed,index=idx,
        source_frames='50 Hz zero-order hold, final failure shown at recorded end',seed='deterministic frozen H1',
        checkpoint=sha(A0/'checkpoints/human.npz'),version=P['version'],renderer=sha(__file__),
        trajectories={v['r']['mode']:v['digest'] for v in vv}))
    print(key,n,rec['sha256'][:12])
if __name__=='__main__':
    for key in spec():render(key,len(sys.argv)>1 and sys.argv[1]=='preview')
