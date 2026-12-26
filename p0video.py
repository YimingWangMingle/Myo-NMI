"""OSMesa replay of recorded states. No integration, time warping or pose changes."""
import os
os.environ['MUJOCO_GL']='osmesa'
os.environ['PYOPENGL_PLATFORM']='osmesa'
os.environ['LP_NUM_THREADS']='1'
import argparse
import json
import math
import subprocess as sp
import multiprocessing as mp
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import p0 as p
from walker import mj,STATE
from evaluate import digest
from video import camera, palette, verify

BG='#112336'
FG='#f4f8fc'
SUB='#bed0df'
AQUA='#50e0c4'
GOLD='#faca6e'
BAD='#ff9286'
names=['No Exo','Passive Exo','Nominal PPO','Context PPO']
methods=p.MODES[:4]
colors=['#566b88','#198677','#bd6814','#2859bb']
@lru_cache
def font(sz,bold):
    return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',sz)

def label(d,x,y,s,n=19,c=FG,b=False):
    d.text((x,y),s,font=font(n,b),fill=c,anchor='lt')


class Track:
    def __init__(self,path):
        self.path=path
        self.r=r=json.loads((path/'metrics.json').read_text())
        assert r['split']=='dev'
        self.name=names[methods.index(r['mode'])]
        z=path/'trace.npz'
        assert digest(z)==r['trace_sha']
        with np.load(z) as a:
            self.state=a['state']
            self.pos=a['pose'][:,:2]-a['pose'][0,:2]
            self.obs=a['human_in']
            self.info=a['interval']
            self.g=a['shield']
            self.cap=a['capacity']
            assert np.all(self.cap==1)
        self.n=len(self.obs)
        self.count=math.ceil(r['seconds']*25-1e-6)
        self.imp=np.cumsum(self.info[:,8])/50
        self.speed=np.gradient(self.pos[:,0])*50

    def metrics(self,k):
        o=self.info[k]
        motors=f'{o[3]:+.2f} / {o[4]:+.2f}' if self.name!='No Exo' else 'N/A'
        gap=f'{max(o[1:3]):.1f} mm' if self.name!='No Exo' else 'N/A'
        return motors,gap

    def status(self):
        r=self.r
        return ('FALL' if r['fall'] else 'PASS' if r['passed'] else 'OUTSIDE P0 LIMITS')


def graphics():
    global sims,views
    p.init()
    sims={False:p.dressed,True:p.naked}
    views={}
    for w in sims.values():
        palette(w.m)
        w.m.vis.quality.offsamples=0
        w.m.vis.quality.shadowsize=256


def image_at(task):
    bare,width,height,state=task
    w=sims[bare]
    key=bare,width,height
    if key not in views:
        views[key]=mj.Renderer(w.m,height=height,width=width)
    r=views[key]
    mj.mj_setState(w.m,w.d,state,STATE)
    mj.mj_forward(w.m,w.d)
    cam=camera()
    cam.lookat[:]=w.d.body('pelvis').xpos
    cam.lookat[0]+=.1
    cam.lookat[2]=.93
    cam.distance=2.95
    r.update_scene(w.d,camera=cam)
    for f in ('mjRND_SHADOW','mjRND_REFLECTION','mjRND_FOG'):
        r.scene.flags[getattr(mj.mjtRndFlag,f)]=0
    return r.render()


def frames(pool,t,w,h,first=0,last=None):
    bare=t.name=='No Exo'
    last=t.count if last is None else last
    for off in range(first,last,48):
        arg=[(bare,w,h,t.state[2*j]) for j in range(off,min(off+48,last))]
        yield from pool.imap(image_at,arg,chunksize=2)


def status_line(t):
    r=t.r
    fail=[]
    if r['fall']: fail.append(f"fall at {r['seconds']:.2f}s")
    if abs(r['dy'])>1: fail.append('lateral drift > 1 m')
    if not .81<=r['speed']<=.99: fail.append('speed')
    if (r['gap'] or 0)>50: fail.append('strap gap')
    if not r['old'] and not fail: fail.append('gait or protection')
    return ' / '.join(fail) if fail else 'all gates passed'


def single(pool,t,first=0,last=None,diagnostic=False):
    for j,img in enumerate(frames(pool,t,810,640,first,last),first):
        k=j*2
        canvas=Image.new('RGB',(1280,720),BG)
        canvas.paste(Image.fromarray(img),(0,70))
        d=ImageDraw.Draw(canvas)
        label(d,25,23,'Myo-NMI   /   P0',23,AQUA,True)
        label(d,278,23,t.name+'   ·   Normal strength',23,FG,True)
        label(d,836,22,'FAILURE REVIEW' if diagnostic else 'DEVELOPMENT   /   1×',19,GOLD,True)
        label(d,1105,22,f'{j/25:05.2f} s',23,FG,True)
        label(d,25,92,f"Start {t.r['index']}    /    Target 0.90 m/s",19,BG,True)
        label(d,25,122,'CPU simulation   ·   26 muscles',16,BG)
        x=839
        label(d,x,92,'FORWARD SPEED',16,AQUA,True)
        label(d,x,120,f'{t.speed[k]:.2f} m/s',39,FG,True)
        mean=t.pos[k,0]*50/k if k else 0
        def row(y,left,right,c=FG):
            label(d,x,y,left,18,SUB)
            d.text((1250,y),right,font=font(18,True),fill=c,anchor='rt')
        row(184,'Mean speed',f'{mean:.3f} m/s' if k else '—')
        row(219,'Forward travel',f'{t.pos[k,0]:.2f} m')
        row(254,'Lateral shift',f'{t.pos[k,1]:+.3f} m',BAD if abs(t.pos[k,1])>1 else FG)
        d.line((x,296,1250,296),fill='#45617b')
        label(d,x,319,'EFFORT AND MECHANICS',16,AQUA,True)
        torque,gap=t.metrics(k)
        row(361,'Motor R/L (Nm)',torque)
        row(396,'Activation sum of squares',f'{t.info[k,8]:.3f}')
        row(431,'Accumulated I/D',f'{t.imp[k]/t.pos[k+1,0]:.3f} s/m' if t.pos[k+1,0]>.01 else '—')
        row(466,'Strap peak',gap)
        row(501,'Min pelvis height',f'{t.info[k,0]:.3f} m')
        flags=' + '.join(s for i,s in [(1,'Clip'),(2,'Ramp'),(4,'Limit'),(8,'Slew')] if t.g[k]&i)
        row(536,'Guard',flags or ('None' if t.name!='No Exo' else 'N/A'))
        d.line((x,582,1250,582),fill='#45617b')
        label(d,x,605,t.status(),21,AQUA if t.r['passed'] else BAD,True)
        label(d,x,641,status_line(t),16,SUB)
        d.line((0,715,int(1280*j/2250),715),fill=AQUA,width=6)
        yield canvas


def encode(path,iterable,count):
    if path.exists():
        return verify(path,count)
    tmp=path.with_suffix('.part.mp4')
    with sp.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24',
            '-r','25','-i','-','-c:v','libx264','-crf','18','-threads','2','-preset','veryfast',
            '-g','25','-bf','0','-sc_threshold','0','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=sp.PIPE) as proc:
        for j,frame in enumerate(iterable):
            assert frame.size==(1280,720)
            proc.stdin.write(frame.tobytes())
            if j in (0,count//2,count-1):
                frame.save(path.with_suffix(f'.{j}.jpg'),quality=91)
        proc.stdin.close()
        assert proc.wait()==0 and j+1==count
    result=verify(tmp,count)
    tmp.replace(path)
    return result

def grid(pool,tracks):
    count=max(t.count for t in tracks)
    stopped={}
    for offset in range(0,count,18):
        tasks=[]
        for j in range(offset,min(offset+18,count)):
            for i,t in enumerate(tracks):
                if j<t.count or j==t.count:
                    tasks.append((i==0,640,308,t.state[min(2*j,t.n)]))
        pixels=pool.imap(image_at,tasks,chunksize=2)
        for j in range(offset,min(offset+18,count)):
            canvas=Image.new('RGB',(1280,720),BG)
            d=ImageDraw.Draw(canvas)
            for i,t in enumerate(tracks):
                x=640*(i%2);y=360*(i//2)
                if j<=t.count:
                    stopped[i]=Image.fromarray(next(pixels))
                canvas.paste(stopped[i],(x,y+30))
                k=min(2*j,t.n-1)
                label(d,x+10,y+6,t.name,17,AQUA,True)
                label(d,x+220,y+7,'Normal strength',15,SUB)
                label(d,x+435,y+7,f"Start {t.r['index']}    {j/25:05.2f} s",15,FG,True)
                label(d,x+13,y+42,f"{t.speed[k]:.2f} m/s",17,BG,True)
                label(d,x+13,y+68,f"Y  {t.pos[k,1]:+.2f} m",16,BG)
                label(d,x+13,y+93,f"Σa²  {t.info[k,8]:.2f}",16,BG)
                label(d,x+10,y+341,'Torque R/L (Nm)  '+t.metrics(k)[0]+'     Strap  '+t.metrics(k)[1],14)
                if j>=t.count or (j==t.count-1 and t.r['fall']):
                    d.rectangle((x+86,y+234,x+552,y+284),fill=BG)
                    label(d,x+108,y+248,f"FALL   {t.r['seconds']:.3f} s    /    end of trial",21,BAD,True)
            d.line((640,0,640,720),fill='#60778c',width=2)
            yield canvas


def topview(old,new):
    ends=[old,new]
    frames=max(t.count for t in ends)
    xmax=max(85,max(t.pos[:,0].max() for t in ends)+2)
    yr=max(14,max(np.abs(t.pos[:,1]).max() for t in ends)+1)
    for j in range(frames):
        im=Image.new('RGB',(1280,720),'#f2f6fa')
        d=ImageDraw.Draw(im)
        d.rectangle((0,0,1280,80),fill=BG)
        label(d,38,24,'P0    /    World-frame path',29,FG,True)
        label(d,565,29,new.name+'    ·    Normal strength',20,AQUA,True)
        label(d,1120,26,f"{j/25:05.2f} s",25)
        label(d,45,108,'Lateral displacement (m)    /    Shaded band  ±1 m',19,BG,True)
        label(d,1040,108,f"Dev start   {new.r['index']}",19,BG,True)
        sy=178/yr; sx=1090/xmax
        d.rectangle((100,344-sy,1190,344+sy),fill='#d4ece5')
        for k in range(0,int(xmax),10):
            x=100+sx*k
            d.line((x,164,x,524),fill='#d0d8e1')
            label(d,x-6,532,str(k),16,BG)
        for k in range(-10,11,5):
            y=344-sy*k
            d.line((100,y,1190,y),fill='#acbbc9')
            label(d,48,y-8,str(k),16,BG)
        label(d,531,556,'Forward displacement (m)',16,BG)
        for i,t in enumerate(ends):
            k=min(j*2,t.n)
            if j>=t.count-1:k=t.n
            pts=[(100+sx*x,344-sy*y) for x,y in t.pos[:k+1:max(1,k//500),:]]
            x,y=t.pos[k,:]
            xx,yy=100+sx*x,344-sy*y
            pts.append((xx,yy))
            col=['#ac5020','#116499'][i]
            d.line(pts,fill=col,width=4)
            d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=col)
            flag='FALL' if t.r['fall'] and k==t.n else 'Complete' if k==t.n else 'Walking'
            label(d,54,606+44*i,['Original','Selected'][i],22,col,True)
            label(d,260,606+44*i,f"X   {x:.2f} m       Y   {y:+.2f} m        {flag}   {min(j/25,t.r['seconds']):.2f} s",21,BG)
        yield im


def make(folder):
    plan=json.loads((folder/'plan.json').read_text())
    dest=folder/'videos'
    dest.mkdir(exist_ok=True)
    group=[Track(folder/'chosen'/x) for x in methods]
    t=group[plan['method']]
    old=Track(folder/'old')
    fail=Track(folder/'fail') if (folder/'fail').exists() else None
    assert all(g.r['start_sha']==t.r['start_sha'] for g in group+[old])
    full=dest/('01_walk_90s.mp4' if t.r['passed'] else f'01_longest_{t.count/25:g}s_not_qualified.mp4')
    catalog={}
    def register(path,frames,n):
        catalog[path.name]=encode(path,frames,n)
        print(path.name,n,flush=True)
    with mp.get_context('fork').Pool(6,initializer=graphics) as pool:
        register(full,single(pool,t),t.count)
        count=min(750,t.count)
        begin=875 if t.count>=1625 else 0
        clip=dest/('02_meeting_30s.mp4' if begin==875 else f'02_excerpt_{count/25:g}s.mp4')
        # Trim by decoded frame index so even a non-keyframe boundary remains exact.
        sp.run(['ffmpeg','-v','error','-y','-ss',str(begin/25),'-i',str(full),'-frames:v',str(count),
                '-c:v','copy','-map','0:v:0','-movflags','+faststart',str(clip)],check=True)
        catalog[clip.name]=verify(clip,count)
        def hashes(x):
            raw=sp.check_output(['ffmpeg','-v','error','-i',str(x),'-f','framemd5','-'])
            return [l.split(b',')[-1] for l in raw.splitlines() if not l.startswith(b'#')]
        assert hashes(clip)==hashes(full)[begin:begin+count]
        register(dest/'04_before_after.mp4',topview(old,t),max(old.count,t.count))
        if fail:
            j=max(0,fail.count-250)
            register(dest/'05_failure.mp4',single(pool,fail,j,fail.count,True),fail.count-j)
        register(dest/'03_comparison.mp4',grid(pool,group),max(g.count for g in group))
    records=[]
    for tr in group+[old]+([fail] if fail else []):
        records.append(dict(role=str(tr.path.relative_to(folder)),first_frame=0,last_interval=tr.n-1,
                            **tr.r))
    for name in catalog:
        for when,frame in [('first',0),('middle',int(catalog[name]['stream']['nb_frames'])//2),
                           ('last',int(catalog[name]['stream']['nb_frames'])-1)]:
            sp.run(['ffmpeg','-v','error','-y','-i',str(dest/name),'-vf',f'select=eq(n\\,{frame})',
                   '-frames:v','1','-q:v','2',str(dest/(name[:2]+'_'+when+'.jpg'))],check=True)
    from shutil import copy2
    copy2(dest/'01_middle.jpg',dest/'cover.jpg')
    p.write(dest/'manifest.json',dict(plan=plan,records=records,fps=25,control_stride=2,
           excerpt_range=[begin,begin+count],failure_range=[j,fail.count] if fail else None,
           content_match=True,strength='Normal strength',videos=catalog))
    (dest/'DEMO_GUIDE.md').write_text(f"""# P0 会议视频

仅用于仿真研究。主片采用开发起点 {t.r['index']} 的 {t.name}，正常肌力，目标 0.90 m/s。
实际结果为 {t.status()}，前进 {t.r['distance']:.2f} m，侧移 {t.r['dy']:+.2f} m。请在汇报时与留出集统计分开说明。

1. 01 是实速连续轨迹。片头和全程标注验收状态。若未合格，保留失败或超限信息。
2. 02 取原片第 {begin/25:g} 至 {(begin+count)/25:g} 秒，已验证解码帧一致。
3. 03 四组同起点、同钟、同尺度。跌倒后保留最后状态并标明实际终止时间。
4. 04 为同一起点优化前后的俯视轨迹。阴影带为 ±1 m，判定使用终点横向净位移。
5. 05 取代表性失败的末段。激活平方和是仿真代价，不能直接解释为人体代谢消耗。

画面由 OSMesa 对保存的物理状态离线渲染。机位跟随骨盆，漂移按世界坐标报告。
""")

if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]))

