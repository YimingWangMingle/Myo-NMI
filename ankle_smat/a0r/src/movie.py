"""Read-only accepted-state renderer. No integration. Use 1 thread per OSMesa context."""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1')
from base import *
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
import shutil,math,multiprocessing as mp
from resources import capacity,measure,pressure
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
OUT=ROOT/'video_jobs';ST=ROOT/'snapshots'
NAVY='#10283C';INK='#142D41';G='#52697A';BG='#EAF0F3';LIGHT='#C8DCE4';TEAL='#007468';BLUE='#185C96';RED='#B8482C';YEL='#F6B251';ICE='#77E6D9'
LOAD=[RED,BLUE]
TITLE={4:'零指令',5:'零指令',6:'双侧恒定 40 N',7:'双侧恒定 40 N',8:'在线步相控制'}
@lru_cache(None)
def font(sz,b=False):
    p='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc'
    return ImageFont.truetype(p,sz,index=2)
def text(d,x,y,t,size=24,c=INK,b=False,anchor='lt'):
    d.text((x,y),t,font=font(size,b),fill=c,anchor=anchor)
def add(scene,kind,pos,size,col,rot=None):
    assert scene.ngeom<scene.maxgeom
    g=scene.geoms[scene.ngeom];scene.ngeom+=1
    mj.mjv_initGeom(g,kind,np.asarray(size,float),np.asarray(pos,float),np.eye(3).ravel() if rot is None else rot,np.asarray(col,np.float32))
    return g
def extract(p,dest):
    # Exact 40-step stride over the 1200 Hz physics clock.
    r=read(p.with_suffix('.json'))
    assert sha(p)==r['archive']
    with np.load(p,allow_pickle=False) as a:
        frames=a['render'];k=np.arange(len(frames))*40;z=a['physics'][k];cmd=a['command_N'][k//24]
        assert np.max(abs(frames[:,[12,29]]-z[:,:,0]))<1e-6
        y=frames[:,2]-frames[0,2] # replaced below by the signed pelvis position from FK at each frame
        x=frames[:,0]
        win=np.maximum(0,np.arange(len(frames))-30)
        speed=(x-x[win])*30/np.maximum(1,np.arange(len(frames))-win)
        speed[0]=frames[0,60]
        compressed(dest,state=frames,cmd=cmd,F=z[:,:,4],active=z[:,:,6],cuff=z[:,:,10],torque=z[:,:,3],speed=speed,y0=a['points'][0,0,1])
    return dict(archive=r['archive'],host=r['role'],frames=len(k),snapshot=sha(dest),end=r['result']['elapsed_s'],reason=r['result']['reason'],
                cid=r['result']['cid'],index=r['result']['index'],xml=r['result']['model']['xml'],mass=r['result']['model']['mass'],inertia=r['result']['model']['inertia'])
def export(ids,mode='main'):
    folder=ROOT/'out'/sha('protocol.yaml')
    for c,i in ids:
        k=f'{c:02}-{i:02}';p=folder/f'closed-{C[c-1][:2]}-{k}.npz'
        if not p.is_file():continue
        dest=ST/(k+'.npz')
        if dest.exists() and dest.with_suffix('.json').exists():
            assert read(dest.with_suffix('.json'))['snapshot']==sha(dest)
        else:put(dest.with_suffix('.json'),extract(p,dest))
        print(k,end=' ',flush=True)
class Stage:
    def __init__(self):
        # Identical payload geometry and meshes confirmed before rendering. No kit computes physical forces here.
        self.e=env('14','passive',0);e=self.e;m=e.m
        self.info=timing_model(e)
        self.opt=mj.MjvOption();self.opt.sitegroup[:]=0
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.tend=m.actuator_trnid[:,0].copy();assert len(set(self.tend))==26
        m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[232,240,244]
        tex=m.tex_data[m.tex_adr[1]:].reshape(-1,3);old=tex[:,0].copy()
        tex[:]=[157,178,192];tex[old>100]=[178,196,207];tex[old>200]=[210,222,229]
        m.geom('ground-plane').size[1]=30;m.mat_reflectance[:]=0;m.geom_rgba[m.geom_type==7]=[.96,.86,.69,1.]
        m.vis.headlight.ambient[:]=.45;m.vis.headlight.diffuse[:]=.40;m.vis.headlight.specular[:]=.12
        m.vis.quality.offsamples=2;m.vis.quality.shadowsize=256;m.tendon_width[:]=.0075
        m.tendon_width[self.tend[[10,11,23,24]]]=.009
        self.view=mj.Renderer(m,height=554,width=748)
        self.parts=load('14')[2].read_config()['installation_reference']['payload_per_side']
    def image(self,v,j,angle):
        e=self.e;m=e.m;d=e.d
        f=v['state'][j]
        d.qpos[:]=f[:60];d.qvel[:]=f[60:120];d.act[:]=f[120:];d.time=j/30
        mj.mj_forward(m,d)
        for k,t in enumerate(self.tend):
            a=float(np.clip(d.act[k],0,1));m.tendon_rgba[t]=[.51+.47*a,.31-.24*a,.26-.19*a,1.]
        y=float(d.body('pelvis').xpos[1]-v['y0'])
        cam=self.cam;cam.azimuth=96.;cam.elevation=-6.;cam.distance=2.65
        cam.lookat[:]=d.body('pelvis').xpos;cam.lookat[2]=.95
        if angle=='top':
            cam.elevation=-89.5;cam.azimuth=90;cam.lookat[2]=.54;cam.distance=3.75
        if angle=='detail':
            cam.azimuth=113.;cam.elevation=-7.;cam.distance=1.03
            cam.lookat[:]=d.joint('ankle_angle_r').xanchor+.36*(d.joint('knee_angle_r').xanchor-d.joint('ankle_angle_r').xanchor)
        if angle=='fall':
            cam.lookat[2]=min(.92,max(.75,cam.lookat[2]));cam.distance=2.75
        self.view.update_scene(d,camera=cam,scene_option=self.opt);sc=self.view.scene
        for flag in ('mjRND_REFLECTION','mjRND_FOG','mjRND_SHADOW'):sc.flags[getattr(mj.mjtRndFlag,flag)]=0
        def rod(a,b,r,color):
            if np.linalg.norm(a-b)<1e-8:return
            t=mj.mjtGeom.mjGEOM_CAPSULE
            geo=add(sc,t,a,[r,.01,0],color);mj.mjv_connector(geo,t,r,a,b)
        for k,t in enumerate(e.suit.mounts):
            g=t.geometry(d);u=g['A_m']-g['direction']*v['cuff'][j,k]*.001
            for spec in self.parts:
                body=d.body('ankle_'+spec['part']+'_'+t.side.lower())
                add(sc,mj.mjtGeom.mjGEOM_BOX,body.xpos,np.array(spec['equivalent_box_mm'])/2000,
                    (.01,.25,.31,1.) if k==0 else (.08,.17,.42,1.),body.xmat)
            rod(g['A_m'],u,.009,(1.,.54,.02,1.));rod(u,g['B_m'],.007,(0.,.91,.84,1.))
            for pt in [g['A_m'],g['B_m']]:add(sc,mj.mjtGeom.mjGEOM_SPHERE,pt,[.011]*3,(1.,.64,.05,1.))
        if angle=='top':
            x=float(cam.lookat[0]);yref=float(v['y0'])
            rod(np.array([x-3,yref,.008]),np.array([x+3,yref,.008]),.009,(.10,.34,.59,.7))
            for k in range(math.floor(x-3),math.ceil(x+3)):
                rod(np.array([k,yref-.08,.01]),np.array([k,yref+.08,.01]),.008,(.10,.34,.59,.8))
        return Image.fromarray(self.view.render()),y
@lru_cache(6)
def data(k):
    p=ST/(k+'.npz');meta=read(p.with_suffix('.json'))
    assert meta['snapshot']==sha(p) and all(scene.info[f]==meta[f] for f in ('mass','inertia','xml'))
    with np.load(p) as z:return {r:z[r] for r in z.files},meta
def frame(clip,i):
    j=clip['start']+i//clip['repeat']
    img=Image.new('RGB',(1600,900),BG);d=ImageDraw.Draw(img)
    d.rectangle((0,0,1600,100),fill=NAVY)
    text(d,32,16,'MYO-NMI     /     A0-R     /     冻结人体  056',18,ICE,True)
    text(d,32,47,clip['title'],34,'white',True)
    text(d,1565,19,f"开发起点 {clip['index']:02}     ·     {clip['tag']}",20,'#B5D0DE',True,'rt')
    text(d,1565,52,f"仿真时间  {j/30:05.2f} s",30,'white',True,'rt')
    for p,(c,angle) in enumerate(zip(clip['codes'],clip['views'])):
        k=f"{c:02}-{clip['index']:02}"
        v,meta=data(k);assert j<meta['frames']
        model,y=scene.image(v,j,angle)
        x=28+782*p;color=TEAL if c in (5,7,8) else BLUE
        d.rounded_rectangle((x,118,x+762,841),12,fill='white')
        d.rounded_rectangle((x+12,128,x+115,163),8,fill=color)
        text(d,x+64,145,'v1.'+C[c-1][1],23,'white',True,'mm')
        text(d,x+131,134,f"{c:02}   {TITLE[c]}",22,INK,True)
        text(d,x+744,135,dict(side='侧视',top='俯视  /  蓝线为起始方向参考',detail='右踝特写',fall='侧视')[angle],20,G,False,'rt')
        img.paste(model,(x+7,174))
        d.rectangle((x+19,187,x+232,261),fill='#F8FBFC')
        text(d,x+32,199,f"速度   {v['speed'][j]:.2f} m/s",21,INK,True)
        text(d,x+32,231,f"侧移   {y:+.3f} m",21,INK,True)
        row=d
        for h,(lbl,value) in enumerate([('指令 N','cmd'),('实际主动 N','active'),('交互力 N','F'),('踝矩 N·m','torque')]):
            xx=x+102+h*170
            text(row,xx,739,lbl,18,G,True)
            for l in (0,1):
                yy=771+30*l
                if h==0:text(row,x+24,yy,('右','左')[l],20,LOAD[l],True)
                text(row,xx,yy,f"{v[value][j,l]:.2f}",21,LOAD[l] if h==2 else INK,h==2)
                if h==2:
                    row.rectangle((xx+82,yy+7,xx+147,yy+13),fill='#E9EFF3')
                    row.rectangle((xx+82,yy+7,xx+82+65*min(1,max(0,float(v['F'][j,l])/160)),yy+13),fill=LOAD[l])
    text(d,34,861,'红色路径为模拟肌肉激活    ·    青色为拉索    ·    右侧与左侧分别读数    ·    仿真结果，未经实机标定',18,G)
    text(d,1565,859,clip['note'],20,RED if '跌倒' in clip['note'] else TEAL,True,'rt')
    d.rectangle((0,894,int(1599*(i+1)/clip['count']),899),fill=TEAL)
    return img
def init():
    global scene
    scene=Stage()
def encode(task):
    clip,lo,hi=task;dest=OUT/'parts'/('%s-%05d.mp4'%(clip['id'],lo));meta=dest.with_suffix('.json')
    if meta.exists() and read(meta)['spec']==clip and read(meta)['sha']==sha(dest):return hi-lo
    start=time.time();tmp=dest.with_suffix('.part.mp4')
    cmd=['/usr/bin/ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r','30','-i','-','-an',
         '-vf','scale=out_color_matrix=bt709','-c:v','libx264','-crf','17','-threads','1','-filter_threads','1','-preset','veryfast','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    prev=None
    with proc.stdin:
        for i in range(lo,hi):
            if i==lo or i//clip['repeat']!=prev:
                pixels=frame(clip,i).tobytes()
                prev=i//clip['repeat']
            proc.stdin.write(pixels)
    assert proc.wait()==0
    os.replace(tmp,dest)
    put(meta,dict(start=lo,end=hi,host=H,sha=sha(dest),frames=hi-lo,render=sha(__file__),spec=clip,wall_s=time.time()-start))
    return hi-lo
def perform(fname):
    guard=ROOT/'STOPPED_AFTER_A0R'
    assert not guard.exists() and time.time()+600<read('inputs/lease.json')['stop']
    tasks=[(c,l,h) for c,l,h in read(fname)[H]]
    (OUT/'parts').mkdir(exist_ok=True,parents=True)
    signals=ROOT/'logs/finished.json';width=capacity()['workers']
    begin=last=time.monotonic();cpu=measure()[0];count=lastcount=0
    with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context('fork'),initializer=init) as pool:
        pending={}
        while tasks or pending:
            allowed=width if signals.exists() else max(0,width-len(read('logs/status.json')['active']))
            while tasks and len(pending)<allowed:
                t=tasks.pop(0);pending[pool.submit(encode,t)]=t
            if not pending:time.sleep(.25);continue
            for future in wait(pending,timeout=1,return_when=FIRST_COMPLETED).done:
                count+=future.result();pending.pop(future)
            now=time.monotonic()
            if now-last>=60 or not (tasks or pending):
                x,r=measure()
                with (OUT/'resources.jsonl').open('a') as f:
                    f.write(json.dumps(dict(host=H,cpu_s=x-cpu,dt=now-last,utilization=(x-cpu)/((now-last)*width),
                           frames=count,fps=(count-lastcount)/(now-last),remaining=len(pending)+len(tasks),**pressure()))+'\n')
                cpu=x;last=now;lastcount=count
            put(OUT/'progress.json',dict(at=time.time(),frames=count,active=len(pending),queue=len(tasks),elapsed=now-begin))
    put(OUT/'done.json',dict(frames=count,at=time.time(),host=H))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='extract':export(json.loads(sys.argv[2]))
    if op=='preview':
        export([[7,0],[6,0],[8,0]])
        init()
        for c,codes,views in [('check',[6,7],['side','side']),('step',[8,8],['side','top'])]:
            one=dict(title='相同指令下的传力对照' if c=='check' else '在线步相控制  /  连续 90 秒',tag='原速 1×',start=0,index=0,repeat=1,count=2700,codes=codes,views=views,note='主动张力上限为单侧 100 N')
            frame(one,373).save(ST/(c+'.png'))
        scene.view.close()
    if op=='encode':
        with lock(OUT/'render.lock'):perform(sys.argv[2])
