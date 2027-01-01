"""Read-only accepted-state renderer. No integration. Use 1 thread per OSMesa context."""
from host_gate import require_worker
require_worker()
import os
from basis import *
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
import shutil,math,multiprocessing as mp
from resources import capacity,measure,pressure
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
NAVY='#10283C';INK='#142D41';G='#52697A';BG='#EAF0F3';LIGHT='#C8DCE4';TEAL='#007468';BLUE='#185C96';RED='#B8482C';YEL='#F6B251';ICE='#77E6D9'
LOAD=[RED,BLUE]
@lru_cache(None)
def font(sz,b=False):
    p='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc'
    if not Path(p).exists():return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',sz,index=1 if b else 0)
    return ImageFont.truetype(p,sz,index=2)
def text(d,x,y,t,size=24,c=INK,b=False,anchor='lt'):
    d.text((x,y),t,font=font(size,b),fill=c,anchor=anchor)
def add(scene,kind,pos,size,col,rot=None):
    assert scene.ngeom<scene.maxgeom
    g=scene.geoms[scene.ngeom];scene.ngeom+=1
    mj.mjv_initGeom(g,kind,np.asarray(size,float),np.asarray(pos,float),np.eye(3).ravel() if rot is None else rot,np.asarray(col,np.float32))
    return g
class Stage:
    def __init__(self,mode):
        # Identical payload geometry and meshes confirmed before rendering. No kit computes physical forces here.
        self.e=make(mode,'dev');self.e.reset(0);e=self.e;m=e.m
        self.info=timing_model(e)
        self.opt=mj.MjvOption();self.opt.sitegroup[:]=0
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.tend=m.actuator_trnid[:,0].copy();assert len(set(self.tend))==26
        m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[232,240,244]
        tex=m.tex_data[m.tex_adr[1]:].reshape(-1,3);old=tex[:,0].copy()
        tex[:]=[157,178,192];tex[old>100]=[178,196,207];tex[old>200]=[210,222,229]
        m.mat_reflectance[:]=0;m.geom_rgba[m.geom_type==7]=[.96,.86,.69,1.]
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
        for k,t in enumerate(e.suit.mounts if e.suit else []):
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
import video_io as ff
from PIL import ImageOps
from judge import INITS
def pick(paths):
    rows=[[read(p/f'{c}-{i:02}.json') for i in range(24)] for c,p in paths]
    ids=[i for i in range(24) if all(rs[i]['complete'] for rs in rows)]
    if not ids:
        return max(range(24),key=lambda i:min(rs[i]['elapsed_s'] for rs in rows))
    values=np.array([[[rs[i]['speed_m_s'],abs(rs[i]['lateral_m'])] for rs in rows] for i in ids])
    distance=np.abs(values-np.median(values,axis=0))/[.09,1.]
    return ids[int(distance.sum((1,2)).argmin())]
def segment(p,c,i,label,first,length,repeat=1,earliest=False):
    path=p/f'{c}-{i:02}.npz';row=read(path.with_suffix('.json'))
    assert row['archive']==sha(path) and row['index']==i and row['cid']==c
    frames=(row['nsub']+39)//40
    lo=min(round(30*first),max(0,frames-round(30*length)))
    n=min(frames-lo,round(30*length))
    return dict(path=str(path),cid=c,start=i,label=label,lo=lo,frames=n*repeat,repeat=repeat,source_frames=frames,policy=row['policy'],
        archive=row['archive'],model=row['model']['xml'],condition=row['mode'],strict=row['strict'],fall=row['fall'],end_s=row['elapsed_s'],errors=row['errors'],early=earliest)
def render_data(c):
    z=Path(c['path'])
    with np.load(z) as a:
        f=a['render'];k=np.arange(len(f))*40;idx=k//24;phys=a['physics'][k]
        x=f[:,0];win=np.maximum(0,np.arange(len(f))-30);speed=(x-x[win])*30/np.maximum(1,np.arange(len(f))-win);speed[0]=f[0,60]
        a0=np.zeros((len(f),2))
        return dict(state=f,y0=a['points'][0,0,1],speed=speed,on=a['on'][idx],force=phys[:,:,4] if c['cid']==5 else a0,
            cuff=phys[:,:,10] if c['cid']==5 else a0,grf=a['vgrf_N'][idx],cmd=a['command_N'][idx])
def panel(scene,clip,z,j,part,count,stage):
    base=Image.new('RGB',(1600,900),'#F6F8FA');d=ImageDraw.Draw(base)
    c=clip['cid'];tm=j/30.;wh=clip['policy'][:8]
    title={2:'无设备',3:'仅质量 1.04 kg',5:'完整被动穿戴'}[c]
    d.rectangle((0,0,1600,110),fill=NAVY)
    text(d,46,19,'A1-R    /    '+stage+'     ·     v1.4',24,ICE,True)
    text(d,46,58,clip['label']+'   ·   '+title,32,'white',True)
    text(d,1555,21,f"起点 {clip['start']:02d}     /     模型 {wh}      /     {part:02d}  ·  {count:02d}",22,'#C4D0DB',False,'rt')
    status='提前跌倒' if clip['fall'] else '严格通过' if clip['strict'] else '走满 90 秒，未严格通过'
    text(d,1555,59,f"{status}     {tm:05.2f} s    /    {1/clip['repeat']:g}×",29,YEL if not clip['strict'] else ICE,True,'rt')
    for x,angle,heading in [(42,'side','侧视'),(810,'top','俯视')]:
        view,y=scene.image(z,j,angle)
        base.paste(view,(x,130))
        d.rounded_rectangle((x+15,147,x+107,192),radius=8,fill='white')
        text(d,x+61,170,heading,21,INK,True,'mm')
    d.rectangle((0,706,1600,900),fill='white')
    on=z['on'][j];contact='    '.join([s+('触地' if v else '离地') for s,v in zip('右左',on)])
    assert not z['cmd'][j].any()
    for x,h,v in [(48,'过去 1 秒步速',f"{z['speed'][j]:.2f} m/s"),(329,'横向位移',f"{y:+.2f} m"),(594,'双足接触',contact),(958,'双侧请求','0 / 0 N'),(1210,'交互力   右 / 左',f"{z['force'][j,0]:.1f} / {z['force'][j,1]:.1f} N")]:
        text(d,x,731,h,22,G);text(d,x,773,v,30,TEAL if x>900 else INK,True)
    d.rectangle((46,833,1554,839),fill='#D7E1E8')
    d.rectangle((46,833,46+1508*(j+1)/clip['source_frames'],839),fill=TEAL)
    info='连续原速回放' if clip['frames']==2700 and clip['repeat']==1 else '实测仿真片段'
    text(d,48,858,info+'    ·    单次移动起步    ·    确定性人体策略    ·    未施加主动助力',20,G)
    text(d,1554,858,f"回合时长 {clip['end_s']:.3f} s",20,G,False,'rt')
    return base
def film(path,clips,stage):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    t=time.time();p=path.with_suffix('.part.mp4')
    writer=ff.write_frames(str(p),(1600,900),fps=30,codec='libx264',quality=None,pix_fmt_out='yuv420p',macro_block_size=2,output_params=['-crf','17','-preset','veryfast','-threads','2','-movflags','+faststart'])
    writer.send(None);count=0
    try:
        for idx,r in enumerate(clips):
            z=render_data(r);scene=Stage(C[r['cid']])
            try:
                assert r['model']==scene.info['xml']
                for j in range(r['lo'],r['lo']+r['frames']//r['repeat']):
                    img=panel(scene,r,z,j,idx+1,len(clips),stage)
                    if j==r['lo']:img.save(path.with_name(path.stem+f'-{idx}.jpg'),quality=88)
                    rgb=img.tobytes()
                    for _ in range(r['repeat']):writer.send(rgb);count+=1
            finally:scene.view.close()
            print('rendered',idx+1,count,round(time.time()-t))
    finally:writer.close()
    os.replace(p,path)
    return verify(path,clips,stage)
def verify(p,clips,stage):
    n=sum(q['frames'] for q in clips)
    frames=ff.read_frames(str(p),pix_fmt='rgb24');m=next(frames)
    assert 'yuv420p' in m['pix_fmt'] and 'h264' in m['codec'] and m['fps']==30 and abs(m['duration']-n/30)<.035,m
    contact=Image.new('RGB',(1440,270),'white');i=0
    for b in frames:
        if i in (0,n//2,n-1):
            img=Image.frombytes('RGB',m['size'],b);assert max(v[1]-v[0] for v in img.getextrema())>=100
            contact.paste(img.resize((480,270),Image.Resampling.LANCZOS),((0,n//2,n-1).index(i)*480,0))
        i+=1
    assert i==n
    contact.save(p.with_suffix('.jpg'),quality=94)
    data=dict(name=p.name,sha256=sha(p),clips=clips,stage=stage,frames=n,decoded=i,fps=30,duration=n/30,codec=m['codec'],pixel_format=m['pix_fmt'],verification='Linux server full decode, first/middle/end sheet',selection='common completed start minimizing absolute speed and terminal lateral deviation from per-condition medians, scaled by .09 m/s and 1 m. Earliest fall by time.')
    put(p.with_suffix('.json'),data)
    return data
def baseline():
    root=Path('R0_baseline');p=root/'trajectories'
    i=pick([(c,p) for c in C])
    clips=[segment(p,c,i,'第 56 段基线复现',15,6) for c in C]
    rows=[read(p/f'5-{i:02}.json') for i in range(24)]
    f=min((r for r in rows if r['fall']),key=lambda x:x['elapsed_s'])
    clips.append(segment(p,5,f['index'],'起步失败慢放',0,5,10,True))
    m=film(root/'videos/baseline.mp4',clips,'R0  基线复核')
    put(root/'videos/manifest.json',dict(videos=[m]))
if __name__=='__main__':baseline()
