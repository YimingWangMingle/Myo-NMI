"""Offline MuJoCo mesh and muscle-path view. No controller or forward integration."""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1')
from film import *
from resources import lease,capacity
import multiprocessing as mp
OUT=A0/'anatomy'
I=int(os.environ.get("ANKLE_DEMO_INDEX","9"))
source=paths('phase',I)
BLUEGREEN=(0.00,.94,.87,1.)
AMBER=(1.,.62,.03,1.)
DARK=(.02,.16,.23,1.)
def init():
    global e,m,d,views,v,tend,attachments,raw
    e=environment('phase',bank('wide'));e.reset(I);m=e.m;d=e.d
    views={}
    v=stream('phase',I)
    with np.load(source[1]) as z:
        v['act']=z['act'];v['qvel']=z['qvel']
        raw=z['physics'][::24].copy()
    assert (m.nmesh,m.nu,m.ntendon)==(31,26,26)
    tend=m.actuator_trnid[:,0].copy();assert len(set(tend))==26
    assert np.all(m.actuator_gaintype==mj.mjtGain.mjGAIN_MUSCLE)
    attachments=host()[0].exosuit.read_config()['installation_reference']['payload_per_side']
    m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[227,237,241]
    tex=m.tex_data[m.tex_adr[1]:].reshape(-1,3);mask=tex[:,0].copy()
    tex[:]=[153,178,192];tex[mask>100]=[165,186,200];tex[mask>200]=[201,214,223]
    m.geom('ground-plane').size[1]=30
    m.mat_reflectance[:]=0
    m.geom_rgba[m.geom_type==7]=[.96,.86,.69,1.]
    m.vis.headlight.ambient[:]=.43;m.vis.headlight.diffuse[:]=.43;m.vis.headlight.specular[:]=.15
    m.vis.quality.offsamples=2;m.vis.quality.shadowsize=256;m.tendon_width[:]=.007
    m.tendon_width[tend[[10,11,23,24]]]=.009
def add(scene,kind,pos,size,col,rot=None):
    if scene.ngeom>=scene.maxgeom:raise ValueError('scene full')
    g=scene.geoms[scene.ngeom];scene.ngeom+=1
    mj.mjv_initGeom(g,kind,np.asarray(size,float),np.asarray(pos,float),np.eye(3).ravel() if rot is None else rot,
                    np.asarray(col,np.float32))
    return g
def project(zoom,k):
    w,h=(898,460) if zoom else (810,894)
    if zoom not in views:views[zoom]=mj.Renderer(m,height=h,width=w)
    view=views[zoom]
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.azimuth=113. if zoom else 112.;cam.elevation=-8. if zoom else -6.
    cam.distance=.89 if zoom else 2.62
    if zoom:
        ank=d.xanchor[e.suit.mounts[0].ankle]
        cam.lookat[:]=ank+.29*(d.joint('knee_angle_r').xanchor-ank);cam.lookat[2]+=0.018
    else:
        cam.lookat[:]=d.body('pelvis').xpos;cam.lookat[2]=.925
    opt=mj.MjvOption();opt.sitegroup[:]=0
    view.update_scene(d,camera=cam,scene_option=opt)
    sc=view.scene
    for flag in ('mjRND_REFLECTION','mjRND_FOG','mjRND_SHADOW'):sc.flags[getattr(mj.mjtRndFlag,flag)]=0
    for j,t in enumerate(e.suit.mounts):
        g=t.geometry(d)
        f=raw[k,j,7];u=g['A_m']-g['direction']*min(f/t.kb*.001,.1)
        # This overlay uses the actual local attachments transformed by saved poses.
        for part in attachments:
            body=d.body('ankle_'+part['part']+'_'+t.side.lower())
            add(sc,mj.mjtGeom.mjGEOM_BOX,body.xpos,np.array(part['equivalent_box_mm'])/2000,
                (.015,.26,.32,1.) if j==0 else (.05,.16,.38,1.),body.xmat)
        for a,b,color,r in [(g['A_m'],u,AMBER,.009),(u,g['B_m'],BLUEGREEN,.0065)]:
            if np.linalg.norm(a-b)<1e-8:continue
            seg=add(sc,mj.mjtGeom.mjGEOM_CAPSULE,a,[r,.01,0],color)
            mj.mjv_connector(seg,mj.mjtGeom.mjGEOM_CAPSULE,r,a,b)
        for pt in [g['A_m'],g['B_m']]:add(sc,mj.mjtGeom.mjGEOM_SPHERE,pt,[.011,0,0],AMBER)
    return Image.fromarray(view.render())
def frame(n):
    t=12+n/60.;k=round(t*50)
    d.qpos[:]=v['qpos'][k];d.qvel[:]=v['qvel'][k];d.act[:]=v['act'][k];d.time=k/HZ
    mj.mj_forward(m,d)
    assert np.max(abs(raw[k,:,0]-d.qpos[e.suit.angles]))<1e-12
    for i,it in enumerate(tend):
        a=float(np.clip(d.act[i],0,1))
        m.tendon_rgba[it]=[.52+.47*a,.29-.23*a,.27-.24*a,1.]
    img=Image.new('RGB',(1920,1080),'#EDF3F6');p=ImageDraw.Draw(img)
    p.rectangle((0,0,1920,107),fill=NAVY)
    txt(p,45,17,'MYO-NMI      /      A0      +      26 MUSCLE ACTUATORS',20,'#87DFD0',True)
    txt(p,45,52,'Ankle exosuit     /     frozen H1',37,'white',True)
    txt(p,1870,34,f'{k/HZ:05.2f} s      |      0.5x',34,'white',True,'rt')
    p.rounded_rectangle((38,128,892,1042),radius=16,fill='white')
    p.rounded_rectangle((914,128,1882,1042),radius=16,fill='white')
    img.paste(project(False,k),(60,138));img.paste(project(True,k),(949,154))
    txt(p,86,164,'SMAT    /    3D',22,NAVY,True)
    txt(p,970,174,'Right ankle',24,NAVY,True)
    txt(p,953,645,'Simulated muscle activation',24,NAVY,True)
    txt(p,1842,648,'R      /      L',20,GRAY,True,'rt')
    for j,(name,idx) in enumerate([('Gastroc',10),('Soleus',11),('Tibialis ant.',12)]):
        y=699+40*j
        txt(p,953,y,name,21)
        for l,x in enumerate([1170,1530]):
            val=float(d.act[idx+13*l])
            line(p,[(x,y+9),(x+226,y+9)],PALE,15)
            line(p,[(x,y+9),(x+226*val,y+9)],RED if l==0 else BLUE,15)
            txt(p,x+245,y-2,f'{val:.2f}',22,GRAY,True)
    line(p,[(954,821),(1840,821)],PALE,2)
    txt(p,953,844,'Target / actual force         Stroke          Exo ankle torque',22,GRAY,True)
    for j,s in enumerate(SIDES):
        y=892+j*48
        txt(p,953,y,s,25,COL[j],True)
        txt(p,1013,y,f'{v["command_N"][k,j]:2.0f} / {raw[k,j,7]:5.1f} N',24,NAVY,True)
        txt(p,1375,y,f'{raw[k,j,10]:4.1f} mm',24,NAVY)
        txt(p,1600,y,f'{raw[k,j,3]:+.2f} Nm',24,NAVY)
    txt(p,953,998,f'0.90 m/s target    /    {v["speed"][k]:.2f} m/s    /    y {v["pos"][k,1]:+.2f} m    /    STRICT FAIL',20,RED,True)
    txt(p,72,1054,'Muscle paths in red     /     cable in cyan     /     mounts in gold     /     payload as equivalent boxes     /     simulated activation, no EMG',17,GRAY,True)
    return img
def part(ids):
    lease(180)
    dest=OUT/f'part-{ids[0]:04d}.mp4'
    if dest.exists():verify(dest,len(ids));return dest.name
    tmp=dest.with_suffix('.tmp.mp4')
    cmd=[ffmpeg(),'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-threads','1','-pix_fmt','yuv420p',str(tmp)]
    job=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for n in ids:job.stdin.write(frame(n).tobytes())
    job.stdin.close()
    if job.wait():raise RuntimeError('ffmpeg')
    verify(tmp,len(ids));os.replace(tmp,dest);return dest.name
def main():
    OUT.mkdir(parents=True,exist_ok=True);lease(120);field()
    if len(sys.argv)>1 and sys.argv[1]=='preview':
        init()
        frame(20).save(OUT/'preview.png');print('preview ok');return
    # Chunks are strictly consecutive samples of one record, never restarts or montage.
    parts=[list(range(start,start+60)) for start in range(0,1080,60)]
    with mp.get_context('spawn').Pool(capacity()['workers'],initializer=init) as pool:
        files=pool.map(part,parts)
    put(OUT/'files.txt',''.join("file '"+s+"'\n" for s in files))
    video=OUT/'muscles.mp4'
    subprocess.run([ffmpeg(),'-loglevel','error','-nostdin','-y','-f','concat','-safe','1','-i',str(OUT/'files.txt'),'-c','copy','-movflags','+faststart',str(video)],check=True)
    digest=verify(video,1080)
    put(OUT/'muscles.json',dict(**digest,source=sha(source[1]),index=I,checkpoint=sha(A0/'checkpoints/human.npz'),source_s=[12,30],
        renderer=sha(__file__),version=P['version'],seed='deterministic frozen H1',playback=.5,simulation_only=True))
    print(digest)
if __name__=='__main__':main()
