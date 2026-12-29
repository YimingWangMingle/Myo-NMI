"""Offline paired A1 development replay on CPU with recorded muscle activations."""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1')
from film import *
from resources import lease,capacity
from cohort import clean_bank
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse
DIR=ROOT/'A1'
ROLE=os.environ.get('H','A')
BASE=DIR/'evaluation'/ROLE
class Replay:
    def __init__(self,group,i):
        row=group['rows'][i]
        p=BASE/group['job']/'90'/f'{i:02}.npz'
        assert sha(p)==row['trajectory']
        with np.load(p) as z:
            v={k:z[k] for k in ('points','qvel','qpos','act','time','on','hit','phys_index','command_N')}
            v['response']=z['physics'][np.maximum(v['phys_index']-1,0).astype(int)][:,:,[7,10,3,8]]
        v['response'][0]=0
        v['response_cmd']=np.vstack([np.zeros((1,2)),v['command_N'][:-1]])
        v['pos']=v['points'][:,0,:2]-v['points'][0,0,:2]
        x=v['pos'][:,0];k=np.maximum(np.arange(len(x))-HZ,0)
        v['speed']=(x-x[k])/np.maximum(1.e-8,v['time']-v['time'][k]);v['speed'][0]=v['qvel'][0,0]
        self.v=v;self.row=row
        e=self.e=environment(group['mode'],clean_bank());e.reset(i)
        m=e.m
        assert (m.nmesh,m.nu,m.ntendon)==(31,26,26)
        assert np.array_equal(e.d.qpos,v['qpos'][0]) and np.array_equal(e.d.act,v['act'][0])
        assert np.all(m.actuator_gaintype==mj.mjtGain.mjGAIN_MUSCLE)
        self.tend=m.actuator_trnid[:,0].copy()
        m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[227,237,241]
        tex=m.tex_data[m.tex_adr[1]:].reshape(-1,3);mask=tex[:,0].copy()
        tex[:]=[157,180,193];tex[mask>100]=[177,197,207];tex[mask>200]=[217,225,230]
        m.mat_reflectance[:]=0
        m.geom_rgba[m.geom_type==7]=[.96,.86,.69,1.]
        m.vis.headlight.ambient[:]=.44;m.vis.headlight.diffuse[:]=.43;m.vis.headlight.specular[:]=.15
        m.vis.quality.offsamples=2;m.tendon_width[:]=.008
        m.tendon_width[self.tend[[10,11,23,24]]]=.009
        self.view=mj.Renderer(m,height=760,width=435)
        cam=self.cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
        cam.azimuth=111.;cam.elevation=-6.;cam.distance=2.65
        self.opt=mj.MjvOption();self.opt.sitegroup[:]=0
    def skeleton(self,k):
        e=self.e;m=e.m;d=e.d;v=self.v
        d.qpos[:]=v['qpos'][k];d.qvel[:]=v['qvel'][k];d.act[:]=v['act'][k];d.time=v['time'][k]
        mj.mj_forward(m,d)
        for i,t in enumerate(self.tend):
            u=float(np.clip(d.act[i],0,1))
            m.tendon_rgba[t]=[.52+.47*u,.29-.23*u,.27-.24*u,1.]
        self.cam.lookat[:]=d.body('pelvis').xpos;self.cam.lookat[2]=.94
        self.view.update_scene(d,camera=self.cam,scene_option=self.opt)
        sc=self.view.scene
        for flag in ('mjRND_REFLECTION','mjRND_FOG','mjRND_SHADOW'):sc.flags[getattr(mj.mjtRndFlag,flag)]=0
        if e.suit:
            for mount in e.suit.mounts:
                g=mount.geometry(d)
                geo=sc.geoms[sc.ngeom];sc.ngeom+=1
                typ=mj.mjtGeom.mjGEOM_CAPSULE
                mj.mjv_initGeom(geo,typ,np.array([.008,.05,0]),g['A_m'],np.eye(3).ravel(),np.array([0.,.92,.84,1.],np.float32))
                mj.mjv_connector(geo,typ,.008,g['A_m'],g['B_m'])
        return Image.fromarray(self.view.render())
def choose(job,kind):
    if '/' in job or not job.endswith(('-bare','-mass','-passive')):raise ValueError(job)
    mode=job.split('-')[-1]
    names=['baseline-'+mode+'-0.9',job]
    groups=[]
    for key in names:
        folder=BASE/key;g=read(folder/'gate.json')
        assert g['n']==24 and g['mode']==mode and g['protocol']==sha(HERE/'protocol.yaml') and g['input_speed']==.9
        g['rows']=[read(folder/'90'/f'{i:02}.json') for i in range(24)]
        assert all(t['policy']==g['weights'] and t['index']==i for i,t in enumerate(g['rows']))
        groups.append(g)
    for a,b in zip(*(r['rows'] for r in groups)):assert a['init_hash']==b['init_hash']
    ids=range(24);common=[i for i in ids if all(g['rows'][i]['nsub']==108000 for g in groups)]
    if kind=='failure':
        fail=[i for i in ids if groups[1]['rows'][i]['fall']]
        if not fail:raise ValueError('no recorded fall')
        i=min(fail,key=lambda j:groups[1]['rows'][j]['elapsed_s'])
    elif common:
        dr={i:np.median([abs(g['rows'][i]['lateral_m']) for g in groups]) for i in common}
        middle=np.median(list(dr.values()))
        i=min(common,key=lambda j:abs(dr[j]-middle))
    else:i=max(ids,key=lambda j:min(g['rows'][j]['nsub'] for g in groups))
    available=min(r['rows'][i]['elapsed_s'] for r in groups)
    factor=.25 if kind=='failure' else 1.
    seconds=min(90 if kind=='full90' else (available if kind=='failure' else 36),available)
    n=int(round(seconds*FPS/factor))
    return dict(kind=kind,index=i,common=len(common),groups=groups,playback=factor,frames=n,seconds=seconds)
def init(cfg,folder):
    global scenes,info,output
    info=cfg;output=folder
    scenes=[Replay(g,cfg['index']) for g in cfg['groups']]
def frame(n):
    img=Image.new('RGB',(1920,1080),'#E9EFF2');p=ImageDraw.Draw(img)
    p.rectangle((0,0,1920,108),fill=NAVY)
    t=n*info['playback']/FPS
    if n==info['frames']-1 and info['kind']=='failure':t=info['seconds']
    txt(p,42,16,'MYO-NMI      /      A1   DEVELOPMENT      /      26 MUSCLE ACTUATORS',20,'#89DFCE',True)
    g=info['groups'][-1]
    txt(p,42,51,NAMES[g['mode']]+'    /    same moving start '+f"{info['index']:02}"+'    /    target 0.90 m/s',34,'white',True)
    txt(p,1870,42,f"{t:05.2f} s     /     {info['playback']:g}x",34,'white',True,'rt')
    for j,s in enumerate(scenes):
        r=s.row;v=s.v
        k=min(len(v['time'])-1,max(0,int(np.searchsorted(v['time'],t+1e-9,'right'))-1))
        x=28+946*j;u=x+473;group=info['groups'][j]
        p.rounded_rectangle((x,131,x+917,1030),radius=17,fill='white')
        label='H1    /    before training' if j==0 else 'PPO    /    '+g['job']
        txt(p,x+24,159,label,27,NAVY,True)
        result='FALL' if r['fall'] else ('STRICT PASS' if r['strict'] else 'STRICT FAIL')
        txt(p,x+892,160,result,22,TEAL if r['strict'] else RED,True,'rt')
        img.paste(s.skeleton(k),(x+18,222))
        plan(p,u,225,415,162,v,k)
        dx,dy=v['pos'][k]
        txt(p,u,417,'Speed (1 s)      Lateral       Forward',20,GRAY,True)
        for offset,val in zip([0,150,282],[f'{v["speed"][k]:.2f} m/s',f'{dy:+.2f} m',f'{dx:.1f} m']):txt(p,u+offset,453,val,25,NAVY,True)
        line(p,[(u,509),(u+410,509)],PALE,2)
        txt(p,u,536,'Simulated activation',21,NAVY,True)
        txt(p,u+256,536,'R            L',21,GRAY,True)
        for name,idx,y in [('Gastrocnemius',10,583),('Soleus',11,625),('Tibialis anterior',12,667)]:
            txt(p,u,y,name,21,GRAY)
            for offset,side in [(235,0),(336,1)]:txt(p,u+offset,y,f'{v["act"][k,idx+13*side]:.2f}',23,COL[side],True)
        line(p,[(u,710),(u+410,710)],PALE,2)
        txt(p,u,733,'Cmd / actual       Stroke          Torque',19,GRAY,True)
        progress(p,u,773,414,v,k,False)
        txt(p,u,898,'Strict across 24 starts',21,GRAY,True)
        txt(p,u+406,898,f"{group['strict']} / 24",22,NAVY,True,'rt')
        txt(p,u,946,'Ankle limit exceeded',21,GRAY,True)
        txt(p,u+406,946,f"{group['hard']} / 24",22,RED if group['hard'] else TEAL,True,'rt')
    txt(p,38,1049,'Recorded simulation     /     independent continuous trials     /     red paths indicate simulated muscle activation     /     no measured EMG',18,GRAY,True)
    return img
def part(ids):
    lease(200)
    path=output/f'part-{ids[0]:04d}.mp4'
    if path.exists():verify(path,len(ids));return path.name
    temp=path.with_suffix('.tmp.mp4')
    cmd=[ffmpeg(),'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','1','-pix_fmt','yuv420p',str(temp)]
    job=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for idx in ids:job.stdin.write(frame(idx).tobytes())
    job.stdin.close()
    if job.wait():raise RuntimeError('encode')
    verify(temp,len(ids));os.replace(temp,path)
    return path.name
def main():
    ar=argparse.ArgumentParser()
    ar.add_argument('job');ar.add_argument('kind',choices=['meeting','full90','failure'])
    ar.add_argument('--preview',action='store_true');ar.add_argument('--workers',type=int,default=2)
    args=ar.parse_args()
    lease(400);field();preflight()
    cfg=choose(args.job,args.kind);i=cfg['index'];n=cfg['frames']
    folder=DIR/'replay'/args.job/args.kind
    folder.mkdir(parents=True,exist_ok=True)
    actors=[dict(job=g['job'],policy=g['weights'],trajectory=g['rows'][i]['trajectory'],
                 start_hash=g['rows'][i]['init_hash'],strict=g['rows'][i]['strict'],elapsed_s=g['rows'][i]['elapsed_s'],
                 episode=g['rows'][i]['index'],seed='frozen H1' if k==0 else read(DIR/'configs/training.json')['seed'])
                 for k,g in enumerate(cfg['groups'])]
    meta=dict(version=P['version'],index=i,conditions=actors,kind=args.kind,common=cfg['common'],playback=cfg['playback'],
         source_s=[0,cfg['seconds']],frames=n,renderer=sha(__file__),projection=sha(HERE/'film.py'),status='A1 diagnostic only')
    with lock(folder/'render.lock'):
        record=folder/'configuration.json'
        if record.exists():assert read(record)==meta
        put(record,meta)
        if args.preview:
            init(cfg,folder);ix=min(300,n-1)
            image=frame(ix);image.save(folder/'preview.png')
            put(folder/'preview.json',dict(**meta,frame=ix,sha256=sha(folder/'preview.png')))
            for v in scenes:v.view.close()
            return
        with ProcessPoolExecutor(min(capacity()['workers'],args.workers),mp_context=get_context('spawn'),initializer=init,initargs=(cfg,folder)) as pool:
            files=list(pool.map(part,[list(range(a,min(n,a+60))) for a in range(0,n,60)]))
        put(folder/'parts.txt',''.join("file '"+s+"'\n" for s in files))
        movie=folder/'comparison.mp4'
        subprocess.run([ffmpeg(),'-loglevel','error','-nostdin','-y','-f','concat','-safe','1','-i',str(folder/'parts.txt'),'-c','copy','-movflags','+faststart',str(movie)],check=True)
        rec=verify(movie,n)
        put(folder/'comparison.json',dict(**meta,**rec))
        print(args.kind,i,rec)
if __name__=='__main__':main()
