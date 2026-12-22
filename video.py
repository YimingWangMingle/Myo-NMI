"""Render only recorded states. Extract the fixed 35–65 second segment."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import subprocess as sp
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from walker import Walker, mj, STATE
from evaluate import digest

W,H,FPS = 1280,720,25
SPLIT = 868
FG,SUB,ACCENT,GOLD,BG = '#eef4f8','#abc0d0','#62e0cd','#ffc16c','#101f31'


@lru_cache
def font(size,style=''):
    return ImageFont.truetype('DejaVuSans'+style+'.ttf',size)


def palette(m):
    # Display-only changes on a separate playback model.
    m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:] = [224,234,241]
    floor = m.tex_data[m.tex_adr[1]:].reshape(-1,3)
    mask = floor[:,0].copy()
    floor[:] = [133,155,174]
    floor[mask>100] = [165,184,199]
    floor[mask>200] = [210,224,234]
    # The infinite collision plane's finite display mesh is narrower than
    # the heightfield. Match its display width on the playback model only.
    m.geom('ground-plane').size[1] = m.geom('terrain').size[1]
    m.mat_reflectance[:] = .03
    for i in range(m.ngeom):
        name = m.geom(i).name
        if 'Hippo' in name:
            m.geom_rgba[i] = [.02,.51,.6,1.] if ('thigh' in name or 'shell' in name) else [.07,.17,.28,1.]
    m.vis.headlight.ambient[:] = .26
    m.vis.headlight.diffuse[:] = .45
    m.vis.quality.offsamples = 4


def camera():
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth,cam.elevation,cam.distance = 105,-7,2.86
    return cam


def frame(image,t,total,x,speed,mean,row,flags,lateral):
    canvas = Image.new('RGB',(W,H),BG)
    canvas.paste(Image.fromarray(image),(0,0))
    d = ImageDraw.Draw(canvas)
    left,right = SPLIT+28,W-28
    def text(x,y,label,size,color=FG,style='',anchor='la'):
        d.text((x,y),label,font=font(size,style),fill=color,anchor=anchor)
    def line(y):
        d.line((left,y,right,y),fill='#34495d',width=1)
    def pair(y,label,value,color=FG):
        text(left,y,label,17,SUB)
        text(right,y,value,17,color,'Mono','ra')
    def title(y,s):
        text(left,y,s,15,ACCENT,'-Bold')
    d.rectangle((0,0,SPLIT-1,61),fill=BG)
    text(25,16,'Myo-NMI',23,FG,'-Bold')
    text(166,19,'M4r-V2   /   Context PPO   +   Hippo',18,SUB)
    text(SPLIT-24,19,'SIMULATION   1×',16,ACCENT,'-Bold','ra')
    text(25,81,'26-muscle human  ·  moving start',17,'#193850','-Bold')
    text(25,106,'Scripted muscle capacity',16,'#34556a')
    text(25,133,f'Lateral displacement   {lateral:+.2f} m',16,'#34556a')
    title(23,'INSTANTANEOUS SPEED')
    text(left,46,f'{speed:.2f}',42,FG,'Mono-Bold')
    text(left+145,68,'m/s',19,SUB)
    text(right,50,'TARGET',14,SUB,'-Bold','ra')
    text(right,70,'0.90 m/s',18,ACCENT,'Mono','ra')
    pair(104,'Mean speed',f'{mean:.3f} m/s' if t>0 else '—')
    pair(131,'Distance',f'{x:.2f} m')
    line(166)
    phase = 'Normal' if t<20 else 'Decline' if t<50 else 'Hold' if t<60 else 'Partial recovery'
    title(184,'CAPACITY    L / R')
    text(right,183,phase,16,GOLD,'-Bold','ra')
    pair(215,'Actual',f"{row['rho_l']:.4f}  /  {row['rho_r']:.4f}")
    pair(243,'Policy input',f"{row['obs_l']:.4f}  /  {row['obs_r']:.4f}")
    line(282)
    title(301,'MOTOR TORQUE    R / L')
    for k,(key,label) in enumerate([('motor_r','R'),('motor_l','L')]):
        torque = row[key]
        y = 339+42*k
        text(left,y-11,label,17,SUB,'-Bold')
        d.rectangle((left+30,y-3,left+212,y+4),fill='#34495d')
        z = left+121
        d.line((z,y,z+round(torque*22),y),fill=ACCENT if torque>=0 else GOLD,width=8)
        d.line((z,y-9,z,y+9),fill=FG,width=1)
        text(right,y-11,f'{torque:+.2f} Nm',18,FG,'Mono','ra')
    line(414)
    title(433,'PHYSICS  /  PROTECTION')
    pair(466,'Activation  Σa²',f"{row['activation_sq']:.3f}")
    pair(498,'Peak strap gap',f"{row['gap_max_mm']:.1f} mm",
         GOLD if row['gap_max_mm']>50 else FG)
    reasons = [s for i,s in [(1,'Clip'),(2,'Ramp'),(4,'Limit'),(8,'Slew')] if flags&i]
    pair(530,'Guard',' + '.join(reasons) if reasons else 'Clear',ACCENT if not reasons else GOLD)
    pair(562,'Foot contact',('R ' if row['foot_r'] else '')+('L' if row['foot_l'] else '') or '—')
    line(601)
    text(left,619,'SIMULATION TIME',14,SUB,'-Bold')
    text(right,614,f'{t:05.2f} / {total:.0f} s',21,FG,'Mono-Bold','ra')
    d.line((left,667,right,667),fill='#34495d',width=6)
    d.line((left,667,left+int((right-left)*t/total),667),fill=ACCENT,width=6)
    for k in [0,20,50,60,90]:
        z = left+int((right-left)*k/90)
        d.line((z,660,z,674),fill=FG,width=1)
        text(z,680,str(k),13,SUB,'Mono','ma')
    return canvas


def verify(path,count):
    meta = json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames,duration,width,height,avg_frame_rate:frame=best_effort_timestamp_time',
        '-of','json',str(path)]))
    stream = meta['streams'][0]
    assert int(stream['nb_frames'])==count and float(stream['duration'])==count/FPS
    pts = [float(x['best_effort_timestamp_time']) for x in meta['frames']]
    np.testing.assert_allclose(pts,np.arange(count)/FPS,atol=1.e-6,rtol=0)
    sp.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    return dict(stream=stream,sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    opt = parser.parse_args()
    run = opt.run
    metrics = json.loads((run/'metrics.json').read_text())
    assert metrics['pass'] and metrics['physics_steps']==108000
    assert metrics['trace_sha256']==digest(run/'trace.npz')
    assert metrics['csv_sha256']==digest(run/'rollout.csv')
    with np.load(run/'trace.npz',allow_pickle=False) as z:
        states,flags = z['state'],z['protection']
    assert len(states)==4501
    with (run/'rollout.csv').open() as f:
        rows = [{k:float(v) for k,v in r.items() if k!='episode_id'} for r in csv.DictReader(f)]
    w = Walker()
    palette(w.m)
    cam = camera()
    movie = run/'M4r-V2-90s.mp4'
    clip = run/'M4r-V2-meeting-30s.mp4'
    encode = ['-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',
              '-threads','4','-movflags','+faststart']
    if not movie.exists():
        tmp = run/'rendering.mp4'
        with mj.Renderer(w.m,height=H,width=SPLIT) as renderer, sp.Popen(
                ['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
                 '-r',str(FPS),'-i','-',*encode,'-g','25','-bf','0','-keyint_min','25','-sc_threshold','0',str(tmp)],stdin=sp.PIPE) as video:
            for k in range(0,4500,2):
                r = rows[k]
                mj.mj_setState(w.m,w.d,states[k],STATE)
                w.scale.set((r['rho_l'],r['rho_r']))
                mj.mj_forward(w.m,w.d)
                if k==0:
                    t0 = w.d.time
                    y0 = w.d.body('pelvis').xpos[1]
                assert abs(w.d.time-t0-k/50)<1e-6
                assert abs(w.d.qpos[w.x]-r['x_start'])<1e-7
                cam.lookat[:] = w.d.body('pelvis').xpos
                cam.lookat[0] += .1
                cam.lookat[2] = .92
                renderer.update_scene(w.d,camera=cam)
                distance = r['x_start']-rows[0]['x_start']
                image = frame(renderer.render(),k/50,90,distance,w.d.qvel[w.dx],
                              distance*50/max(k,1),r,int(flags[k]),w.d.body('pelvis').xpos[1]-y0)
                if k in (0,1800,2600,4200):
                    image.save(run/f'preview-{k}.jpg',quality=92)
                video.stdin.write(image.tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError('video encoder failed')
        verify(tmp,2250)
        tmp.replace(movie)
    # Fixed contiguous excerpt spans decreasing, minimum and recovering strength.
    sp.run(['ffmpeg','-v','error','-y','-ss','35','-i',str(movie),'-t','30',
            '-map','0:v:0','-c','copy',str(clip)],check=True)
    def frame_hashes(path):
        raw = sp.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-f','framemd5','-'])
        return [r.split(b',')[-1].strip() for r in raw.splitlines() if not r.startswith(b'#')]
    assert frame_hashes(movie)[875:1625]==frame_hashes(clip)
    manifest = dict(excerpt_decoded_frames_match=True,source=metrics['trace_sha256'],full=verify(movie,2250),excerpt=verify(clip,750),
                    source_intervals=[0,4500,2],excerpt_intervals=[1750,3250,2],fps=FPS)
    (run/'video.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
