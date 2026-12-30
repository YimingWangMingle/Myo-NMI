"""Mac H.264 validation. Hash every fragment and decode every frame, keep original pixel format."""
from analyze import *
import subprocess,re,shutil,tempfile
from concurrent.futures import ThreadPoolExecutor
V=ROOT/'videos';V.mkdir(exist_ok=True)
def ffmpeg():
    if shutil.which('ffmpeg'):return shutil.which('ffmpeg')
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
def check(file,frames,previews=True):
    # Framehash forces decoding and catches timeline gaps.
    p=subprocess.run([ffmpeg(),'-nostdin','-v','info','-xerror','-i',str(file),'-map','0:v:0','-fps_mode','passthrough','-f','framehash','-'],capture_output=True,text=True,check=True)
    info=next(x for x in p.stderr.splitlines() if 'Video: h264' in x)
    assert all(x in info for x in ('yuv420p','1600x900','30 fps')),info
    rows=[r for r in p.stdout.splitlines() if not r.startswith('#')]
    assert len(rows)==frames and '#tb 0: 1/30' in p.stdout
    assert all(int(line.split(',')[2])==i and int(line.split(',')[3])==1 for i,line in enumerate(rows))
    put(V/(file.stem+'.framehash'),p.stdout)
    if previews:
        vf=f'select=eq(n\\,0)+eq(n\\,{frames//2})+eq(n\\,{frames-1}),scale=600:-2,tile=1x3'
        subprocess.run([ffmpeg(),'-nostdin','-v','error','-y','-i',str(file),'-vf',vf,'-frames:v','1',str(V/(file.stem+'-checks.png'))],check=True)
    return dict(filename=file.name,frames=frames,seconds=frames/30,codec='h264',pixel_format='yuv420p',fps=30,width=1600,height=900,decoded=len(rows),sha256=sha(file),
       framehash=sha(V/(file.stem+'.framehash')),examine=[0,frames//2,frames-1])
def combine():
    plan=read('logs/render-plan.json');tasks=read('work/frames.json')
    parts=defaultdict(list);clips={c['id']:c for c in plan['clips']}
    pinned={}
    for h in 'AB':
        for c,lo,hi in tasks[h]:
            p=orig(h)/'video_jobs/parts'/('%s-%05d.mp4'%(c['id'],lo));s=read(p.with_suffix('.json'))
            assert sha(p)==s['sha'] and s['spec']==c and s['start']==lo and s['end']==hi and s['render']==sha('src/movie.py')
            parts[c['id']].append((lo,hi,p))
    for k in plan['sources']:
        p=ROOT/'snapshots'/(k+'.npz');m=read(p.with_suffix('.json'))
        assert m['snapshot']==sha(p) and m['archive']==plan['sources'][k]['sha']
        pinned[k]=m
    def movie(code):
        frames=0;windows=[];seq=[]
        for cid in plan['files'][code]:
            z=clips[cid];sz=0
            for lo,hi,p in sorted(parts[cid]):
                assert lo==sz and hi>lo
                seq.append("file '"+str(p)+"'\n");sz=hi
            assert sz==z['count']
            ids=['%02d-%02d'%(c,z['index']) for c in z['codes']]
            assert all(z['start']+sz/z['repeat']<=pinned[k]['frames'] for k in ids)
            windows.append(dict(id=cid,sources=ids,output_frames=[frames,frames+sz],start_s=z['start']/30,end_exclusive_s=(z['start']+sz/z['repeat'])/30,
                  playback=1/z['repeat'],views=z['views'],label=z['tag']))
            frames+=sz
        assert (code!='meeting' or 900<=frames<=1350) and (code!='v14-full90' or frames==2700 and len(windows)==1)
        p=ROOT/'logs'/(code+'-parts.txt');put(p,''.join(seq))
        out=V/(code+'.mp4')
        subprocess.run([ffmpeg(),'-nostdin','-v','error','-y','-f','concat','-safe','0','-i',str(p),'-c','copy','-movflags','+faststart',str(out)],check=True)
        return dict(**check(out,frames),windows=windows)
    with ThreadPoolExecutor(3) as pool:videos=list(pool.map(movie,plan['files']))
    put(V/'manifest.json',dict(sources=pinned,selection=plan['selection'],time='[start, end), seconds; 40 physics steps/frame; failure repeats original saved frames, no interpolation',
        speed='pelvis x displacement over trailing 1 second or available prefix, initial speed from generalized velocity',
        model='identical registered geometry; payload mass/inertia and human XML matched before rendering. Only logged forces, deformations, qpos/qvel/act.',
        protocol=PH,frame_source=sha('src/movie.py'),vendor=read('inputs/versions.json'),actor=sha(T/'latest.npz'),clips=videos))
    print([(v['filename'],v['seconds'],v['decoded']) for v in videos])
if __name__=='__main__':combine()
