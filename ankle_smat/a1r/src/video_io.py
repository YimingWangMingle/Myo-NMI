"""Single-pass server encoder and separate full decoder using system FFmpeg."""
from host_gate import require_worker
require_worker()
import subprocess,json
from fractions import Fraction
from pathlib import Path
def write_frames(path,size,fps,codec,quality,pix_fmt_out,macro_block_size,output_params):
    require_worker()
    w,h=size
    assert (w,h)==(1600,900) and fps==30 and codec=='libx264' and pix_fmt_out=='yuv420p'
    cmd=['/usr/bin/ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-threads','1','-filter_threads','1',
        '-f','rawvideo','-vcodec','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','30','-i','pipe:0',
        '-an','-c:v',codec,'-pix_fmt',pix_fmt_out,*output_params,path]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        try:
            while True:
                frame=yield
                assert len(frame)==w*h*3
                p.stdin.write(frame)
        finally:
            p.stdin.close()
            if p.wait():raise RuntimeError('encoding failed')
def read_frames(path,pix_fmt):
    require_worker()
    assert pix_fmt=='rgb24' and Path(path).is_file()
    x=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',path]))['streams']
    assert len(x)==1
    v=x[0];w,h=v['width'],v['height']
    assert (w,h)==(1600,900) and Fraction(v['avg_frame_rate'])==Fraction(v['r_frame_rate'])==30
    yield dict(size=(w,h),duration=float(v['duration']),codec=v['codec_name'],pix_fmt=v['pix_fmt'],fps=30)
    with subprocess.Popen(['/usr/bin/ffmpeg','-v','error','-nostdin','-xerror','-threads','1','-filter_threads','1','-i',path,
        '-map','0:v:0','-an','-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'],stdout=subprocess.PIPE) as p:
        while True:
            x=p.stdout.read(w*h*3)
            if not x:break
            if len(x)!=w*h*3:raise IOError('short frame')
            yield x
        if p.wait():raise RuntimeError('decode failed')
