"""One continuous 30–60 second simulation excerpt, with full outcome labels."""
from c2film import D,put,encode,BG,FG,get,dump,sha,Image
import sys,os,subprocess as sp

def outcome(r):
    if r['fall']:return 'FALL %.2fs'%r['seconds']
    if r['passed']:return 'PASS'
    if abs(r['dy'])>1:return 'DRIFT %+.3fm'%r['dy']
    return 'OUT OF LIMITS'

def frames(src,n):
    groups=get(D/'c1-dev/summary.json')
    assert [r['mode'] for r in groups]==['revised','fixed','fatnom','fatpass']
    banner='    /    '.join(name+' '+outcome(r) for name,r in zip(['True','Fixed','Nominal','Passive'],groups))
    from PIL import ImageDraw
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(src),
         '-vf','trim=start_frame=750:end_frame=1500,setpts=PTS-STARTPTS','-f','rawvideo','-pix_fmt','rgb24','-']
    with sp.Popen(cmd,stdout=sp.PIPE) as proc:
        for j in range(n):
            b=proc.stdout.read(1280*720*3)
            im=Image.frombytes('RGB',(1280,720),b)
            d=ImageDraw.Draw(im)
            d.rectangle((0,680,1279,720),fill=BG)
            title='30–60 s excerpt     |     Full outcomes     '+banner
            put(d,16,690,title,16,FG,True)
            yield im
        assert proc.stdout.read(1)==b'' and proc.wait()==0

def run():
    src=D/'c1-reference.mp4'
    verified=get(D/'reference-verified.json')
    assert verified['sha256']==sha(src) and int(verified['stream']['nb_frames'])>=1500
    check=encode(D/'c1-meeting-30s.mp4',frames(src,750),750)
    check.update(source=verified['sha256'],first_frame=750,last_frame=1499)
    dump(D/'excerpt-verified.json',check);print(check)
if __name__=='__main__':
    with open(os.devnull,'rb') as f:os.dup2(f.fileno(),0)
    run()
