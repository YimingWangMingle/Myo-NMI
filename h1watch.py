"""Minimal fault and progress monitor. Never erase a failed checkpoint."""
import sys,os,time,hashlib,shutil
from pathlib import Path
from p0r_auto import dump,get,iso
R=Path(os.environ['RUN'])
def failure():
    last=(R.parent/'logs/train.log').read_text().splitlines()[-1][:190]
    code=hashlib.sha256(last.encode()).hexdigest()
    q=get(R/'fault.json',{})
    n=q.get('count',0)+1 if code==q.get('code') and int(sys.argv[2])-q.get('start',0)<1800 else 1
    info=dict(code=code,start=int(sys.argv[2]),at=iso(),count=n,message=last)
    dump(R/'fault.json',info)
    if n>=2:
        dump(R/'controls/HOLD',info)
        raise SystemExit(7)
def status():
    s=get(R/'status.json',{})
    print(os.environ['H'],s.get('at'),s.get('stage'),'added',s.get('added'),'evaluated',s.get('assessed'),
        'current',s.get('current',{}).get('passed'),'best',s.get('best',{}).get('score',{}).get('passed'),
        'completed',s.get('current',{}).get('completed'),'review',get(R/'review.json',{}).get('node'))
if __name__=='__main__':{'failure':failure,'status':status}[sys.argv[1]]()
