"""Summarize paired trajectories and validate actuator load identification."""
import json
from pathlib import Path
from p0 import *
import sys


def main():
    root=Path(sys.argv[1])
    a=np.genfromtxt(root/'B/pre/transfer.csv',delimiter=',',names=True)
    data={}
    for s,side in enumerate('RL'):
        key=(a['axis']==s)&(a['k']==50)
        pos,neg,zero=(a[key&(a['sign']==v)] for v in (1,-1,0))
        assert len(zero)==6 and np.all(pos['index']==neg['index'])
        data[side]={}
        for name in ['motor_'+side,'R_projected','L_projected','R_other_constraints','L_other_constraints']:
            data[side][name]=[float(np.mean(x[name]-zero[name])) for x in (pos,neg)]
    u=json.loads((root/'A/feature090/summary.json').read_text())
    data['feature090']=dict(completed=sum(x['completed'] for x in u),passed=sum(x['passed'] for x in u),
                            drift=np.mean([abs(x['dy']) for x in u if x['completed']]))
    data['precheck']={}
    for h in 'AB':
        for job in ['human1','human2','nominal1','nominal2','context1','context2']:
            f=root/h/job/'training.jsonl'
            if not f.exists():continue
            rows=[json.loads(l) for l in f.read_text().splitlines()]
            data['precheck'][f'{h}/{job}']=dict(step=rows[-1]['step'],updates=len(rows),sps=rows[-1]['sps'],
                means=np.mean([r['terms'] for r in rows],0).tolist())
    write(root/'mechanics.json',data)
    print(data['R'],data['L'])


if __name__=='__main__':main()

