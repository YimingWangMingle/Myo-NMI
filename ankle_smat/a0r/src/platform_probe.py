"""Auxiliary offline inference from stored observations. Does not advance a simulator."""
from analyze import *
import platform
def record(v):
    _,demo,_=load(v)
    baseline=receipts('closed')
    data=[]
    for i in range(24):
        ident='closed-11-01-%02d'%i
        if ident not in baseline:continue
        r,f,_=baseline[ident]
        with np.load(f) as y:
            actions=np.stack([demo.actor(W,x) for x in y['obs'][:-1]])
            err=np.abs(actions-y['action'][:-1])
            data.append(dict(index=i,server=r['host'],client=platform.machine(),frames=len(err),first_error=err[0].max(),
               overall_max=err.max(),beyond_1e6=int(np.count_nonzero(err.max(axis=1)>1e-6)),host_actions=arr(actions)))
    put(E/f'mac-observation-{v}.json',data)
    print('Mac',v,len(data),max([x['overall_max'] for x in data] or [0.]))
if __name__=='__main__':record(sys.argv[1])
