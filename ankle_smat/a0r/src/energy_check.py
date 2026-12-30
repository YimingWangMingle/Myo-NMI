"""Passive balance by cycle, including the energy already present at the first sample."""
from analyze import *
def reconcile():
    dy=receipts('dynamic');conv=receipts('converge');rows=[];summary=[]
    for v,k in itertools.product(('11','14'),('A0','A56')):
        _,f,_=dy['dynamic-'+v+'-'+k+'-zero']
        with np.load(f) as a:y=a['data'];phase=a['phase']
        assert np.max(abs(y[:,:,N['motor_J']]))<1e-10
        for u in (1,2,4):
            if u==1:energy=y[:,:,[N['bone_J'],N['boundary_J'],N['delta_storage_J'],N['loss_J']]].transpose(1,0,2)
            else:
                with np.load(conv[f'converge-{v}-{k}-{u:02}'][1]) as a:energy=a['energy']
            for side,s in enumerate(SIDE):
                z=energy[side];ph=phase[:,side];group=[]
                for i in np.flatnonzero(ph==0):
                    end=i+1
                    while end<len(ph) and ph[end]>0:end+=1
                    b,d,du,l=z[i:end].sum(axis=0)
                    e0=y[i,side,N['initial_U_J']]
                    row=dict(version=v,path=k,side=s,start=i,end=end,hz=u*1200,applied_J=b,boundary_J=d,start_U_J=e0,
                       delta_U_J=du,loss_J=l,ideal_closure_J=d+du+l,excess_after_storage_J=b+du,finite_step_J=b-d)
                    rows.append(row);group.append(row)
                summary.append(dict(v=v,path=k,side=s,hz=u*1200,cycles=len(group),
                   count_apparent_gain=sum(r['excess_after_storage_J']>1e-7 for r in group),peak_apparent_J=max(0.,max(r['excess_after_storage_J'] for r in group)),
                   max_exact_error_J=max(abs(r['ideal_closure_J']) for r in group),summed_abs_step_J=sum(abs(r['finite_step_J']) for r in group)))
    table(E/'passive_cycles.csv',rows);table(E/'passive_balance.csv',summary);put(E/'passive_balance.json',summary)
    print('cycle exact closure',max(r['max_exact_error_J'] for r in summary),'v14 unexplained beyond storage',sum(r['count_apparent_gain'] for r in summary if r['v']=='14'))
    return summary
if __name__=='__main__':reconcile()
