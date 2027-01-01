"""One complete optimization panel on Mac with ordinary training resets only. Not a PPO unit."""
from host_gate import require_worker
require_worker()
from consistent_study import *
import consistent_run as service
def pilot(tag):
    assert require_worker() in ('A','B')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    v=read('queue/stride.json')
    service.setup_consistent()
    w=weights(path);seed=24585
    c=make_plan(path,v,0,seed);validate_field(c)
    f=Path('logs','panel-'+tag);f.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed);build=c['normal'][:-20];validate=c['normal'][-10:]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        beta,M,fit,sub,ticks=fit_setup(pool,build[:12],w,c,f)
        top=np.zeros(WIDTH)
        state=dict(top=top,momentum=top,direction=top,scale=c['scale'])
        ids=choose_panel(rng,build,set())
        first,n,u=gather(pool,f,'panel-000',beta,w,np.array([top,top]),ids,328)
        sub+=n;ticks+=u
        center=first[0];stats=[]
        for it in range(6):
            z=probes(rng,state,it,c,M)
            batches,n,u=gather(pool,f,f'epoch-{it:03}',beta,w,z,ids,328)
            sub+=n;ticks+=u
            state,diag=advance_field(state,it,z,batches,center,c)
            if diag['accepted']:center=batches[diag['idx']]
            assert diag['winner']<=diag['first'] and abs(rank_panel(center,c)-diag['winner'])<1.e-9
            print(tag,it,diag['pairs'],diag['accepted'],round(diag['first'],3),round(diag['winner'],3),flush=True)
            stats.append(diag)
        proof,n,u=gather(pool,f,'validation',beta,w,np.array([top,state['top']]),validate,720)
        sub+=n;ticks+=u
    report=[grade_test(rows,c) for rows in proof]
    put(f/'pilot.json',dict(platform=require_worker(),split='train',scope='A1-R',case=tag,source=sha('src/field_preview.py'),spec=c,panel=ids,
         test=validate,physical=sub,control=ticks,steps=stats,fit=fit,result=report,weight=state['top'],ppo=False))
    print('paired',[(e['safe'],e['hard'],round(e['loss'],3)) for e in report])
if __name__=='__main__':
    for tag in sys.argv[1:]:pilot(tag)
