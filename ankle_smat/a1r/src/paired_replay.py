"""Re-score saved proposals on the old search path. No new simulation, PPO or development starts."""
from host_gate import require_worker
require_worker()
import paired_direction as direction
from paired_direction import P,bank,arr,sha,read,put,np,os,Path,valid,jsonstr,hashlib
from provenance import evidence_digest
def evidence():
    require_worker('B')
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and valid()==sha('inputs.lock.json')
    root=Path('servers/A/logs/joint-motion-cycle-B-00067')
    frozen=read(root/'summary.json')
    assert frozen['split']=='train' and not frozen['ppo'] and frozen['settings']['actor']=='cycle-B-00067'
    src=frozen['source'];assert src==evidence_digest('src/joint_response.py',src,'joint')
    c=frozen['settings'];assert c['split']=='train' and c['mode']=='bare' and c['window']==8
    assert c['normal']==read('queue/stride.json')['normal']
    assert len(frozen['panels'])==8 and len(frozen['history'])==64
    assert c['parent']==sha(Path('servers/B/output/candidates/cycle-B-00067/latest.npz'))
    files={};changes=[];accepted=[];original=[];steps=0
    def get(key,ids):
        nonlocal steps
        p=root/(key+'.npz');q=p.with_suffix('.json');y=read(q)
        assert frozen['hashes'][p.name]==sha(p)==y['raw']
        files[p.name]=sha(p);files[q.name]=sha(q)
        assert y['spec']['plan']==hashlib.sha256(jsonstr(c).encode()).hexdigest()
        assert ids==y['spec']['ids'] and len(set(ids))==4 and set(ids)<=set(c['normal'][:45])
        with np.load(p,allow_pickle=False) as raw:
            params,branch,long=[raw[t] for t in ('coeff','native','exchange')]
        assert y['spec']['params']==arr(params) and len(y['rows'])==4*len(params)
        out=[]
        for k,coef in enumerate(params):
            r=y['rows'][4*k:4*k+4]
            assert all(t['split']=='train' and t['i']==i and t['hash']==arr(bank('train')['state'][i]) for t,i in zip(r,ids,strict=True))
            pts=[(row,branch[2*k+j] if row['valid'] else None) for j,row in enumerate(r[:2])]
            pts+=[(row,long[2*k+j] if row['ok'] else None) for j,row in enumerate(r[2:])]
            loss,res=direction.joint_error(pts,c)
            out.append(dict(coeff=coef,residual=res,value=loss,real=direction.summarize(pts[2:])))
            steps+=sum(t['sub'] for t in r[:2])+sum(t['nsub'] for t in r[2:])
        return out
    def diff(a,b):
        if a['residual'] is None or b['residual'] is None:return None
        return direction.observed(a)-direction.observed(b)
    for j,panel in enumerate(frozen['panels']):
        ids=panel['branch']+panel['starts']
        first=get(f'start-{j:02}',ids);x=first[panel['selected']]
        for k in range(j*8,(j+1)*8):
            old=frozen['history'][k]
            plus=get(f'plus-{k:03}',ids)
            rows=plus+get(f'fit-{k:03}',ids)
            assert len(rows)==32
            np.testing.assert_allclose(old['scores'],[r['value'] for r in rows],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(old['start'],x['value'],atol=1e-10,rtol=1e-10)
            u=old['applied'];v=direction.choose(x,rows)
            orig=x if u<0 else rows[u];new=x if v<0 else rows[v]
            go=diff(x,orig);gn=diff(x,new)
            if u>=0 and go is not None:original.append(go)
            if v>=0 and gn is not None:
                assert min(gn)>=0.
                accepted.append(gn)
            changes.append(dict(generation=k,original=u,paired=v,original_gain=go,matched_gain=gn))
            # Return to the observed path. Extrapolating from an unseen center would need simulation.
            x=orig
    def count(gains):
        a=np.stack(gains)
        return dict(tested=len(a),worse=int(np.sum(a.min(1)<0)),improved=int(np.sum(a.min(1)>0)),median=np.median(a,0))
    report=dict(original=count(original),paired=count(accepted),steps_reused=steps,additional_steps=0,training=True,choices=changes,
         source=sha(__file__),method=sha('src/paired_direction.py'),parent=sha(root/'summary.json'),files=files)
    print(report['original'],report['paired'],steps,flush=True)
    p=Path('logs/paired-replay.json')
    if p.exists():assert p.read_text()==jsonstr(report)
    else:put(p,report)
if __name__=='__main__':evidence()
