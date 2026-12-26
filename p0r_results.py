"""Pre-registered comparisons, conversion of locked trajectories and reporting."""
from p0r_study import *
from report import table
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from p0r_diag import waterfall

def decide(raw):
    assert len(raw)==150 and len({(x['mode'],x['index']) for x in raw})==150
    assert all(x['split']=='blind' for x in raw)
    by={m:sorted([x for x in raw if x['mode']==m],key=lambda x:x['index']) for m in p0.MODES}
    assert all(len(v)==30 for v in by.values())
    for ix in range(30):
        assert len({v[ix]['start_sha'] for v in by.values()})==1
    assert len(set(x['source'] for x in raw))==30
    agg={m:summarize(v) for m,v in by.items()}
    stable=all(agg[m]['passed']>=27 for m in ('passive','nominal')) and not any(hard(x) for x in raw if x['mode']!='dynamic')
    tests={m:device_effect(by[m],by['passive'],True) for m in ('nominal','context')}
    load=tests['nominal']['demonstrated']
    return dict(passed=stable and load,stable=stable,load=load,primary='nominal',summaries=agg,tests=tests,waterfall=waterfall(raw))
def analysis(folder,rows):
    table(folder/'episodes.csv',rows)
    by={m:summarize([x for x in rows if x['mode']==m]) for m in dict.fromkeys(x['mode'] for x in rows)}
    dump(folder/'groups.json',by);dump(folder/'waterfall.json',waterfall(rows))
    return by
def probe_report(folder,rows):
    parts=[]
    for row in rows:
        p=folder/(row['mode']+'-%02d'%row['index'])/'trace.npz'
        with np.load(p) as a:
            t=a['time'][:-1];forces=a['loads'];moment=a['interval'][:,3:5]
            assert np.max(abs(a['cmd']-moment))<1e-6
            phase=(row['stride_fraction']+t/float(os.environ.get('P0R_PERIOD',1.)))%1
            contact=np.where(np.diff(a['feet'][:,0].astype(int))>0)[0]+1
            if len(contact)>1:
                phase=np.interp(np.arange(len(t)),contact,np.arange(len(contact)),left=-1.,right=-1.)
                valid=phase>=0
                phase=phase%1
            else:valid=np.zeros(len(t),bool)
            act=np.add.reduceat(a['act'].astype(float)**2,np.r_[0,a['steps'].cumsum()[:-1]].astype(int))/a['steps'][:,None]
            for i in range(8):
                ix=(phase>=i/8)&(phase<(i+1)/8)&valid
                if not ix.any():continue
                parts.append(dict(index=row['index'],bin=i,n=int(ix.sum()),
                    cmd=a['cmd'][ix].mean(0).tolist(),torque=moment[ix].mean(0).tolist(),hip=forces[ix][:,[3,11]].mean(0).tolist(),
                    work=a['interval'][ix][:,9:11].sum(0).tolist(),muscle_sq=act[ix].mean(0).tolist()))
    dump(folder/'phase.json',parts)
def extra(job):
    kind=job['kind'];tid=job['tid'];refs=job['refs']
    speed=job['params'].get('input_speed',1.25)
    dest=r/'eval'/tid
    human=fetch(refs['human'],'.npz')
    pi={k:fetch(refs.get(k) or reference(k),'.npz') for k in ('nominal','context')}
    pi['dynamic']=pi['context']
    if kind.startswith('blind-'):
        assert not (r/'blind.lock').exists()
        dump(r/'blind.lock',job['extra'])
        ids=job['extra']['split'][host]
        rows=evaluate(r/'final','blind',p0.MODES,human,pi,job['extra']['speed'],True,ids)
        analysis(r/'final',rows)
        return dict(status='complete',rows=rows)
    if kind.startswith('device_base-'):
        m=job['params']['mode']
        at=r/'eval'/('wide-passive-'+sha(human)[:14])
        base=evaluate(at,'wide',['passive'],human,{},speed)
        rows=evaluate(dest,'wide',[m],human,pi,speed)
        probe=dest/'detail'
        detail=evaluate(probe,'dev',[m],human,pi,speed,True)
        probe_report(probe,detail)
        return dict(status='complete',ref=refs[m],summary=summarize(rows),effect=device_effect(rows,base,True))
    if kind=='probe':
        with np.load(starts('dev')) as a:
            os.environ['P0R_PERIOD']=str(float(np.median(a['end']-a['start'])/50))
        base=evaluate(dest/'passive','dev',['passive'],human,{},speed,True)
        probe_report(dest/'passive',base)
        result={}
        for sign in [-1,1]:
            os.environ['P0R_SIGN']=str(sign)
            folder=dest/str(sign)
            rows=evaluate(folder,'dev',['probe'],human,{'probe':pi['nominal']},speed,True)
            probe_report(folder,rows)
            result[str(sign)]=dict(phase_rule='opposed sine, 0.5 Nm amplitude, measured development median period',period=os.environ['P0R_PERIOD'],
                summary=summarize(rows),effect=device_effect(rows,base))
        return dict(status='complete',response=result)
    if kind=='wide_base':
        other=evaluate(dest,'wide',['bare','nominal','context'],human,pi,speed)
        rows=other+get(r/'eval/wide-base/summary.json')
        return dict(status='complete',groups=analysis(dest,rows))
    if kind=='wide_final':
        rows=[]
        for mode in ('passive','nominal','context','bare'):
            gate(150,True)
            prev=next((p for p in (r/'eval').glob('wide-*/summary.json') if all(
                t['mode']==mode and t['split']=='wide' and t['human']==sha(human) and t['policy']==(sha(pi[mode]) if mode in pi else None)
                for t in get(p)) and len(get(p))==24),None)
            rows+=get(prev) if prev else evaluate(dest/mode,'wide',[mode],human,pi,speed)
        dest.mkdir(exist_ok=True,parents=True)
        dump(dest/'summary.json',rows)
        return dict(status='complete',groups=analysis(dest,rows),effects={m:device_effect([v for v in rows if v['mode']==m],
            [v for v in rows if v['mode']=='passive'],True) for m in ['nominal','context']})
    if kind=='render':return render(refs,human,pi,speed)
    raise ValueError(kind)
def render(refs,human,pi,speed):
    gate(780,True)
    import p0video
    folder=r/'movies'
    chosen=folder/'chosen'
    model_dir(refs,r/'selected')
    raw=evaluate(folder/'screen','dev',p0.MODES[:4],human,pi,speed)
    methods=p0.MODES[:4]
    priority=['nominal','context','passive','bare']
    # Prefer a qualifying run. Otherwise keep the longest actual walking episode.
    select=max(raw,key=lambda v:(v['passed'],v['completed'],round(v['seconds'],4),-priority.index(v['mode']),-v['index']))
    i=select['index'];m=select['mode']
    chosen.mkdir(parents=True,exist_ok=True)
    renderrows=evaluate(folder/'replay','dev',methods,human,pi,speed,True,[i])
    def link(d,path):
        d.mkdir(parents=True,exist_ok=True)
        for f in ('trace.npz','metrics.json'):
            if not (d/f).exists():os.link(path/f,d/f)
    for t in renderrows:
        k=t['mode'];src=folder/'replay'/f'{k}-{i:02d}';link(chosen/k,src)
        o=next(v for v in raw if v['index']==i and v['mode']==k)
        assert all(o[a]==t[a] for a in ('seconds','dy','speed','integral','passed'))
    old=Path(os.environ['PREV'])/'show'/f'{m}-{i:02d}'
    if not (old/'trace.npz').exists():
        evaluate(folder/'before','dev',[m],models/'human.npz',p0.devices(models),1.25,True,[i])
        old=folder/'before'/f'{m}-{i:02d}'
    link(folder/'old',old)
    if any(v['fall'] for v in raw):
        fail=min((v for v in raw if v['fall']),key=lambda v:(priority.index(v['mode']),v['index']))
        k=fail['mode'];j=fail['index']
        if j==i:path=folder/'replay'/f'{k}-{j:02d}'
        else:
            evaluate(folder/'failure','dev',[k],human,pi,speed,True,[j])
            path=folder/'failure'/f'{k}-{j:02d}'
    else:
        failures=[p.parent for p in sorted((Path(os.environ['PREV'])/'baseline').glob('*/metrics.json')) if get(p)['fall']]
        path=failures[0]
    link(folder/'fail',path)
    dump(folder/'plan.json',dict(index=i,method=methods.index(m),passed=select['passed'],failure_mode=get(path/'metrics.json')['mode'],
          failure_index=get(path/'metrics.json')['index'],failure_origin='selected' if r in path.parents else 'prior development',
          rule='development, strict then duration then preregistered method then index'))
    gate(480,True)
    p0video.make(folder)
    dump(folder/'video_sha.json',{p.name:sha(p) for p in (folder/'videos').glob('*') if p.is_file()})
    # Retrospective regression only, after model and display choice are frozen.
    historical={}
    if allow(240,True):
        for k in ['passive','dynamic']:
            if not allow(240,True):break
            retired=r/'historical'/k
            rows=evaluate(retired,'heldout',[k],human,pi,speed)
            historical[k]=analysis(retired,rows)[k]
            dump(r/'historical/summary.json',historical)
    return dict(status='complete',chosen=select,historical=historical)
def report():
    from p0r_support import build
    build()
    from p0r_adapt import plan_next
    plan_next()
    out=r/'reports'
    rows=[];history=[]
    for p in sorted((r/'trials').glob('*/trial.json')):
        c=get(p);trace=p.parent/'training.jsonl'
        if not trace.exists():continue
        for line in trace.read_text().splitlines():
            try:t=json.loads(line)
            except ValueError:continue
            history.append(dict(id=c['id'],mode=c['mode'],step=t['step'],added=t['step']-c['base_step'],reward=t['reward'],late=t['late_steps'],after60=t['after60'],sps=t['sps'],lr=t['lr'],timeouts=t['timeouts']))
            if 'screen' in t:rows.append(dict(id=c['id'],added=t['step']-c['base_step'],**t['screen']))
    if not history:return
    table(out/'training.csv',history);table(out/'screen.csv',rows)
    fig,ax=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for rid in dict.fromkeys(v['id'] for v in history):
        for a,k,g in zip(ax.flat,['reward','completed','passed','med'],[history,rows,rows,rows]):
            vals=[v for v in g if v['id']==rid]
            a.plot([v['added'] for v in vals],[v[k] for v in vals],lw=1,alpha=.7)
            a.set(xlabel='New transitions',ylabel=k)
    fig.savefig(out/'training.png',dpi=140);plt.close(fig)
if __name__=='__main__':report()

