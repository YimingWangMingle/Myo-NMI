"""Audit candidate load sharing against measured bilateral contact windows and frozen development results."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('grid_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  起步与换重'),'B':('R2_gait','R2  双脚承重与步速')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('grid_') and r['score']['ratio']]
    def key(r):
        s=r['score'];quality=max(s['ratio'])+.35*s['ratio'][1]+.1*sum(s['ratio'])
        return (s['hard'],-s['strict'],quality) if h=='A' else (quality+.21*s['hard']+.17*(24-s['strict']),s['hard'],-s['strict'])
    sel=min(options,key=key)
    name=sel['candidate'];child=model(h,name)
    line=read(child/'trained.json')['lineage']
    parents=[r['candidate'] for r in rows if r['trained']['snapshot']==line]
    assert len(parents)==1
    ps=[]
    for tag in [parents[0],name]:
        p=model(tag[6],tag);ps.append(p)
        v=read(f'logs/{tag[6]}-candidates-{tag}-sync.json')
        assert v['verified'] and v['files']['latest.npz']==sha(p/'latest.npz') and v['files']['latest.pt']==sha(p/'latest.pt')
    assert read(ps[1]/'config.json')['parent']==sha(ps[0]/'latest.pt')
    return Path(stage,'round20'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00185','cycle-B-00061']
def roots(tag):
    path=Path('logs',f'response-map-{tag}-{1043+CASES.index(tag)}')
    return [path]
def sharing():
    from grid_study import signals_reference,foot_reference
    from share_window import metrics,STEPS
    assert signals_reference()==foot_reference()
    path=Path('logs/sharing')
    q=read(path/'audit.json')
    assert q['raw']==sha(path/'transfer.npz') and q['source']==producer('src/share_window.py','grid')
    assert q['phases']==STEPS.tolist() and not q['ppo'] and q['additional']==0
    with np.load(path/'transfer.npz') as z:
        ids=z['ids'];curves=z['curve'];values=z['metrics']
        np.testing.assert_allclose(metrics(curves),values)
        np.testing.assert_allclose(values.mean(0),q['avg'])
        assert len(ids)==sum(s['unique'] for s in q['model'])
        assert set(ids[:,1])<=set(read('queue/stride.json')['legal'])
        for h,s in enumerate(q['model']):
            assert s['policy']==sha(model(s['tag'][6],s['tag'])/'pre_ppo.npz')
            assert sum(ids[:,0]==h)==s['unique']
    curves_human=np.mean([r['curve'] for r in q['subjects']],1)
    np.testing.assert_allclose(np.mean([r['stats'] for r in q['subjects']],0),q['human'])
    return dict(n=len(ids),people=len(q['subjects']),human=q['human'],network=q['avg'],subjects=sum(v['n'] for v in q['subjects']),
       attempted=sum(v['all'] for v in q['subjects']),phases=q['phases'],sources=len(q['model']),observed=curves.mean(0),
       average=curves_human.mean(0),deviation=curves_human.std(0,ddof=1))
def diagnostics(tag):
    from contact_grid import summarize
    path=roots(tag)[0];q=read(path/'summary.json')
    assert q['source']==producer('src/support_archive.py','grid') and q['signals']==producer('src/share_window.py','grid') and q['metric']==producer('src/contact_grid.py','grid')
    assert q['directions']==sha(path/'directions.npz') and q['model']==sha(model(tag[6],tag)/'latest.npz')
    assert q['tag']==tag and q['split']=='train' and not q['ppo'] and len(q['history'])==96
    assert len(set(q['pool']+q['admission']+q['check']))==27 and set(q['ids'])<=set(q['admission']) and len(q['ids'])==2
    assert len(q['check'])==6 and len(q['pool'])==13
    spent=0
    for f in path.glob('*.json'):
        if f.stem in ('progress','summary'):continue
        batch=read(f)
        assert batch['archive']==sha(f.with_suffix('.npz'))
        assert all(r['split']=='train' and r['i'] in batch['source']['ids'] for r in batch['rows'])
        spent+=sum(r['nsub'] for r in batch['rows'])
    assert spent<=q['physical']<=spent+13*350*24
    rows=read(path/'confirm.json')['rows']
    assert len(rows)==len(q['confirmed'])*6
    table=[]
    for j,x in enumerate(q['confirmed']):
        g=rows[j*6:(j+1)*6]
        assert [r['i'] for r in g]==q['check']
        d=summarize([(r,None) for r in g])
        assert d['valid']==x['summary']['valid'] and d['safe']==x['summary']['safe'] and d['hard']==x['summary']['hard']
        if not d['valid']:continue
        np.testing.assert_allclose(d['median'],x['summary']['median'])
        if not d['hard'] and d['safe']>=3:table.append(dict(index=j,summary=d))
    assert table and table[0]['index']==0
    return dict(parent=short(tag),tested=len(q['confirmed']),physical=q['physical'],last=q['history'][-1]['summary'],base=table[0],
        level=min(table,key=lambda x:x['summary']['median'][3]),admitted=len(table),width=q['history'][-1]['cells'])
def figures(root,items):
    v=sharing()
    f,axs=start('落脚后，后脚过早卸力','训练库  '+str(v['n'])+' 次换重    ·    7 人开发参考  '+str(v['subjects'])+' 次换重    ·    原触地确认时刻为 0 ms    ·    各自原始时序，未平移',1,2,7.2)
    for j,a in enumerate(axs):
        a.set_title(['前脚开始承重','后脚逐渐卸力'][j],loc='left')
        t=np.array(v['phases'])*20.
        y=v['average'][j];sd=v['deviation'][j]
        a.fill_between(t,y-sd,y+sd,color=blue,alpha=.11)
        a.plot(t,y,'--',lw=1.9,color=blue,label='开发真人')
        a.plot(t,v['observed'][j],lw=2.3,color=green,label='模拟人体')
        a.axvline(0,color=grey,lw=.8);a.set_xlabel('距落脚确认的时间（ms）');a.set_ylabel('全足垂直力（倍体重）')
        a.set_ylim(-.12,1.82);a.set_xlim(t.min(),t.max());a.legend(frameon=False,ncol=2,loc='upper center',fontsize=10);a.grid(axis='y',alpha=.11)
    save(f,root,'15_sharing','模拟值汇总 19 组 PPO 前网络的训练轨迹，按事件平均。真人先在每名参与者内取两侧平均，再按人等权，阴影为一个样本标准差。此图只作诊断。')
    f,axs=start('接触时长相近，双脚同时承重的时间差距更大','自落脚确认起计 11 帧    ·    50 Hz    ·    每帧 20 ms    ·    蓝色为开发真人，绿色为模拟人体    ·    第三项取每帧承重较小的一侧做积分',1,2,7.2)
    a,b=axs
    for j,key in enumerate(['human','network']):
        bars=a.bar(np.arange(2)+.33*(j-.5),v[key][:2],width=.32,color=[blue,green][j])
        a.bar_label(bars,fmt='%.1f',padding=3)
    b.bar_label(b.bar(np.arange(2),[v['human'][2],v['network'][2]],color=[blue,green],width=.6),fmt='%.2f',padding=3)
    a.set_xticks([0,1],['双脚接触','双脚各超过 0.2 倍体重']);a.set_ylabel('累计时长（ms）');a.set_ylim(0.,240.)
    b.set_xticks([0,1],['开发真人','模拟人体']);b.set_ylabel('较小垂直力积分（倍体重 × ms）');b.set_ylim(0.,74.)
    a.set_title('触地与承重',loc='left');b.set_title('两脚共同承重的程度',loc='left')
    for ax in axs:ax.grid(axis='y',alpha=.15)
    save(f,root,'16_overlap',f"7 人开发参考 {v['subjects']} 个窗口，19 组人体策略 {v['n']} 个训练窗口。双脚承重的诊断指标使用滤波后的全足力，原有接触和开发验收标准不变。")
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-grid');figures(root,[diagnostics(t) for t in CASES])
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
