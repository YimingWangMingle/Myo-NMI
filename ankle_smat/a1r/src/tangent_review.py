"""Check constrained steps on the training bank and the independent frozen human network on development."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('tangent_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  恢复与前进速度'),'B':('R2_gait','R2  速度、侧移与承重')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('tangent_') and r['score']['ratio']]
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
    return Path(stage,'round17'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00154','cycle-B-00055']
def roots(tag):return [Path('logs','tangent-'+tag)]
def diagnostics(tag):
    folder=roots(tag)[0]
    t=read(folder/'summary.json')
    assert t['platform']=='Mac' and t['tag']==tag and t['seed']==sha(model(tag[6],tag)/'latest.npz')
    assert t['split']=='train' and not t['ppo'] and t['definition']==sha('src/tangent_fit.py')
    assert len(t['steps'])==18 and len(t['results'])==4 and set(t['held']).isdisjoint(t['train'])
    assert set(t['train']+t['held'])<=set(read('queue/stride.json')['normal'])
    rows=read(folder/'validation.json')
    assert len(rows)==40 and all(r['split']=='train' and r['limit']==772 for r in rows)
    with np.load(folder/'validation.npz') as z:
        assert z['wave'].shape==(40,816) and not z['actors'][0].any()
    for i,u in enumerate(t['results']):
        q=rows[i*10:i*10+10]
        assert [a['i'] for a in q]==t['held']
        a=[r for r in q if r['ok']]
        assert len(a)==u['valid'] and u['hard']==sum(r['clearance']<-1.e-8 for r in q)
        assert sum(.81<=r['speed']<=.99 and abs(r['drift'])<.2+.014*r['steps']/50 and r['repeated']==0 for r in a)==u['safe']
        if a:
            np.testing.assert_allclose(u['median'],np.median([r['err'] for r in a],0))
            np.testing.assert_allclose(u['velocity'],np.mean([r['speed'] for r in a]))
    trials=[e for e in t['steps'] if e['fit']]
    assert trials and all(r['loss']<=r['first'] for r in t['steps'])
    errs=[]
    for e in trials:
        err=np.array([e['free'],e['projected']])-np.array(e['requested'])
        errs.append(np.linalg.norm(err,axis=1))
    return dict(parent=short(tag),physical=t['physical'],checks=t['results'],completed=len(errs),
        pairs=sum(e['pairs'] for e in t['steps']),predicted=np.mean(errs,0),
        counts=[sum(lo<=e['index']<hi for e in t['steps']) for lo,hi in [(-1,0),(0,24),(24,25),(25,32)]])
def prefix(root,items):
    f,axes=start('单独留出的十个训练起点上，速度与短筛结果如何变化','Mac    ·    每次从实际训练初态独立行走 15.44 秒    ·    第 0 轮为原策略，每 6 轮保存一次参数    ·    同一组起点配对比较',1,2,7.15)
    for ax,c,title,unit in zip(axes,['velocity','safe'],['前进速度','短筛通过数'],['有效回合平均速度（米/秒）','合格回合（共 10 个）']):
        ax.set_title(title,loc='left')
        xx=np.arange(4)
        for j,(v,color) in enumerate(zip(items,[blue,green])):
            yy=[u[c] for u in v['checks']]
            bars=ax.bar(xx+(j-.5)*.35,yy,width=.32,color=color,label=v['parent'])
            ax.bar_label(bars,fmt='%.3f' if c=='velocity' else '%d',padding=4,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=.4))
        if c=='velocity':
            ax.axhline(.9,color=grey,ls='--',lw=1.1);ax.set_ylim(0,1.15)
        else:ax.set_ylim(0,12)
        ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=10)
        ax.set_xticks(xx,['0','6','12','18']);ax.set_xlabel('迭代轮数');ax.set_ylabel(unit);ax.grid(axis='y',alpha=.13)
    save(f,root,'15_velocity','短筛检查速度、侧移、交替触地、硬限位和步态周期。虚线为目标速度。以下诊断只用普通训练起点，完整开发结果另列。')
def retention(root,items):
    f,axes=start('提高前进速度后，承重和膝角能否一同接近真人','Mac    ·    同一组 10 个普通训练起点    ·    每个点取双侧较差值的跨回合中位数    ·    虚线为开发判据上限',1,2,7.3)
    for ax,c,title,unit in zip(axes,[3,1],['垂直力误差','膝角误差'],['垂直力 RMSE（体重倍数）','膝角 RMSE（°）']):
        ax.set_title(title,loc='left')
        for v,color in zip(items,[blue,green]):
            xy=np.array([r['median'][c] for r in v['checks']])
            ax.plot([0,6,12,18],xy,'o-',lw=2,ms=7,color=color,label=v['parent'])
        ax.axhline(P['tol'][c],ls='--',color=red,lw=1.1)
        ax.set_ylabel(unit);ax.set_xlabel('迭代轮数');ax.set_xticks([0,6,12,18])
        ax.set_ylim((.03,.405) if c==3 else (7,11.6))
        ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=10);ax.grid(axis='y',alpha=.12)
    save(f,root,'16_load','各组均产生 10 个有效回合。每轮在训练起点测量前进速度与侧移响应，再试走验证参数变化。未将短时结果计为 90 秒开发通过。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    items=[diagnostics(t) for t in CASES];prefix(root,items);retention(root,items)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-tangent');items=[diagnostics(t) for t in CASES];prefix(root,items);retention(root,items)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
