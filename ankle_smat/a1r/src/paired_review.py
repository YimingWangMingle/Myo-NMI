"""Audit paired training changes and independent development results."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('paired_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  成对比较与起步恢复'),'B':('R2_gait','R2  膝角与地面力')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('paired_') and r['score']['ratio']]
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
    return Path(stage,'round23'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00185','cycle-B-00061']
MATCH='matched-progress-cycle-A-00211-cycle-A-00215.json'
def roots(tag):return [Path('logs','repeat-'+tag)]
def diagnostics(tag):
    require_worker('B')
    assert tag in CASES
    path=roots(tag)[0];r=read(path/'summary.json')
    h=tag[6];p=model(h,tag)
    assert r['source']==sha('src/repeated_exchange.py') and r['parent']==sha(p/'latest.npz')
    assert r['tag']==tag and not r['ppo'] and not r['teacher'] and r['mode']=='bare' and r['split']=='train'
    assert r['worker']=='B' and r['settings']==read(path/'settings.json')
    assert r['settings']['mechanism']==sha('logs/force-modes/summary.json')
    assert r['settings']['sequence']==sha('src/sequence_probe.py')
    assert r['settings']['gate']==sha('protocol.yaml') and r['settings']['inputs']==sha('inputs.lock.json')
    assert len(r['search']['batches'])==56 and len(r['checks'])==7
    x=[]
    def metric(d):return [*np.max(d['sides'],0)[[1,3]],d['v']]
    before=metric(r['before']);after=metric(r['after']);seen=set()
    for i,u in enumerate(r['search']['batches']):
        f=path/f'epoch-{i:03}.json';s=read(f)
        assert u==sha(f) and s['raw']==sha(f.with_suffix('.npz'))
        assert s['setting']==sha(path/'settings.json')
        with np.load(f.with_suffix('.npz')) as z:rows=z['proposals']
        assert len(rows)==len(s['rows'])==32
        for q,c in zip(s['rows'],rows,strict=True):
            if not (q['ok'] and 'sides' in q and .81<=q['v']<=.99 and abs(q['drift'])<=.09 and q['gap']>=.012):continue
            if c.tobytes() in seen:continue
            seen.add(c.tobytes());x.append(metric(q))
    ids=read('queue/stride.json')['normal'][:12]
    assert r['checks'][0]['i'] in ids[:6] and [i['i'] for i in r['checks'][1:]]==ids[6:]
    totals=[0,0];available=0
    for row in r['checks']:
        if not row['available']:continue
        available+=1
        a,b,c=row['measures']
        assert b['trajectory']==c['trajectory'] and b['clean']==c['clean']
        for q in (a,b,c):
            f=path/('release-%02d'%row['i'])/(q['name']+'.npz')
            m=read(f.with_suffix('.json'))
            assert q['trace']==sha(f)==m['archive'] and q['trajectory']==m['trajectory']
            assert m['i']==row['i'] and m['parent']==r['parent']
            if q['clean']:assert q['complete'] and not q['fall'] and q['released']==500
        totals[0]+=int(a['clean']);totals[1]+=int(b['clean'])
    return dict(tag=short(tag),policy=r['parent'],available=available,after=after,before=before,clean=totals,
        physical=r['physical'],tried=r['search']['actual'],eligible=len(x),simultaneous=sum(1 for a in x if a[0]<before[0] and a[1]<before[1]),values=x)
def extra():
    root=Path('logs/force-modes');r=read(root/'summary.json')
    assert r['code']==sha('src/force_modes.py') and r['raw']==sha(root/'residuals.npz') and r['additional_substeps']==0
    assert r['input']==sha('inputs.lock.json') and r['split']=='train' and r['reference']==sha('reference/dev_reference.npz')
    for row in r['results']:
        assert row['source']==sha(Path('logs','impact-'+row['tag'],'summary.json'))
        assert row['stats']['n']==len(row['cases']) and row['stats']['n']+len(row['omitted'])==12
        np.testing.assert_allclose(row['stats']['common']+row['stats']['exchange'],1.)
    z=read('logs/paired-replay.json')
    assert z['training'] and z['additional_steps']==0 and z['source']==sha('src/paired_replay.py')
    assert z['method']==sha('src/paired_direction.py') and len(z['choices'])==64
    path=Path('servers/A/logs/joint-motion-cycle-B-00067')
    assert z['parent']==sha(path/'summary.json') and all(sha(path/n)==v for n,v in z['files'].items())
    match=read(Path('logs',MATCH))
    assert match['training'] and match['source']==sha('src/matched_progress.py') and match['additional_substeps']==0
    assert len(match['origins'])==5
    for t in match['origins']:
        p=model('A',t['tag'])/'search/summary.json'
        assert t['source']==sha(p) and t['chosen']==read(p)['selected']
    return r,z,match
def figures(root,records):
    f,axs=start('降低地面反力误差时，膝角有何变化','普通训练起点    ·    单一起点探索    ·    点为去重后满足短窗约束的肌肉残差试验',1,2,7.)
    for a,r in zip(axs,records):
        x=np.asarray(r['values']).reshape(-1,3);u=r['before'];v=r['after']
        ok=(x[:,0]<u[0])&(x[:,1]<u[1])
        a.scatter(x[:,1],x[:,0],s=12,c=np.where(ok,green,blue),alpha=.44)
        a.axvline(u[1],lw=.8,color=ink,linestyle='--')
        a.axhline(u[0],lw=.8,color=ink,linestyle='--')
        for y,marker,col,title in [(u,'D',ink,'原策略'),(v,'*',amber,'搜索终点')]:
            a.scatter(y[1],y[0],c=col,s=121,marker=marker,label=title,zorder=5)
        a.set(title=f"{r['tag']}   ·   {r['policy'][:7]}   ·   同时改善 {r['simultaneous']}/{r['eligible']}",xlabel='垂直力误差（倍体重）',ylabel='膝角误差（度）')
        a.legend(fontsize=9);a.margins(.12);a.grid(alpha=.17)
    save(f,root,'15_paired','短窗约束为速度 0.81–0.99 m/s、绝对侧移不超过 9 cm、踝角余量至少 0.012 rad。绿色点同时降低两项误差。星号另示最后的参数，可能不满足短窗约束。')
    rec,z,t=extra()
    f,axs=start('整步误差来自哪些阶段','训练起点    ·    同侧落脚为 0%    ·    逐回合取较差腿，柱高为各区间平方误差占比的中位数',1,2,7.)
    for a,kind,label in zip(axs,['vertical','knee'],['垂直地面反力','膝角']):
        edges=rec['edges']
        loc=np.arange(len(edges)-1)
        for j,s in enumerate(rec['results']):
            m=s['stats'];tag=s['tag']
            v=read('logs/impact-'+tag+'/summary.json')['policy'][:7]
            a.bar(loc+(j-1)*.25,np.asarray(m[kind]['fraction'])*100,width=.24,color=[ink,green,amber][j],label=f"{short(tag)}  {v}  {m['n']}/12")
        a.set(xticks=loc,xticklabels=[f'{x}–{y-1}' for x,y in zip(edges,edges[1:])],title=label,xlabel='步态周期位置（%）',ylabel='整步平方误差占比（%）')
        a.legend(fontsize=9);a.grid(axis='y',alpha=.18);a.margins(y=.25)
    save(f,root,'16_segments','沿用正式信号处理与 101 点周期。可用训练试走从第 2 秒开始统计。分段中位数相加可能不等于 100%。不移动曲线，不改变判分。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:figures(Path('logs/preview-paired'),[diagnostics(t) for t in CASES])
    elif sys.argv[1:]==['video']:
        for h in 'AB':video(h)
    elif sys.argv[1:]==['charts']:
        for h in 'AB':charts(h)
    else:raise SystemExit(2)
