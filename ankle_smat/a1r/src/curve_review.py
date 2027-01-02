"""Check whole-stride training updates and independent development results."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('curve_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  整步反馈与起步恢复'),'B':('R2_gait','R2  膝屈与承重过程')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('curve_') and r['score']['ratio']]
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
    return Path(stage,'round24'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00185','cycle-B-00061']
def roots(tag):return [Path('logs','clock-response-'+tag)]
def diagnostics(tag):
    require_worker('B')
    assert tag in CASES
    p=roots(tag)[0]
    d=read(p/'summary.json');c=read(p/'protocol.json')
    assert c==d['protocol'] and d['tag']==tag and d['host']=='B' and d['split']==c['split']=='train'
    assert not d['ppo'] and not d['teacher'] and c['inputs']==sha('inputs.lock.json') and c['settings']==sha('protocol.yaml')
    assert c['code']==sha('src/clock_response.py') and c['gains']==[.5,1.]
    f=Path('logs','repeat-'+tag,'summary.json');q=read(f)
    assert sha(f)==c['source'] and q['parent']==c['model']==sha(model(tag[6],tag)/'latest.npz')
    assert q['source']==sha('src/repeated_exchange.py') and q['split']=='train'
    fl=Path('logs','clock-'+tag+'.json');r=read(fl)
    assert r['parent']==sha(f) and c['clock']==sha(fl) and r['code']==sha('src/heel_clock.py') and r['split']=='train'
    assert c['training']==[row['i'] for row in q['checks']] and len(set(c['training']))==7
    assert [row['i'] for row in d['rows']]==[row['i'] for row in q['checks'] if row['available']]
    clean=np.zeros(3,int);common=[];ids=[];spent=0
    for row in d['rows']:
        i=row['i']
        fixed=next(u for u in q['checks'] if i==u['i'])
        assert fixed['measures'][1]['clean']==row['clean']
        assert row['control']==next(u for u in r['plans'] if u['i']==i)['applied']
        controls=[row['control']];safe=[row['clean']]
        for s,g in zip(row['responses'],c['gains'],strict=True):
            item=p/f"{i:02d}-{int(10*g):02d}.json"
            assert s==read(item) and s['gain']==g and s['setup']==sha(p/'protocol.json')
            assert s['state']['reset']==fixed['reset'] and s['i']==i and s['mode']=='bare' and s['split']=='train'
            raw=item.with_suffix('.npz')
            assert sha(raw)==s['raw']
            with np.load(raw) as z:
                assert len(z['x'])*24==s['nsub'] and arr(z['x'])==s['trajectory']
                assert len(z['delta'])==len(z['feedback'])<=s['size']
                assert abs(z['feedback'][0])<1.e-12 and np.all(np.abs(np.diff(z['feedback']))<=.5500001)
            if s['safe_after']:assert s['ok'] and s['release']==500 and not s['fall'] and s['gap']>=-1.e-8
            if i==c['source_i'] and s['ok']:assert s['extra_check']==s['nsub']
            controls.append(s['metrics']);safe.append(s['safe_after'])
            spent+=s['nsub']+s['extra_check']
        spent+=24*row['responses'][0]['state']['time']
        clean+=np.array(safe,dtype=int)
        if all(x['ok'] for x in controls):
            common.append([[m['knee'],m['vertical'],m['speed']] for m in controls]);ids.append(i)
    assert spent==d['physical'] and len(common)>0
    data=np.array(common)
    return dict(tag=short(tag),hash=c['model'],trial=sha(p/'summary.json'),clean=clean,common=ids,available=len(d['rows']),
        physical=d['physical'],y=data,median=np.median(data,0),better=((data[:,1:,:2]<data[:,:1,:2]).all(2)).sum(0))
def extra():
    a=read('logs/stride-coverage.json')
    assert a['code']==sha('src/stride_coverage.py') and a['data']==sha('logs/force-modes/summary.json')
    assert a['inputs']==sha('inputs.lock.json') and a['split']=='train' and a['physical']==0 and not a['ppo']
    source=read('logs/force-modes/summary.json')
    assert source['raw']==sha('logs/force-modes/residuals.npz') and source['code']==sha('src/force_modes.py')
    for s,t in zip(a['examined'],source['results'],strict=True):
        assert s['tag']==t['tag'] and s['n']<=t['stats']['cycles'] and s['starts']==t['stats']['n']
        assert np.isfinite(s['bias']).all() and np.asarray(s['bias']).shape==(2,101)
    return a
def figures(root,records):
    a=extra();f,axs=start('同侧完整步态周期的平均偏差','合法训练试走    ·    各腿在各自的触地确认帧开始    ·    0 表示与真人参考相同',1,2,7.)
    for j,(ax,name) in enumerate(zip(axs,['膝屈角偏差（度）','垂直地面反力偏差（倍体重）'])):
        ax.axhline(0,color=ink,lw=.9,ls='--')
        ax.axvspan(20,46,color=amber,alpha=.095)
        for c,r in zip([ink,green,amber],a['examined']):
            w=read('logs/impact-'+r['tag']+'/summary.json')['policy']
            ax.plot(range(101),r['bias'][j],color=c,lw=2,label=f"{short(r['tag'])}  {w[:7]}  {r['starts']}/12")
        ax.set(xlabel='步态周期（%）',ylabel=name,xlim=(0,100))
        ax.legend(fontsize=9);ax.grid(alpha=.15)
    save(f,root,'15_stride','先计算每侧试走的完整周期均值，再按双侧与试走等权求平均。底色为周期的 20% 至 46%。负膝角偏差表示屈膝不足。')
    f,axs=start('根据过去触地调整肌肉残差的时序','训练诊断    ·    细线为共同可用起点    ·    粗线为中位数    ·    策略开发评估不使用残差',1,2,7.)
    for j,(ax,title) in enumerate(zip(axs,['膝角误差（度）','垂直地面反力误差（倍体重）'])):
        for c,r in zip([green,blue],records):
            y=r['y'][:,:,j]
            ax.plot(range(3),y.T,color=c,alpha=.21,lw=.9)
            ax.plot(range(3),np.median(y,0),color=c,lw=2.2,marker='o',label=f"{r['tag']}  {r['hash'][:7]}  {len(y)}/7")
        ax.set(xticks=range(3),xticklabels=['固定周期','校正一半','完整校正'],ylabel=title)
        ax.legend(fontsize=9);ax.grid(alpha=.18);ax.margins(y=.25)
    save(f,root,'16_timing','按各自确认的落脚事件计算误差，不移动参考波形。三组共用同一套预先选定的肌肉变化量。不同起点有可能走出不同数量的完整周期。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:figures(Path('logs/preview-curve'),[diagnostics(t) for t in CASES])
    elif sys.argv[1:]==['video']:
        for h in 'AB':video(h)
    elif sys.argv[1:]==['charts']:
        for h in 'AB':charts(h)
    else:raise SystemExit(2)
