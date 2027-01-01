"""Audit candidate transfer across three landings against measured bilateral contact windows and frozen development results."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('joint_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  连续落地与起步控制'),'B':('R2_gait','R2  连续落地与步速')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('joint_') and r['score']['ratio']]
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
    return Path(stage,'round22'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00185','cycle-B-00067']
def roots(tag):
    assert tag in CASES
    return [Path('servers/B/logs/resumed-cycle-A-00185') if tag==CASES[0] else Path('servers/A/logs/joint-motion-cycle-B-00067')]
def diagnostics(tag):
    from tangent_fit import profile
    from contact_grid import summarize
    path=roots(tag)[0];rec=read(path/'summary.json')
    model_digest=sha(model(tag[6],tag)/'latest.npz')
    assert rec['split']=='train' and not rec['ppo'] and rec['settings']['actor']==tag
    assert rec['settings']['parent']==model_digest
    assert rec['settings']['target']==arr(np.asarray(read('logs/native/summary.json')['mean'],float))
    assert len(set(rec['bench']))==10 and rec['bench']==read('queue/stride.json')['normal'][14:24]
    who='B' if tag==CASES[0] else 'A'
    if who=='B':
        proof=read(path/'recovery.json')
        assert proof['restored_proposals']==1912 and proof['first_missing']=='fit-059'
        assert proof['checkpoint']['generation']==59 and not proof['historical_score_for_gate'] and proof['host']==who
        assert proof['parent']==model_digest and proof['code']==producer('src/joint_continue.py','joint')
        assert rec['settings']['resume']==sha(path/'recovery.json') and read(path/'progress.json')['generation']==64
        assert len(rec['tail'])==4 and all(r['best']<=r['start'] for r in rec['tail'])
        files=rec['files']
    else:
        assert read(path/'progress.json')['generation']==len(rec['history'])==64 and len(rec['panels'])==8
        assert len(set(rec['build']+rec['bench']+rec['starts']))==42
        assert rec['fit']['side_new']<=rec['fit']['side_old']+1.e-7
        assert rec['source']==producer('src/joint_response.py','joint')
        assert all(row['best']<=row['start'] and len(row['scores'])==32 for row in rec['history'])
        files=rec['hashes']
    assert all(sha(path/k)==f for k,f in files.items())
    def windows(key,ticks):
        vals=rec[key]
        with np.load(path/('check-%d.npz'%ticks),allow_pickle=False) as raw:
            mat=raw['contacts'];z=raw['parameters']
        assert len(mat)==10*len(vals)==10*len(z)
        result=[]
        for j,item in enumerate(vals):
            rows=item['raw'];assert len(rows)==10 and item['index']==j
            for r,i in zip(rows,rec['bench'],strict=True):
                assert r['split']=='train' and r['hash']==arr(bank('train')['state'][i]) and r['i']==i and r['limit']==ticks
            g=[(r,q if r['ok'] else None) for r,q in zip(rows,mat[j*10:j*10+10],strict=True)]
            observed=summarize(g);check=profile(g)
            assert all(item['stats'][field]==observed[field]==check[field] for field in ('n','safe','valid','hard'))
            if observed['valid']:
                for f in ('median','velocity','drift'):np.testing.assert_allclose(observed[f],item['stats'][f],rtol=1.e-12,atol=1.e-12)
            result.append(dict(index=j,stats=item['stats'],cost=item['value']))
        return z,result
    z,small=windows('short',686);v,large=windows('long',1500)
    eligible=[a for a in small[1:] if a['stats']['valid']>=8 and a['stats']['safe']>=small[0]['stats']['safe']-1 and a['stats']['hard']==0]
    chosen=[0]+[q['index'] for q in sorted(eligible,key=lambda x:x['cost'])[:5]]
    assert chosen==rec['selected'];np.testing.assert_array_equal(z[chosen],v);np.testing.assert_array_equal(v[0],np.zeros_like(v[0]))
    return dict(worker=who,tag=short(tag),policy=model_digest,physical=rec['physical'],candidates=len(small),
        checked=chosen,short=[small[i] for i in chosen],long=large)
def figures(root,records):
    f,axs=start('三次落地后，承重与膝角能否一起改善','训练起点    ·    同一组 10 次自主试走    ·    每次 30 秒或至终止    ·    0 号为未调整父模型',1,2,7.)
    for a,rec in zip(axs,records):
        for j,entry in enumerate(rec['long']):
            m=entry['stats']
            if not m['valid']:continue
            x,y=m['median'][3],m['median'][1]
            a.scatter(x,y,c=ink if not j else green if m['safe']>=rec['long'][0]['stats']['safe'] and not m['hard'] else amber,
                marker='D' if not j else 'o',s=70)
            a.annotate(str(rec['checked'][j]),(x,y),xytext=(5,6),textcoords='offset points')
        a.set(title=f"{rec['tag']}   ·   {rec['policy'][:7]}   ·   {rec['worker']} 机",xlabel='垂直力误差（倍体重）',ylabel='膝角误差（度）')
        a.grid(alpha=.17);a.margins(.21)
    save(f,root,'15_contacts','取有效试走的较差侧误差中位数。绿色表示没有硬违规且短筛通过数不低于父模型。编号对应同一组训练内复查，完整分母见报告。')
    f,axs=start('短窗的稳定性是否延续到 30 秒','固定训练库    ·    每种策略各有 10 个起点    ·    两种时长均从头启动，不使用残差教师',1,2,6.8)
    for a,rec in zip(axs,records):
        pos=np.arange(len(rec['long']))
        for j,key in enumerate(['short','long']):
            bars=a.bar(pos+(j-.5)*.35,[q['stats']['safe'] for q in rec[key]],.35,label=['13.72 秒','30 秒'][j],color=[blue,green][j])
            a.bar_label(bars)
        a.set(ylim=(0,11.8),xticks=pos,xticklabels=rec['checked'],title=f"{rec['tag']}   ·   {rec['policy'][:7]}   ·   {rec['worker']} 机",xlabel='搜索结果编号',ylabel='满足训练筛查的起点 / 10')
        a.legend(loc='lower right',ncol=2,fontsize=9)
    save(f,root,'16_duration','训练内筛查只用于选择试验方向。开发验收仍要求完整 90 秒、24 个起点和 7 个真人参考指标，同一策略须在重载后再次通过。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:figures(Path('logs/preview-joint'),[diagnostics(t) for t in CASES])
    elif sys.argv[1:]==['video']:
        for h in 'AB':video(h)
    elif sys.argv[1:]==['charts']:
        for h in 'AB':charts(h)
    else:raise SystemExit(2)
