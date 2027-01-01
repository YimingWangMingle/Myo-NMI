"""Check native landing kinetics and the walking response after control is returned."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('impact_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  起步与落地控制'),'B':('R2_gait','R2  落地冲击与自主步态')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('impact_') and r['score']['ratio']]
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
    return Path(stage,'round21'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00185','cycle-B-00061']
def roots(tag):
    return [Path('logs',n+tag) for n in ['native-','release-']]
def native():
    from reference_impact import summary
    p=Path('logs/native')
    u=read(p/'summary.json')
    assert u['n']==7 and not u['ppo'] and u['reference']==sha('reference/dev_reference.npz')
    assert u['trace']==sha(p/'subjects.npz') and u['source']==producer('src/reference_impact.py','impact') and P['gate']['contact_N']==20.
    with np.load(p/'subjects.npz') as z:x=z['x'].mean(1)
    np.testing.assert_allclose(x.mean(0),u['mean'])
    np.testing.assert_allclose(summary(x.mean(0)),u['summary'])
    bound=0.;cost=0;total=0;admit=0
    for v in u['network']:
        tag=v['tag'];directory=Path('logs','impact-'+tag)
        b=read(directory/'summary.json')
        assert b['split']=='train' and not b['ppo'] and v['source']==sha(directory/'summary.json')
        assert b['trace']==sha(directory/'aligned.npz') and b['source']==producer('src/impact_speed.py','impact')
        assert b['policy']==sha(model(tag[6],tag)/'latest.npz')
        for r in b['records']:
            assert r['double_run'] and r['split']=='train' and r['archive']==sha(directory/f"{r['i']:02}.npz")
        np.testing.assert_allclose(summary(np.asarray(v['curve'])),v['summary'])
        bound=max(bound,b['summary']['max_balance'])
        cost+=b['nsub'];total+=v['total'];admit+=v['admitted']
    return dict(n=u['observations'],available=u['available'],total=total,admitted=admit,impulse=bound,
        physical=cost,human=u['summary'],simulation=[dict(key=short(v['tag']),n=v['admitted'],stats=v['summary']) for v in u['network']])
def diagnostics(tag):
    d,e=roots(tag)
    q=read(d/'summary.json');r=read(e/'summary.json')
    assert q['policy']==r['actor']==sha(model(tag[6],tag)/'latest.npz') and not (r['ppo'] or q['ppo'])
    assert q['source']==producer('src/native_control.py','impact') and r['source']==producer('src/impact_release.py','impact') and sha(d/'summary.json')==r['experiment']
    assert q['ref']==r['reference']==sha('logs/native/summary.json') and q['repeat'] and r['split']==q['split']=='train'
    assert len(q['training'])==4 and set(q['training']).isdisjoint(q['confirm'])
    for k,h in q['files'].items():assert sha(d/k)==h
    with np.load(d/'checks.npz') as z:
        b=z['valid'].reshape(7,-1);x=z['results'].reshape(7,-1,133)
        assert z['use'].tolist()==q['confirm'] and r['target']==arr(z['coef'][r['choice']])
    k=r['choice'];mask=b[k]&b[0]
    full=x[[0,k]][:,mask][:,:,[13,14,16,17]]
    count=mask.sum()
    for t in r['rows']:
        f=e/t['tag']/f"{t['i']:02}.npz"
        assert sha(f)==t['archive'] and t['repeat'] and t['split']=='train'
        with np.load(f) as z:
            assert arr(z['trace'])==t['trace'] and arr(z['end'])==t['end']
            if t['valid']:
                assert abs(t['tail']-10.)<1.e-7 and t['min_gap']>=0.
                np.testing.assert_array_equal(z['trace'][46:,77:103],z['trace'][46:,103:])
    test=r['pairs']['change'];base=r['pairs']['base']
    assert len(r['rows'])==2*base['n']==2*test['n']
    assert all(sum(t['valid'] for t in r['rows'] if t['tag']==kind)==a['valid'] for kind,a in r['pairs'].items())
    return dict(parent=short(tag),index=k,n=count,old=full[0].mean(0),new=full[1].mean(0),base=base,release=test,
        observations=len(q['confirm']),physical=r['nsub']+q['physical'],qualified=sum(b[k]),mac=q['platform'])
def pilot(tag):
    d=Path('logs','project-'+tag);q=read(d/'summary.json')
    assert q['actor']==sha(model(tag[6],tag)/'latest.npz') and not q['ppo'] and q['split']=='train'
    assert q['basis']==producer('src/impact_basis.py','impact') and q['pilot']==producer('src/impact_pilot.py','impact') and q['evidence']==sha('queue/impact-source.json')
    assert len(q['check'])==8 and len(set(q['build']+q['check']))==22
    data=[]
    for s in q['settings']:
        f=d/(s['label']+'.json');assert sha(f)==s['sha']
        v=read(f)
        assert v['raw']==sha(f.with_suffix('.npz')) and v['fit']['clean']==12
        assert all(t['split']=='train' and t['i']==q['check'][j%8] for j,t in enumerate(v['episodes']))
        for u in v['outcomes']:
            data.append(dict(label=s['label'],**u))
    assert len(data)==76
    options=[u for u in data[1:] if u['stats']['safe']>=6 and u['stats']['hard']==0]
    return dict(tag=short(tag),physical=q['physical'],tested=len(data)-1,qualified=len(options),base=data[0],
        selected=min(options,key=lambda t:t['stats']['median'][3]))
def figures(root,items):
    r=native();u=read('logs/native/summary.json')
    with np.load('logs/native/subjects.npz') as z:s=z['x'].mean(1).std(0,ddof=1)
    t=np.arange(-240,361)/1.2
    f,axes=start('落地的前 40 毫秒，前脚承受了多少重量',f"原始力信号  1,200 Hz    ·    7 人开发参考  {r['n']} 个窗口    ·    训练库  {r['admitted']} 个窗口    ·    首次持续达到 20 N 记为 0 ms",1,2,7.25)
    for j,a in enumerate(axes):
        a.set_title(['前脚承重','后脚卸力'][j],loc='left')
        y=np.array(u['mean'])[:,j]
        a.fill_between(t,y-s[:,j],y+s[:,j],color=blue,alpha=.14)
        a.plot(t,y,'--',lw=2.4,color=blue,label='开发真人')
        for color,w in zip([green,red],u['network'][:2],strict=True):
            a.plot(t,np.array(w['curve'])[:,j],lw=1.85,color=color,label=short(w['tag'])+'  '+str(w['admitted'])+' 次')
        a.axvspan(0.,40.,color=amber,alpha=.12)
        a.set_xlim(-100,200);a.set_ylim(-.08,1.68);a.set_xlabel('相对落地时间（ms）');a.set_ylabel('垂直地面反力（倍体重）')
        a.legend(frameon=False,loc='upper '+('right' if not j else 'left'),ncol=3,fontsize=9);a.grid(axis='y',alpha=.14)
    save(f,root,'15_contact',f"真人按人等权，阴影为一个样本标准差。分母含未绘出的 B66 共 {r['simulation'][2]['n']} 次。只作训练诊断，开发评分沿用原 50 Hz 流程。")
    f,(a,b)=start('短时控制能缓和冲击，撤去后能否继续走', '无设备    ·    左图为额外训练窗口中的配对均值    ·    右图为撤去动作改动后的 10 秒续走    ·    所有试验均从合法训练起点重放两次',1,2,7.4)
    for ax,labels,unit,pos in [(a,['A185','B61'],'前 40 ms 的平均垂直力（倍体重）',0),(b,['A185','B61'],'续走 10 秒且无硬违规（次）',1)]:
        for j,title in enumerate(['原动作','短时改动']):
            y=[v[['old','new'][j]][0] if not pos else v[['base','release'][j]]['valid'] for v in items]
            bars=ax.bar(np.arange(2)+.34*(j-.5),y,width=.31,color=[grey,green][j],label=title)
            ax.bar_label(bars,labels=([f'{q:.3f}' for q in y] if not pos else [str(n)+' / '+str(v['base']['n']) for n,v in zip(y,items)]),padding=4)
        ax.set_xticks([0,1],labels if pos else [k+'   '+str(v['n'])+' 对' for k,v in zip(labels,items)])
        ax.set_ylim(0,24 if pos else 1.58);ax.set_ylabel(unit);ax.grid(axis='y',alpha=.14);ax.legend(frameon=False,ncol=2,loc='upper right')
    a.axhline(r['human'][0],ls='--',color=blue,lw=1.4);a.text(.5,r['human'][0]+.025,'7 人均值 '+format(r['human'][0],'.3f'),ha='center',color=blue,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=1.9))
    save(f,root,'16_release','左图不包含无法成对测量的窗口。右图包含失败在内的全部试验。短时改善不能代替同一人体独立完成 24 个开发起点的检验。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-impact');figures(root,[diagnostics(t) for t in CASES])
        for t in ['cycle-A-00185','cycle-B-00067']:print(t,pilot(t)['qualified'])
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
