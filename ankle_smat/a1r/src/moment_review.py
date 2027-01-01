"""Audit the measured contact moment and extension stop, then show independent frozen development trials."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('moment_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  承重与恢复'),'B':('R2_gait','R2  地面力与膝关节力矩')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('moment_') and r['score']['ratio']]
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
    return Path(stage,'round18'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00154','cycle-B-00055']
def roots(tag):return [Path('logs','gain-'+tag),Path('logs','muscle-'+tag)]
def diagnostics(tag):
    g,d=roots(tag)
    paths=[g/'summary.json',d/'summary.json',d/'budget.json',d/'foot.json',d/'directions.json']
    a,b,c,e,f=[read(p) for p in paths]
    for v,src in zip([a,b,c,e,f],['yield_profile','knee_feedback','limit_budget','foot_moment','moment_probe']):
        assert v['source']==sha('src/'+src+'.py') and not v['ppo'] and v['split']=='train' and v['tag']==tag
        assert v['policy']==sha(model(tag[6],tag)/'latest.npz')
    assert a['trials']==sha(g/'basis.npz') and b['trials']==sha(d/'basis.npz') and b['definition']==a['source']
    assert c['signals']==sha(d/'budget.npz') and c['input']==sha(paths[1])
    assert e['data']==sha(d/'foot.npz') and e['ref']==sha(paths[2]) and f['foot']==sha(paths[3]) and f['archive']==sha(d/'probe.npz')
    assert a['build']==b['build'] and not set(a['build'])&set(a['ids']+b['ids']) and set(f['ids'])<=set(b['ids'])
    assert len(a['profiles'])==67 and len(b['profiles'])==len(f['results'])==41
    assert all(q['split']=='train' and q['ok'] for q in e['checks']) and [x['i'] for x in e['checks']]==c['matched']
    for v in (a,b):
        for item in v['profiles']:
            assert [r['i'] for r in item['all']]==v['ids']
            assert item['valid']==sum(r['ok'] for r in item['all']) and all(r['split']=='train' for r in item['all'])
    traces=[]
    with np.load(d/'budget.npz') as z:
        for name,p in zip(('base','inhibited'),c['phases']):
            w=z[name];u=w[(w[:,0]>=.25)&(w[:,0]<.46),1:]
            np.testing.assert_allclose(u.mean(0)[:6],[p[2][k] for k in ('angle','limit','ground','other','free','net')])
            assert len(u)==p[2]['n']
            vals=[]
            for start in np.arange(50)/50.:
                y=w[(w[:,0]>=start)&(w[:,0]<start+.02),1:]
                assert len(y)
                vals.append([np.mean(y[:,0]),np.mean(abs(y[:,1])),np.mean(y[:,27])])
            traces.append(vals)
    forward=e['profiles'][2]
    with np.load(d/'foot.npz') as z:
        w=z['wave']
        np.testing.assert_allclose(w[(w[:,0]>=.25)&(w[:,0]<.46),1:].mean(0),forward['average'])
    opts=[]
    for index,case in enumerate(f['results']):
        q=case['summary']
        assert q['valid']==sum(r['ok'] for r in case['rows'])
        assert [r['i'] for r in case['rows']]==f['ids'] and all(r['split']=='train' for r in case['rows'])
        if q['valid']>=3:opts.append(dict(index=index,summary=q,knee=case['knee']))
    return dict(parent=short(tag),physical=sum(v['physical'] for v in (a,b,c,e,f)),matched=len(c['matched']),motion=forward,
        base=c['phases'][0][2],inhibited=c['phases'][1][2],timecourse=traces,profiles=opts,extreme=min(opts,key=lambda r:r['knee'][0]))
def figures(root,items):
    f,axes=start('减少股直肌兴奋后，膝关节仍在承重中段接近伸直','Mac    ·    同一训练起点的两次试走均完成 11 秒才配对    ·    落脚后第 25% 至 46% 的周期为灰色区间    ·    每 20 毫秒采样',1,2,7.3)
    for ax,r in zip(axes,items):
        ax.set_title(f"{r['parent']}    {r['matched']}/8 个训练起点配对",loc='left')
        ax.axvspan(25,46,alpha=.11,color=grey)
        for data,color,name in zip(r['timecourse'],(blue,green),('原策略','降低股直肌兴奋')):
            ax.plot(np.arange(1,100,2),np.array(data)[:,1],color=color,label=name,lw=2.2)
        ax.set_ylabel('膝关节限位反力矩绝对值（N·m）');ax.set_xlabel('同侧落脚至下次落脚（%）')
        ax.set_xlim(0,100);ax.set_ylim(0,max(75.,1.22*max(np.max(np.array(j)[:,1]) for j in r['timecourse'])))
        ax.legend(frameon=False,fontsize=10,ncol=2,loc='upper center');ax.grid(axis='y',alpha=.13)
    save(f,root,'15_stop','通过修改人体网络参数降低股直肌兴奋，不改膝关节参数。两腿合并按周期分箱。图中力矩为模型自有限位反力，单独出现不代表原开发判据的硬违规。')
    f,axes=start('地面力对伸膝的贡献主要来自垂直分量','Mac    ·    同侧步态周期的 25% 至 46%    ·    原始人体自主行走    ·    从世界坐标下的足底接触力重建膝关节力矩',1,2,7.25)
    for ax,r in zip(axes,items):
        q=r['motion'];v=q['average'];ax.set_title(f"{r['parent']}    {q['count']} 个单侧采样点",loc='left')
        bars=ax.bar(np.arange(4),[v[2],v[0],v[1],-v[9]],width=.6,color=[blue,green,grey,red])
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=11)
        ax.set_xticks(range(4),['垂直力','前后向力','侧向力','伸膝限位'])
        ax.axhline(0.,lw=.9,color=grey);ax.set_ylabel('膝关节力矩（N·m，伸膝为正）')
        ax.set_ylim(-65.,65.);ax.grid(axis='y',alpha=.12)
        ax.text(.05,.11,f"垂直力等效力臂  {q['vertical_arm_mm']:.1f} mm",fontsize=11,color=blue,transform=ax.transAxes)
    save(f,root,'16_moment','前三项为各方向地面力的贡献，右侧为限位反力矩。此图未列肌肉和惯性等其他项，各柱不要求相加为零。分量已与完整接触约束投影核对。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-moment');figures(root,[diagnostics(t) for t in CASES])
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
