"""Mac diagnostic and paired development replay for parent-specific recovery practice and bilateral credit."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('renew_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  重新生成恢复示范'),'B':('R2_gait','R2  双脚换重与屈膝')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('renew_') and r['score']['ratio']]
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
    return Path(stage,'round15'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00134','cycle-A-00136','cycle-B-00043']
def diagnostics():
    from refresh_fit import fresh_samples,pick,card
    tests=[]
    for tag in CASES:
        p=model(tag[6],tag)/'latest.npz'
        d=read('logs/refresh-'+tag+'.json')
        assert d['platform']=='Mac' and d['split']=='train' and d['source']==sha('src/recovery_replay.py') and d['policy']==sha(p)
        assert len(d['records'])==24 and len(d['hard'])==12
        def count(k):return sum(x['valid'] for x in d['records'][k::2])
        tests.append(dict(name=short(tag),parent=count(0),reuse=count(1),physical=d['physical']))
    tag=CASES[1];dest=Path('logs','fit-'+tag);d=read(dest/'summary.json')
    assert d['meta']['parent']==sha(model('A',tag)/'latest.npz') and len(d['records'])==23
    fresh_samples(dest,'bare')
    fit=read(Path('logs','head-'+tag,'summary.json'));assert fit['spec']['teacher']==sha(dest/'summary.json')
    assert fit['spec']['code']==sha('src/refresh_fit.py') and fit['spec']['parent']==d['meta']['parent']
    assert [card(rows,fit['spec']['hard']) for rows in fit['rows']]==fit['results'] and pick(fit['results'])==fit['selected']
    costs=[]
    for tag in (CASES[2],CASES[0]):
        a=read(Path('logs','credit-'+tag,'diagnosis.json'))
        assert a['split']=='train' and a['platform']=='Mac' and a['cost']==sha('src/load_credit.py')
        assert len(a['raw'])==16 and a['parent']==sha(model(tag[6],tag)/'latest.npz')
        assert len(a['saturation'])==a['n'] and sum(r['valid'] for r in a['raw'])==a['n']
        v=np.array([r['rms'] for r in a['contacts']])
        n,m=np.sum(a['saturation'],0)[1:]
        costs.append(dict(name=short(tag),n=a['n'],events=len(v),sat=int(n),total=int(m),ratio=n/m,averages=v.mean(0),physical=a['physical']))
    steps=sum(x['physical'] for x in tests+costs)+fit['physical_steps']+d['physical_steps']
    return tests,d,fit,costs,steps
def profiles(root):
    tests,d,h,costs,steps=diagnostics()
    f,(ax,b)=start('旧恢复示范对三份人体策略的作用不同','Mac 训练库    ·    每组 12 个困难起点，各走 10 秒    ·    教师只参与短时引导    ·    右图为移除引导后的同批训练起点复查',1,2,7.35)
    for j,key,col,lab in [(0,'parent',blue,'人体自主'),(1,'reuse',grey,'套用旧残差')]:
        rect=ax.bar(np.arange(3)+(j-.5)*.38,[r[key] for r in tests],width=.34,label=lab,color=col)
        ax.bar_label(rect,padding=4)
    ax.set_ylim(0,13);ax.set_xticks(range(3),[v['name'] for v in tests]);ax.set_ylabel('通过训练复查的例数 / 12')
    ax.legend(frameon=False,ncol=2,loc='upper center');ax.set_title('旧残差与原策略的配对结果',loc='left')
    u=np.arange(len(h['results']))
    for key,col,lab in [('good',green,'普通起点'),('difficult',blue,'困难起点'),('violations',red,'合计越界')]:
        b.plot(u,[x[key] for x in h['results']],marker='o',lw=1.9,label=lab,color=col)
    b.axvline(h['selected'],ls='--',lw=1,color=ink)
    b.set_title('A136 人体输出层拟合',loc='left');b.set_ylim(-.4,14.5)
    b.set_xticks(u);b.set_xlabel('拟合编号（0 为原模型，虚线为选中结果）')
    b.set_ylabel('各组通过例数 / 12，合计越界例数 / 24')
    b.legend(frameon=False,ncol=3,loc='upper center',fontsize=10)
    for x in [ax,b]:x.grid(axis='y',alpha=.14)
    save(f,root,'15_refresh','右图普通起点另取 12 例。所有结果只用于训练方法选择，没有进入开发集判分。完整验收仍需单一人体在 24 个开发起点连续行走。')
def fatigue(root):
    _,d,h,costs,_=diagnostics()
    f,(ax,b)=start('恢复示范的介入时长与换重期的误差','Mac 诊断    ·    左图为 A136 的 6 个新增恢复示范    ·    右图来自每个模型 16 个普通训练起点中的合格样本',1,2,7.25)
    rows=[r for r in d['records'] if r['index'] in d['difficult']]
    idx=np.arange(len(rows));x=np.array([r['handoff_s'] for r in rows])
    ax.barh(idx,x,color=amber,label='残差引导');ax.barh(idx,10-x,left=x,color=green,label='交回人体')
    ax.set_yticks(idx,[f"训练 {r['index']:02}" for r in rows]);ax.invert_yaxis()
    ax.set_xlim(0,10);ax.set_ylim(len(x)-.3,-1.55)
    ax.legend(frameon=False,loc='upper right',ncol=2)
    ax.set_xlabel('模拟时间（秒）');ax.set_title('按当前人体重搜，随后自主续走',loc='left')
    for i,r in enumerate(rows):ax.text(x[i]+.14,i,f'{x[i]:.1f} 秒',color='white',va='center')
    for j,row in enumerate(costs):
        z=b.bar(np.arange(3)+(j-.5)*.37,row['averages'],width=.34,color=[blue,green][j],label=f"{row['name']}   {row['n']}/16 例 · {row['events']} 次")
        b.bar_label(z,fmt='%.2f',padding=3)
    b.set_xticks(range(3),['前脚承重','后脚卸载','前腿膝角'])
    b.set_ylim(0,b.get_ylim()[1]*1.33);b.grid(axis='y',alpha=.15)
    b.set_title('前脚触地后的双侧误差',loc='left');b.set_ylabel('各窗口 RMSE 与容差之比的均值')
    b.legend(frameon=False,loc='upper center')
    save(f,root,'16_credit','每个窗口从原触地确认帧开始，最多 13 个控制帧。后脚以半周期为目标位置，只用于训练。左图每个示范都另做一次完全相同初态的复放。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    profiles(root);fatigue(root)
    from trace_review import charts_transfer
    charts_transfer(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-renew');profiles(root);fatigue(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
