"""Independent Mac diagnosis and meeting cut for an intact human network."""
from host_gate import require_worker
require_worker()
from visual_stage import *
from selector import *
def paths(h):
    if h=='B':n=['cycle-B-00006','cycle-B-00007']
    elif h=='A':n=['cycle-A-00002','cycle-A-00008']
    else:raise ValueError(h)
    parents=[model(h,name) for name in n]
    for p in parents:
        assert sha(p/'latest.npz')==read(p/'full/result.json')['sha']
        assert read(Path('logs',f'{h}-candidates-{p.name}-sync.json'))['verified']
    assert sha(parents[0]/'latest.pt')==read(parents[1]/'trained.json')['lineage']
    root=Path('R1_recovery' if h=='A' else 'R2_gait')/'round03'
    return root,parents
def demo(h):
    root,src=paths(h);a,b=[p/'full' for p in src]
    q=root/'videos';dest=q/'meeting.mp4'
    if (q/'manifest.json').exists():
        assert read(q/'manifest.json')['videos'][0]['sha256']==sha(dest);return
    i=pick([(2,a),(2,b)])
    sections=[segment(p,2,i,t,12,4) for p,t in [(a,'父策略'),(b,'学生独立回放')]]
    passed=[j for j in range(24) if readtrack(b,2,j)['strict'] and not readtrack(a,2,j)['strict']]
    if passed:
        j=min(passed,key=lambda j:(readtrack(a,2,j)['elapsed_s'],j))
        sections.extend([segment(p,2,j,t,0,2,3) for p,t in [(a,'训练前  ·  同起点慢放'),(b,'训练后  ·  同起点慢放')]])
    fail=min((readtrack(b,2,j) for j in range(24) if readtrack(b,2,j)['fall']),key=lambda r:r['elapsed_s'])
    sections.append(segment(b,2,fail['index'],'仍然失败  ·  全段慢放',0,3,5,True))
    rec=film(dest,sections,'R1  恢复示范补齐' if h=='A' else 'R2  整步周期训练')
    rec['selection']+=' Paired gains ordered by shortest original duration, then index. Final failure shown in slow motion.'
    put(dest.with_suffix('.json'),rec);put(q/'manifest.json',dict(videos=[rec]))
def charts(h):
    root,src=paths(h)
    panels(root,[('父策略',2,src[0]/'full'),('学生',2,src[1]/'full')],'恢复样本覆盖' if h=='A' else '整步周期')
    if h=='B':
        items=[('6e510f52','第 56 段',grey),('b97b0f1f','载荷对照',green),('1ee89a95','整步优化',blue)]
        f,axes=start('膝盖承重时仍接近伸直','诊断用训练起点 0 至 4    ·    无设备    ·    仅收录走满 12.8 秒且踝角合规的完整周期    ·    按同侧触地归一',2,2,8.9)
        for digest,title,col in items:
            t=read('logs/torque-'+digest+'.json')
            assert t['archive']==sha('logs/torque-'+digest+'.npz')
            for a,field,y in zip(axes,['knee','vertical','quadriceps','hamstrings'],['膝屈曲角（度）','全足垂直力（BW）','股四头肌力矩（N·m）','腘绳肌群力矩（N·m）']):
                a.plot(t['mean'][field],lw=2,color=col,label=f"{title}   {digest}   {t['cycles']} 个周期")
                a.axvspan(0,40,alpha=.09,color=amber);a.set_ylabel(y);a.set_xlim(0,100)
        for a in axes[2:]:a.set_xlabel('完整步态周期（%）')
        axes[0].legend(frameon=False,fontsize=9,loc='upper left')
        save(f,root,'12_torque','浅橙色为周期前 40%。力矩由执行器力与瞬时力臂相乘并加总，正值表示伸膝。此图为 Mac 训练起点诊断，不参与 Linux 评分。')
    else:
        f,(a,b)=start('示范覆盖补齐后的起步风险','两个无设备策略    ·    同一父链    ·    24 个开发起点    ·    每个物理步检查原始双侧限位',1,2,6.7)
        for ax,idx in zip([a,b],[8,9]):
            for p,c in zip(src,[grey,blue]):
                with np.load(p/f'full/2-{idx:02}.npz') as z:
                    q=z['physics'][:,:,1];u=np.rad2deg(np.min(np.minimum(q+1.134,.349-q),axis=1));x=(np.arange(len(u))+1)/1200
                    ax.plot(x,u,color=c,label=sha(p/'latest.npz')[:8],lw=1.5)
            ax.axhline(0,color=red,ls='--');ax.set_xlabel('时间（秒）');ax.set_ylabel('左右踝最小余量（度）');ax.set_title(f'开发起点 {idx:02}');ax.legend(frameon=False)
        save(f,root,'12_onset','展示父策略最早跌倒的两个起点。曲线至真实终止时刻。负余量表示越界，任何一次越界都会阻止验收。')
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:] == ['videos']:demo(h)
        elif sys.argv[1:]==['charts']:charts(h)
        else:raise SystemExit(2)
