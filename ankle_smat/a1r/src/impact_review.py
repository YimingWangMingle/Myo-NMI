"""Direct parent and child comparisons, with intervention costs and an uncut failed trial."""
from host_gate import require_worker
require_worker()
from visual_stage import *
def pair(h):
    if h=='A':src=[('A','cycle-A-00023'),('A','cycle-A-00030')];stage='R1_recovery';label='R1  起步踝角恢复'
    elif h=='B':src=[('B','cycle-B-00004'),('A','cycle-A-00026')];stage='R2_gait';label='R2  落地与步频'
    else:raise ValueError(h)
    ps=[]
    for host,tag in src:
        folder=model(host,tag);ps.append(folder)
        stamp=read('logs/'+host+'-candidates-'+tag+'-sync.json')
        assert stamp['verified'] and stamp['files']['latest.npz']==sha(folder/'latest.npz')
    assert read(ps[-1]/'trained.json')['lineage']==sha(ps[0]/'latest.pt')
    return Path(stage,'round04'),ps,label
def video(h):
    root,ps,tag=pair(h);p,q=[f/'full' for f in ps];i=pick([(2,p),(2,q)])
    dst=root/'videos';file=dst/'comparison.mp4'
    if (dst/'manifest.json').exists():assert sha(file)==read(dst/'manifest.json')['videos'][0]['sha256'];return
    records=[segment(p,2,i,'训练前  ·  父策略',11,5),segment(q,2,i,'训练后  ·  学生独立行走',11,5)]
    failures=[readtrack(q,2,k) for k in range(24) if readtrack(q,2,k)['fall']]
    j=min(failures,key=lambda t:t['elapsed_s'])['index']
    records.extend([segment(p,2,j,'父策略  ·  同起点慢放',0,2,4),segment(q,2,j,'学生  ·  失败慢放',0,2,4)])
    result=film(file,records,tag)
    result['selection']+=' Earliest observed fall for the student. Replay both parents and students at that exact start.'
    put(file.with_suffix('.json'),result);put(dst/'manifest.json',dict(videos=[result]))
def charts(h):
    root,ps,tag=pair(h)
    panels(root,[('父策略',2,ps[0]/'full'),('学生',2,ps[1]/'full')],tag)
    if h=='A':
        f,axes=start('训练起点恢复与普通步态保持','12 个合法困难起点与 10 个普通训练起点分别计数    ·    10 秒训练库内复核    ·    无设备    ·    每组对应一份人体权重',1,2,7.2)
        for a,name in zip(axes,['cycle-A-00029','cycle-A-00030']):
            x=model('A',name)
            raw=read(x/'search/summary.json');rows=raw['validation']
            points=np.array([[q['hard']['ok'],q['retention'],q['hard']['hard']] for q in rows])
            c=a.scatter(points[:,0],points[:,1],s=100,c=points[:,2],cmap='OrRd',edgecolors='#795340',vmin=0,vmax=12)
            for j,mark,txt,col in [(0,'s','进入搜索前',blue),(raw['selected'],'o','进入 PPO 的候选',green)]:
                a.scatter(*points[j,:2],s=220 if not j else 280,marker=mark,facecolors='none',edgecolors=col,label=txt,lw=2.1)
            a.set_ylim(-.6,10.6);a.set_xlim(-.6,12.6)
            a.set_xlabel('走满且可提取周期的困难起点数 / 12');a.set_ylabel('普通起点通过训练筛查数 / 10')
            a.set_title(name+'   ·   父策略 '+raw['parent'][:8],loc='left',fontsize=12)
            a.legend(frameon=False,loc='lower right',fontsize=9)
            f.colorbar(c,ax=a,fraction=.04,label='困难起点越界数')
        save(f,root,'13_ordinary','同一训练起点库中，须保住普通步态和困难起点表现。圈与方框重合表示回退。随后另采集 PPO 批次。此图不用于开发验收。')
    else:
        t=read('logs/torque-d365ac49.json');b=read('logs/torque-6e510f52.json')
        f,axes=start('落地时膝盖开始弯曲，垂直力仍然偏高','5 个训练起点    ·    Mac 独立诊断    ·    仅用走满 12.8 秒且不越界的轨迹    ·    7 人开发参考与训练共享',1,2,6.8)
        for a,key,title,j in zip(axes,['knee','vertical'],['承重期膝屈角（度）','全足垂直力（BW）'],[1,3]):
            a.plot(np.mean(target()['curves'][:,j],0),color=ink,ls='--',label='真人参考均值')
            for r,name,color in [(b,'第 56 段 6e510f52',grey),(t,'落地分支 d365ac49',green)]:
                a.plot(r['mean'][key],label=f"{name}  ·  {r['cycles']} 周期",c=color,lw=2.)
            a.set_xlim(0,40);a.set_xlabel('完整周期中的位置（%）');a.set_ylabel(title);a.legend(frameon=False,fontsize=9)
        save(f,root,'13_load','模拟曲线为原始训练信号的周期平均，用于判断触地后的趋势。开发评价仍使用原全精度滤波、完整周期和较差侧规则。')
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        else:raise SystemExit(2)
