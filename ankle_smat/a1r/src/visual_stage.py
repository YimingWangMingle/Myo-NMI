from host_gate import require_worker
require_worker()
from charts import *
from movie import pick,segment,film
from judge import evaluate
BASE=Path('R0_baseline/trajectories')
groups=[('原 PPO','B','first-ppo'),('恢复','A','first-recovery'),('模仿','B','first-gait'),('联合','A','first-joint')]
def model(h,tag):
    return Path('servers',h,'output/candidates',tag)
def ablation(root):
    scores=[];rows=[read(BASE/'scores/2.json')];aligned=[]
    f,axes=start('四组匹配训练中的策略更新与稳定性','初始权重为第 56 段    ·    每组新增 253,952 步    ·    62 次完整 rollout    ·    只更新人体策略及价值网络',1,2,6.8)
    for j,(title,h,tag) in enumerate(groups):
        p=model(h,tag);q=read(p/'full/scores/2.json');rows.append(q)
        c=read(p/'config.json');aligned.append((c['seed'],c['parent'],c['steps']))
        logs=read(p/'history.json');assert len(logs)==62
        for ax,metric,title2 in zip(axes,['kl','falls'],['策略更新的平均 KL','每个 rollout 中的跌倒次数']):
            y=np.array([d[metric] for d in logs]);x=np.arange(1,len(logs)+1)*4096
            ax.plot(x,np.array([y[max(0,k-3):k+1].mean() for k in range(len(y))]),label=title+'  '+q['policy'][:7],lw=1.7,color=[grey,green,amber,blue][j])
            ax.set_xlabel('新增环境步');ax.set_ylabel(title2)
    assert len(set(aligned))==1
    axes[0].legend(frameon=False)
    save(f,root,'07_ppo','每点为最近至多四个 rollout 的移动均值。训练跌倒数受采样分布影响，验收使用独立的完整确定性开发回放。')
    f,axes=start('四组消融均未达到人体联合验收','各组独立评估 24 个开发起点    ·    走稳至少 22    ·    硬违规为零    ·    七项均须通过    ·    一组对应一份权重',1,3,6.6)
    for a,k,title,limit in zip(axes,['strict','hard','hits'],['严格走稳回合 / 24','硬违规回合 / 24','真人参考达标项 / 7'],[22,0,7]):
        vals=[r[k] for r in rows];rect=a.barh(np.arange(5),vals,color=['#AAC1D0',grey,green,amber,blue],height=.61)
        a.bar_label(rect,padding=3);a.axvline(limit,lw=1.2,ls='--',color=red);a.invert_yaxis()
        a.set_yticks(range(5),['第 56 段']+[q[0] for q in groups]);a.set_xlim(0,1.16*max(vals+[limit]));a.set_xlabel(title)
    save(f,root,'08_ablation','权重 SHA256 前七位    '+ '   /   '.join(q['policy'][:7] for q in rows)+'    ·    同一 Linux 栈，不同机器分别保留结果。')
def recovery(root):
    s=Path('servers/A/output/R1_audit');table0=[read(s/f'{i:02}.json') for i in range(96)]
    f,axes=start('训练起点体检与恢复示范','第 56 段    ·    96 个训练起点    ·    7 个初态违规单列    ·    12 个合法困难起点参与首轮搜索',1,2,6.8)
    a,b=axes
    for r in table0:
        color=red if not r['legal'] else amber if r['fall'] or r['first_violation'] is not None else blue
        a.scatter(r['v'][0],r['support'][2],s=29,color=color,alpha=.8)
    a.set_xlabel('初始质心前向速度（m/s）');a.set_ylabel('质心相对支撑脚跟的高度（m）')
    c=Path('servers/A/output/R1_search')
    for i in read(c/'summary.json')['meta']['hard']:
        r=read(c/f'proof-{i:02}.json');x=np.arange(1,len(r['search'])+1)
        b.plot(x,[q['clean']/64 for q in r['search']],color=green if r['accepted'] else red,lw=1.1,alpha=.8)
    b.set_xlabel('逐段搜索轮次（每 4 轮扩展时域）');b.set_ylabel('当前时域无跌倒、无超限候选占比')
    save(f,root,'09_teachers','左图红色为初态越界，黄色为合法困难起点。右图绿色为交回原策略后保持至 10 秒的教师，红色为搜索仍受限。')
def study(root,which='R1'):
    a=which=='R1'
    selected=[groups[1],groups[3]] if a else [groups[0],groups[2]]
    items=[('第 56 段',2,BASE)]+[(n,2,model(h,k)/'full') for n,h,k in selected]
    panels(root,items,which+'   首轮')
    ablation(root)
    if a:recovery(root)
def videos(root,which='R1'):
    if which=='R1':
        p0=BASE;p1=model('A','first-joint')/'full'
        rows=[readtrack(p1,2,i) for i in range(24)]
        candidates=[r['index'] for r in rows if r['strict'] and readtrack(p0,2,r['index'])['first5']]
        if candidates:
            i=min(candidates,key=lambda j:readtrack(p0,2,j)['elapsed_s'])
            seq=[segment(p0,2,i,'原策略起步失败',0,5,5,True),segment(p1,2,i,'联合训练后自主恢复',0,2,5,True),segment(p1,2,i,'自主控制稳态片段',18,6)]
        else:
            i=pick([(2,p0),(2,p1)]);seq=[segment(p0,2,i,'原策略',0,5),segment(p1,2,i,'联合训练',0,5)]
        f=min([r for r in rows if r['fall']],key=lambda r:r['elapsed_s'])
        seq.append(segment(p1,2,f['index'],'联合训练仍失败',0,3,5,True))
        method='Earliest baseline early fall now strict, then earliest remaining fall'
    else:
        p0=BASE;p1=model('B','first-gait')/'full'
        i=pick([(2,p0),(2,p1)])
        seq=[segment(p0,2,i,'原策略',15,7),segment(p1,2,i,'步态模仿后',15,7),segment(p1,2,i,'触地慢放',18,2,5)]
        method='Closest common completed start to per-condition medians'
    data=film(root/'videos'/f'{which}.mp4',seq,which+'  首轮对照')
    data['selection']=method;put(root/'videos/manifest.json',dict(videos=[data]))
if __name__=='__main__':
    w=sys.argv[1];assert w in ['R1','R2']
    root=Path('R1_recovery' if w=='R1' else 'R2_gait')
    if sys.argv[2]=='movie':videos(root,w)
    else:study(root,w)
