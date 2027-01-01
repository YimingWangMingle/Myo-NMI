"""Safety and motion comparison, preserving the two development falls and the low-force negative result."""
from host_gate import require_worker
require_worker()
from visual_stage import *
def pair(h):
    if h=='A':names=[47,49];stage='R1_recovery';label='R1  稳定性与踝角验收'
    elif h=='B':names=[10,19];stage='R2_gait';label='R2  整步周期力曲线'
    else:raise ValueError(h)
    ps=[]
    for idx in names:
        name=f'cycle-{h}-{idx:05}';p=model(h,name);ps.append(p)
        r=read(f'logs/{h}-candidates-{name}-sync.json')
        assert r['verified'] and r['files']['latest.npz']==sha(p/'latest.npz')
    assert read(ps[-1]/'trained.json')['lineage']==sha(ps[0]/'latest.pt')
    return Path(stage,'round06'),ps,label
def video(h):
    root,ps,tag=pair(h);p,q=[f/'full' for f in ps];i=pick([(2,p),(2,q)])
    dst=root/'videos';file=dst/'comparison.mp4'
    if (dst/'manifest.json').exists():assert sha(file)==read(dst/'manifest.json')['videos'][0]['sha256'];return
    scenes=[segment(p,2,i,'父策略  ·  自主行走',11,5),segment(q,2,i,'学生策略  ·  自主行走',11,5)]
    faults=[readtrack(q,2,k) for k in range(24) if readtrack(q,2,k)['fall']]
    if faults:
        j=min(faults,key=lambda t:t['elapsed_s'])['index']
        scenes.extend([segment(p,2,j,'父策略  ·  同起点慢放',0,2,4),segment(q,2,j,'学生策略  ·  失败慢放',0,2,4)])
    result=film(file,scenes,tag)
    result['selection']+=' Untrimmed earliest student fall and same start under the frozen parent.'
    put(file.with_suffix('.json'),result);put(dst/'manifest.json',dict(videos=[result]))
def charts(h):
    root,ps,tag=pair(h)
    panels(root,[('父策略',2,ps[0]/'full'),('学生',2,ps[1]/'full')],tag)
    if h=='A':
        f,(a,b)=start('起步训练覆盖增加，正式步态仍有四项超差','左图为本组 PPO 训练中已结束的回合    ·    右图为 24 个无设备开发起点的 90 秒独立回放    ·    模型按时间排列',1,2,7.1)
        ids=[37,40,42,43,47,49]
        coverage=[];regular=[];r=[]
        for n in ids:
            p=model('A',f'cycle-A-{n:05}')
            ends=[e for t in read(p/'history.json') for e in t['train_ends']]
            hard=read(p/'config.json')['difficult']
            first=sum(int(e[0] in hard) for e in ends)
            coverage.append(first);regular.append(len(ends)-first)
            r.append(read(p/'full/scores/2.json'))
        x=np.arange(len(ids))
        a.bar(x,coverage,label='合法困难起点',color=blue)
        upper=a.bar(x,regular,bottom=coverage,label='普通训练起点',color='#A5C9D9')
        a.bar_label(upper,labels=[str(t+u) for t,u in zip(coverage,regular)],padding=4)
        a.set_ylim(0,max(t+u for t,u in zip(coverage,regular))*1.25)
        a.set_ylabel('已结束训练回合数');a.legend(loc='upper left',frameon=False)
        a.set_title('每组 253,952 个新 PPO 环境步',loc='left')
        b.axhline(22,ls='--',lw=1.5,color=ink,label='走稳门槛 22')
        b.plot(x,[t['strict'] for t in r],marker='o',lw=2,color=green,label='严格走稳')
        b.plot(x,[t['hard'] for t in r],marker='s',lw=2,color=red,label='硬违规')
        b.set_ylabel('开发回合数 / 24');b.set_ylim(-2,25)
        b.set_title('每份候选单独统计',loc='left');b.legend(loc='center right',frameon=False)
        for ax in (a,b):ax.set_xticks(x,[f'A{i}' for i in ids])
        save(f,root,'15_training','A49 的四路训练在 5 秒截断，另两路 30 秒、两路 90 秒。只改变训练起步覆盖，开发集走稳和硬约束的定义保持不变。')
    else:
        f,(a,b)=start('垂直力误差降低伴随更多跌倒与越界','无设备    ·    每个模型独立回放 24 起点    ·    按严格通过回合的较差侧误差中位数比较    ·    两台机器分开记录',1,2,7.1)
        ids=[('B',10),('A',26),('B',17),('B',18),('B',19)]
        z=[read(model(s,f'cycle-{s}-{i:05}')/'full/scores/2.json') for s,i in ids];x=np.arange(len(ids))
        a.axhline(z[0]['tol'][3],lw=1.4,ls='--',color=red,label='通过上限')
        bars=a.bar(x,[t['median'][3] for t in z],width=.59,color=blue)
        a.bar_label(bars,fmt='%.3f',padding=3);a.set_ylim(0,.47);a.legend(frameon=False)
        a.set_ylabel('垂直反力误差（BW）')
        a.set_title('从有符号整周期误差估计动作变化方向',loc='left')
        for j,key,label,col in [(0,'strict','严格走稳',green),(1,'hard','硬违规',red)]:
            bars=b.bar(x+(j-.5)*.32,[t[key] for t in z],width=.31,color=col,label=label)
            b.bar_label(bars,padding=4)
        b.set_title('B19 的五个硬违规回合均计入判定',loc='left')
        b.legend(frameon=False,ncol=2);b.set_ylim(0,25);b.set_ylabel('开发回合数 / 24')
        for ax in (a,b):ax.set_xticks(x,[s+str(i) for s,i in ids])
        save(f,root,'15_wave','B10 是 B19 的直接父策略。其余策略用于观察训练过程中不同误差的变化。没有使用最优时间平移或重新对齐触地事件。')
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        else:raise SystemExit(2)
