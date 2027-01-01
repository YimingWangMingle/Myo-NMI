"""Meeting clips from immutable evaluation archives, without teacher intervention."""
from host_gate import require_worker
require_worker()
from visual_stage import *
records={'A':('R1_recovery','bare-A-00020','cycle-A-00002','起步保持训练'),'B':('R2_gait','bare-B-00005','cycle-B-00001','落地示范迁移')}
def source(h):
    phase,one,two,method=records[h];root=Path(phase,'round02')
    result=[model(h,k) for k in [one,two]]
    for k,p in zip([one,two],result,strict=True):
        assert read(Path('logs',f'{h}-candidates-{k}-sync.json'))['verified']
        assert sha(p/'latest.npz')==read(p/'full/scores/2.json')['policy']
    assert read(result[1]/'trained.json')['lineage']==sha(result[0]/'latest.pt')
    return method,root,result
def clips(h):
    method,root,folders=source(h)
    a,b=[p/'full' for p in folders]
    i=pick([(2,a),(2,b)])
    seq=[segment(a,2,i,'训练前  ·  父策略',14,5),segment(b,2,i,'训练后  ·  学生自主行走',14,5)]
    f=min([readtrack(b,2,k) for k in range(24) if readtrack(b,2,k)['fall']],key=lambda r:r['elapsed_s'])
    seq.append(segment(b,2,f['index'],'学生失败回放',0,3,4,True))
    vid=root/'videos'
    if (vid/'manifest.json').exists():
        old=read(vid/'manifest.json')['videos'][0];assert old['sha256']==sha(vid/old['name']);return
    result=film(vid/'comparison.mp4',seq,records[h][0][:2]+'  '+method)
    put(vid/'manifest.json',dict(videos=[result]))
if __name__=='__main__':
    for h in 'AB':clips(h)

def trials():
    rows=[]
    for h in 'AB':
        for p in Path('servers',h,'output/registry').glob('*.json'):
            r=read(p)
            if r['cid']==2 and r['time']<1798639040:rows.append(r)
    rows.sort(key=lambda r:r['time'])
    assert len(rows)==42 and not any(r['score']['passed'] for r in rows)
    return rows
def history(root,rows):
    f,ax=start('42 份冻结人体策略的独立回放结果','无设备    ·    每份 24 个开发起点    ·    按训练完成时间排序    ·    A 机 31 份，B 机 11 份    ·    分支之间有回滚',2,2,8.6)
    x=np.arange(1,len(rows)+1)
    for i,(field,title,tol) in enumerate([('strict','严格走稳（回合 / 24）',22),('hard','硬违规（回合 / 24）',0),('hits','真人步态通过项（项 / 7）',7),('median','垂直力误差（BW）',P['tol'][3])]):
        y=np.array([r['score'][field] for r in rows])
        if field=='median':y=y[:,3]
        a=ax[i]
        for h,c,m in [('A',blue,'o'),('B',amber,'D')]:
            ids=[j for j,r in enumerate(rows) if r['host']==h]
            a.scatter(x[ids],y[ids],color=c,s=30,marker=m,label=h+' 机',zorder=3)
        a.axhline(tol,lw=1.35,color=green,ls='--');a.set_ylabel(title);a.grid(axis='y',alpha=.2)
        if i>=2:a.set_xlabel('按时间排序的候选编号')
    ax[0].legend(ncol=2,loc='lower left',frameon=False)
    save(f,root,'10_search','虚线为原始验收阈值。四个图的同一横坐标对应同一份权重。每份策略新增 253,952 步，只有其父链上的步骤由该策略继承。')
def plot_experiment(h):
    method,root,folders=source(h)
    panels(root,[('父策略',2,folders[0]/'full'),('学生',2,folders[1]/'full')],method)
    history(root,trials())
    if h=='A':
        p=Path('servers/A/output/R1_rolling')
        f,(a,b)=start('训练起点 53 可以恢复，仍需检验学生泛化','无设备    ·    父策略 cb983545    ·    同一训练初态    ·    前 0.6 秒演示动作，随后原策略独立行走至 10 秒',1,2,6.4)
        for name,c,tag in [('control',red,'不加残差'),('check',blue,'滚动搜索示范')]:
            with np.load(p/(name+'-53.npz')) as z:
                x=(np.arange(len(z['margin']))+1)/50
                for ax in [a,b]:ax.plot(x[:50],np.degrees(z['margin'][:50]),color=c,label=tag,lw=2.2) if ax==a else ax.plot(x,np.degrees(z['margin']),color=c,lw=1.6)
        a.legend(frameon=False,loc='upper right')
        for ax in [a,b]:
            ax.axhline(0,color=red,ls='--',lw=.9);ax.axvline(.6,color=grey,ls=':',lw=1)
            ax.set_xlabel('起步时间（秒）');ax.set_ylabel('每 20 ms 内最小踝角余量（度）')
        save(f,root,'11_paired','左侧放大首秒，右侧为全程。无残差对照在第 13 个控制间隔内越界，诊断随即停止。演示不参与开发集计分。')
    else:
        p=Path('servers/B/output/R2_landing')
        rr=[read(p/(x+'.json')) for x in read(p/'summary.json')['accepted']]
        f,axes=start('局部落地示范改善，学生未保住全程步态','20 个训练触地事件    ·    单侧触地起约 0.3 秒    ·    第 56 段原策略与局部肌肉动作残差的同起点比较',1,3,6.5)
        for j,a in enumerate(axes):
            q=np.array([[r[k]['components'][j] for k in ['baseline','proof']] for r in rr])
            for vals in q:a.plot([0,1],vals,color=grey,lw=1,alpha=.30)
            avg=np.median(q,axis=0);a.plot([0,1],avg,color=green,marker='o',lw=3)
            a.set_xticks([0,1],['原策略','示范']);a.set_xlim(-.25,1.25)
            a.set_title(['垂直力 RMSE（BW）','膝角 RMSE（度）','最大垂直力（BW）'][j],fontsize=12)
            for k in range(2):a.annotate(f'{avg[k]:.3f}',(k,avg[k]),xytext=(0,10),textcoords='offset points',ha='center',color=green)
        save(f,root,'11_paired','粗线为 20 个事件的中位数，细线是各配对事件。局部训练目标与开发集 10 至 90 秒完整周期指标的定义不同。')
