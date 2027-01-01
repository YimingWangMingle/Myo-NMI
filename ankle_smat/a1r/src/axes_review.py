"""Double support, contact mesh distance and projected muscle leverage. No use by the learner."""
from host_gate import require_worker
require_worker()
from visual_stage import *
from saturation_review import short
import saturation_review as reports
def pair(h):
    stage,label={'A':('R1_recovery','R1  稳定行走与冲击'),'B':('R2_gait','R2  脚尖离地与触地')}[h]
    names={'A':['cycle-A-00079','cycle-A-00083'],'B':['cycle-B-00027','cycle-B-00032']}[h]
    ps=[]
    for tag in names:
        p=model(tag[6],tag);r=read(f'logs/{tag[6]}-candidates-{tag}-sync.json')
        assert r['verified'] and sha(p/'latest.npz')==r['files']['latest.npz'] and sha(p/'latest.pt')==r['files']['latest.pt']
        ps.append(p)
    assert read(ps[1]/'config.json')['parent']==sha(ps[0]/'latest.pt')
    return Path(stage,'round08'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)
def aliases():
    return ['cycle-A-00079','cycle-A-00083','cycle-B-00027']
def recontacts(root):
    sources=[read('logs/contact-events-'+n+'.json') for n in aliases()]
    assert [r['affected'] for r in sources]==[0,5,3]
    all_events=sources[1]['items']+sources[2]['items']
    assert len(all_events)==9 and all(x['off']==2 for x in all_events)
    f,(a,b)=start('离地后 40 毫秒又触地，脚尖标记点仍在地面上方','无设备开发回放    ·    A83 走满的 18 回合中观察到 5 次，B27 走满的 22 回合中观察到 4 次    ·    仅作故障诊断',1,2,7.05)
    arrays=np.array([v['signals'] for v in all_events])
    t=arrays[0,:,0]*20.
    def band(ax,k,label,color,lo,hi):
        x=arrays[:,:,k];ax.fill_between(t,x.min(0),x.max(0),color=color,alpha=.14)
        ax.plot(t,np.median(x,0),lw=2.5,color=color,label=label)
        ax.axvline(0,lw=.8,color=grey,ls='--');ax.set_xlim(lo,hi);ax.set_xlabel('相对第二次确认触地的时间（ms）')
    band(a,1,'后脚全足垂直力',blue,-70,95)
    a.axhline(20,ls=':',lw=2,label='触地阈值 20 N',color=red);a.set_ylim(-5,110)
    a.set_ylabel('力（N）');a.set_title('短暂卸力后又连续两帧越过触地阈值',loc='left')
    band(b,7,'脚尖标记点',blue,-70,95);band(b,4,'脚趾接触网格最低点',green,-70,95)
    b.set_ylim(-7,112);b.axhline(0,ls=':',lw=2,color=red,label='地平面')
    b.set_title('用原模型网格检查脚趾离地间隙',loc='left');b.set_ylabel('高度（mm）')
    for ax in (a,b):ax.set_xticks([-60,-40,-20,0,20,40,60,80]);ax.legend(frameon=False,loc='upper left');ax.axvspan(-40,0,color=grey,alpha=.07)
    save(f,root,'15_recontact','曲线显示 9 次事件的中位数与全距，聚焦离地窗口。接触力为原始记录，网格高度由已保存的姿态计算，两者并非同一物理子步的独立测量。')
def geometry(root):
    f,(a,b)=start('屈膝训练还要考虑膝关节平移和肌肉路径点的联动','Mac 训练库诊断    ·    4 个普通训练起点    ·    A79 有 2,263 个有效侧别采样，A83 有 1,664 个    ·    双侧合并，只分析肌肉广义力',1,2,7.1)
    for ax,n in zip([a,b],aliases()[:2]):
        path=Path('logs',n+'-geometry.npz')
        spec=read(path.with_suffix('.json'));assert spec['archive']==sha(path)
        with np.load(path) as z:
            x=z['phase'];bins=np.arange(0,1,.025)
            for k,col,nm in [('raw',blue,'单个膝自由度'),('total',green,'含联动的虚功投影')]:
                y=z[k]
                vals=[np.mean(y[(x>=q)&(x<q+.025)]) for q in bins]
                ax.plot(bins*100+1.25,vals,color=col,lw=2.3,label=nm)
        ax.axhline(0,color=grey,lw=1.,ls='--');ax.axvspan(0,40,color=blue,alpha=.055)
        ax.set_title(short(n)+'   /   '+spec['model'][:8],loc='left');ax.legend(frameon=False,loc='lower left')
        ax.set_xlabel('步态周期（%）');ax.set_xlim(0,100);ax.set_ylabel('膝伸展方向的肌肉力矩（N·m）')
    save(f,root,'15_joint_motion','零线上方为伸膝。两条线来自同一条训练轨迹。只在离线分析中进行投影，未改变关节关系，也未给模型额外施力。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    if h=='A':geometry(root)
    else:recontacts(root)
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        elif sys.argv[1:]==['diagnostics']:
            if h=='A':geometry(Path('R1_recovery/round08'))
            else:recontacts(Path('R2_gait/round08'))
        else:raise SystemExit(2)
