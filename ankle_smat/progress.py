"""Render A1 diagnostics on the coordinator, only after verified file transfer."""
from evaluate import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path
BLOCK=W0=P['ppo']['aligned_steps']
DARK='#102E48';REF='#197663';BEFORE='#805092';AFTER='#186CA2';ORANGE='#CA5823';GRAY='#576A7B'
mpl.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,
 'axes.spines.right':False,'font.size':10,'font.family':'DejaVu Sans','legend.frameon':False,
 'axes.titlecolor':DARK,'axes.labelcolor':GRAY,'text.color':DARK,'axes.grid':True,
 'grid.alpha':.16,'axes.axisbelow':True,'svg.fonttype':'none'})
def records():
    out={'A':[],'B':[]}
    for role in out:
        for path in sorted((STAGE/'evaluation'/role).glob('*/gate.json')):
            g=read(path)
            receipt=STAGE/'manifest'/(role+'-'+g['job']+'.sha256')
            assert receipt.exists() and g['n']==24
            q=path.parent
            r=[read(q/'90'/f'{i:02d}.json') for i in range(24)]
            assert all(t['policy']==g['weights'] for t in r)
            if g['input_speed']!=.9:continue
            assert g['protocol']==sha(HERE/'protocol.yaml') and g['reference']==sha(ROOT/'reference/dev_reference.npz')
            g['steps']=0 if g['job'].startswith('baseline') else int(g['job'].split('-')[1])*BLOCK
            g['lineage_steps']=0
            if g['steps']:
                ck=STAGE/'checkpoints'/role/g['job']
                if not ck.exists():continue
                assert sha(ck/'latest.npz')==g['weights']
                snap=read(ck/'progress.json')
                g['lineage_steps']=snap['inherited']+snap['additional']-P['environment']['H1_extra']-P['environment']['H1_parent']
                assert 0<g['lineage_steps']<=g['steps']
            g['host']=role;g['folder']=q;g['rows']=r
            out[role].append(g)
    return out
def paired_jobs(allg):
    a=[r for r in allg['A'] if r['mode']=='bare' and r['steps']>0]
    b=[r for r in allg['B'] if r['steps']>0]
    shared=set(r['steps'] for r in a)&set(r['steps'] for r in b)
    if not shared:return None
    step=max(shared)
    return [next(r for r in pool if r['steps']==step) for pool in (a,b)]
def select(allg):
    roles={}
    for h,mode in [('A','bare'),('B','passive')]:
        rows=[g for g in allg[h] if g['mode']==mode]
        candidates=[g for g in rows if g['steps']>0]
        base=[g for g in rows if g['steps']==0]
        if candidates and base:roles[h]=[base[0],max(candidates,key=lambda x:x['rank'])]
    return roles
def scene(groups):
    rows=[g['rows'] for g in groups]
    stats=[]
    for i in range(24):
        if any(s[i]['nsub']!=108000 for s in rows):continue
        assert len({s[i]['init_hash'] for s in rows})==1
        stats.append((i,float(np.median([abs(s[i]['lateral_m']) for s in rows]))))
    if not stats:
        return max(range(24),key=lambda i:min(s[i]['nsub'] for s in rows))
    med=np.median([x[1] for x in stats])
    return min(stats,key=lambda x:abs(x[1]-med))[0]
def save(fig,stem,groups,ids,secs):
    files={}
    for ext in ['png','svg']:
        file=STAGE/'figures'/(stem+'.'+ext)
        with atomic(file) as f:fig.savefig(f,format=ext,dpi=175,bbox_inches='tight')
        files[file.name]=sha(file)
    plt.close(fig)
    put(STAGE/'manifest'/(stem+'.json'),dict(jobs=[dict(name=r['job'],weights=r['weights'],
           episodes=[r['rows'][i]['trajectory'] for i in ids]) for r in groups],
           source_s=secs,seed=5601,outputs=files,indices=ids,code=sha(__file__),version=P['version'],
           reference=sha(ROOT/'reference/dev_reference.npz'),status='development diagnostic, not a human validation claim'))
def curves(groups,h):
    from gait import from_sim
    idx=scene(groups)
    with np.load(ROOT/'reference/dev_reference.npz') as f:
        ref=f['steady_subjects_curves']
    mu=ref.mean(axis=0);sd=ref.std(axis=0,ddof=1);phase=np.arange(101)
    fig,axes=plt.subplots(4,2,figsize=(11.8,11),layout='constrained',sharex=True,sharey='row')
    data=[]
    for g in groups:
        paths=[]
        for i,r in enumerate(g['rows']):
            if r['nsub']!=108000:continue
            with np.load(g['folder']/'90'/f'{i:02}.npz') as z:
                q=from_sim(z,r['mass_kg'])
                if q is not None:paths.append(q['curves'])
        if not paths:plt.close(fig);return
        data.append(np.mean(paths,axis=0))
    for row,name in enumerate(['Hip flexion (deg)','Knee flexion (deg)','Ankle dorsiflexion (deg)','Vertical GRF (BW)']):
        for side,label in enumerate(('Right','Left')):
            ax=axes[row,side]
            ax.fill_between(phase,mu[side,row]-sd[side,row],mu[side,row]+sd[side,row],color=REF,alpha=.14)
            ax.plot(phase,mu[side,row],color=REF,lw=2,label='Reference +/- SD, n=7')
            for vals,g,col,kind in zip(data,groups,(BEFORE,AFTER),('Frozen','PPO')):
                ax.plot(phase,vals[side,row],color=col,lw=1.9,label=f'{kind}  {g["complete"]}/24 complete')
            if row==2:ax.axhline(np.degrees(.349),color=ORANGE,ls=':',lw=1.7)
            if row==0:ax.set_title(label+' leg',loc='left',weight='bold')
            if not side:ax.set_ylabel(name)
            if row==3:ax.set_xlabel('Ipsilateral gait cycle (%)')
            ax.set_xlim(0,100)
    axes[0,1].legend(loc='upper right',fontsize=8)
    fig.suptitle(f'A1   /   {groups[-1]["mode"]}   /   {groups[-1]["steps"]:,} steps   /   complete trials only, exploratory',weight='bold',fontsize=15)
    save(fig,'gait-'+h,groups,list(range(24)),[10,90])
    f,axes=plt.subplots(2,1,figsize=(12,6.1),layout='constrained',sharex=True)
    for ax,g in zip(axes,groups):
        with np.load(g['folder']/'90'/f'{idx:02}.npz') as z:
            o=z['points'][0,0,:2]
            p=z['points'][:,0,:2]-o
            ax.plot(*p.T,c=DARK,lw=1.1)
            for j,color in enumerate([ORANGE,AFTER]):
                xy=z['points'][z['hit'][:,j],4+j*5,:2]-o
                ax.scatter(*xy.T,color=color,s=9,label=SIDES[j]+' contact')
        ax.axhline(1,c=REF,ls='--',lw=.9);ax.axhline(-1,c=REF,ls='--',lw=.9)
        ax.set(ylabel='Lateral (m)',title=f'{g["job"]}    /    end y {p[-1,1]:+.2f} m    /    strict {g["strict"]}/24')
    for ax in axes:ax.set_ylim(min(a.get_ylim()[0] for a in axes),max(a.get_ylim()[1] for a in axes))
    axes[0].legend(loc='upper left',ncol=2);axes[1].set_xlabel('Forward (m)')
    f.suptitle(f'A1   /   same start {idx:02}   /   heel contacts, expanded lateral axis',fontsize=15,weight='bold')
    save(f,'path-'+h,groups,[idx],[0,90])
def trend(allg):
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for h,col,name in [('A',AFTER,'No exo'),('B',ORANGE,'Direct passive')]:
        rows=[g for g in allg[h] if g['mode']==('bare' if h=='A' else 'passive')]
        for ax,key,label in zip(axes.flat,['complete','hard','finish_mean_abs_drift','finish_mean_speed'],
                 ['Complete / 24','Ankle limit violations / 24','Mean absolute end drift (m)','Mean speed (m/s)']):
            ax.plot([r['steps']/1e6 for r in rows],[r[key] for r in rows],'-o',ms=4,lw=1.9,color=col,label=name)
            ax.set_title(label,loc='left',weight='bold');ax.set_xlabel('Additional environment steps (M)')
    axes[0,0].set_ylim(0,25);axes[0,1].set_ylim(0,25);axes[1,0].axhline(1,color=REF,ls='--')
    axes[1,1].axhspan(.81,.99,color=REF,alpha=.12)
    axes[0,0].legend();fig.suptitle('A1   /   development   /   displacement and speed summarize finishers',fontsize=15,weight='bold')
    save(fig,'training',allg['A']+allg['B'],list(range(24)),[0,90])
def build():
    allg=records();groups=select(allg)
    if not groups:return
    trend(allg);snap=[]
    for role,s in groups.items():
        p=STAGE/'manifest'/('gait-'+role+'.json')
        if p.exists() and read(p)['code']==sha(__file__) and [r['weights'] for r in s]==[r['weights'] for r in read(p)['jobs']] and (STAGE/'manifest'/('path-'+role+'.json')).exists():continue
        curves(s,role)
    lines=['# A1 人体适应 · 开发中','','只列已回传并核验的整段结果。各列按全部 24 个新开发起点统计，速度和终点横移为走满 90 秒者的均值。正式库及独立真人复核仍封存。','',
       '|训练组|已完成预算步数|该权重实际继承及新增步数|走满|严格通过|跌倒|硬违规回合|均速 m/s|平均绝对横移 m|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h in 'AB':
        for g in allg[h]:
            v=g['finish_mean_speed'];dy=g['finish_mean_abs_drift']
            if v is None:v=dy=float('nan')
            lines.append(f"|{g['job']}|{g['steps']:,}|{g['lineage_steps']:,}|{g['complete']}/24|{g['strict']}/24|{g['fall']}|{g['hard']}|{v:.3f}|{dy:.3f}|")
            snap.append({k:g[k] for k in ['host','mode','job','steps','lineage_steps','strict','complete','fall','hard','gait','development_pass','drift_errors','speed_errors','alternating_errors','contact_errors','startup_falls','finish_mean_speed','finish_mean_abs_drift','weights']})
    lines.extend(['','两列步数均从冻结 H1 起算。已完成预算包含回滚前完整训练段开销，权重实际步数只含当前继承链。中断的部分训练段和续跑自检单列，不参与选模。'])
    for h,pool in allg.items():
        previous={}
        for g in pool:
            if g['weights'] in previous:
                lines.extend(['',f"{g['job']} 与 {previous[g['weights']]} 的策略权重逐字节相同。两段训练成本均保留，不计作独立证据。"])
            previous[g['weights']]=g['job']
    lines.extend(['','## 严格走稳回合的步态误差','','与开发真人参考比较，两侧取误差较大侧。超过容差的比例按回合计算。严格通过数不足时只用于诊断。',''])
    for h,(_,best) in groups.items():
        lines.append(f"### {best['job']} · 严格通过 {best['strict']}/24")
        if 'median' not in best:
            lines+=['','严格回合缺少完整步态数据，尚不能评价。','']
            continue
        lines+=['','|指标|中位误差|容差|超界比例|','|---|---:|---:|---:|']
        for name,med,tol,pct in zip(LABELS,best['median'],target()['tol'],best['over']):
            lines.append(f"|{name}|{med:.4f}|{tol:.4f}|{100*pct:.1f}%|")
        lines.append('')
    lines.extend(['','## 验收与图表','','无设备和完整零指令穿戴均须至少 22/24 个起点严格通过，所有回合硬违规须为零，七项真人步态误差中位数均须在容差内。图中的完成者曲线只用作诊断。未达到走稳门槛时不签署真人步态通过。','',
        'A 按无设备、仅质量、完整被动的顺序推进。B 从同一 H1 权重直接训练被动穿戴。两组仅在匹配训练步数后才比较。未开启主动外骨骼 PPO，未评估减负。','',
        '[训练趋势](figures/training.png)'])
    for h in groups:lines.append(f' · [{h} 足迹](figures/path-{h}.png) · [{h} 真人参考带](figures/gait-{h}.png)')
    for path in sorted((STAGE/'videos').glob('*.mp4')):
        manifest=STAGE/'manifest'/(path.stem+'.json')
        if manifest.exists() and read(manifest).get('local_decode',{}).get('sha256')==sha(path):
            lines+=['',f'[三维肌骨对照 · {path.stem}](videos/{path.name})']
    put(STAGE/'PROGRESS.md','\n'.join(lines)+'\n')
    table(STAGE/'evaluation/development.csv',snap)
    put(STAGE/'live.json',dict(development=snap,formal='sealed',benefit='not run',stage_complete=False,selected={h:g[-1]['job'] for h,g in groups.items()}))
    for_publish=[dict(k=key,g=r) for key,r in allg.items() if r]
    rest=[]
    for s in for_publish:
        for g in s['g']:
            onset=STAGE/'evaluation/diagnostics'/g['job']/'onset.json'
            if not onset.exists():continue
            meta=read(onset)
            if meta['policy']!=g['weights']:raise ValueError('diagnostic policy mismatch')
            p=meta['counts']
            rest.append(f"|{g['job']}|{meta['valid']}|{p[0]['over_at_valid_start']}|{p[1]['over_at_valid_start']}|{p[2]['over_at_valid_start']}|")
    note=['# A1 人体适应 · 阶段中期记录','','**开发状态**　尚未完成无设备与完整被动双门槛验收。','',
          '**收益结论**　未开展主动助力对比，不能判断是否减负。','',
          '**交付状态**　中期诊断。独立真人组与正式起点仍封存。完整阶段交付另行记录。','',
          '采用 ankle-1.1。所有列出的权重均完成 6 个起点的 5 s 和 30 s 筛查，以及 24 个开发起点的逐一 90 s 测试。每回合移动起步一次。人体控制 26 路肌肉兴奋度，使用双足与全部固定地面的接触力判定步态。每段训练 253,952 个环境步。','']
    if rest:
        note+=['## 训练起点的踝角敏感性','','96 个训练起点中有 7 个起始踝角已越界。原始数据与全部结果均保留。下表只诊断初态合法的 89 个起点在首 100 ms 内的新越界。分别保持原策略、只在首 20 ms 关闭预计背屈较大侧的胫骨前肌兴奋、只在首 20 ms 提高同侧腓肠肌与比目鱼肌兴奋至上限。后 80 ms 恢复同一策略。该干预仅用于诊断，未用于验收、选模或代替完整行走。','','|权重|初态合法数|原策略越界|降低胫骨前肌兴奋后越界|提高跖屈肌兴奋后越界|','|---|---:|---:|---:|---:|',*rest,'']
    note+=['## 已核验的开发评估','']
    # Local media references are deliberately excluded from the public report.
    end=lines.index('[训练趋势](figures/training.png)')
    note+=lines[2:end]
    put(STAGE/'INTERIM.md','\n'.join(note).strip()+'\n')
    print([(h,a[-1]['job'],a[-1]['strict']) for h,a in groups.items()])
if __name__=='__main__':build()
