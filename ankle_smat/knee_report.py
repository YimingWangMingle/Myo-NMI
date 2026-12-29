"""Verified early loading diagnostics. No outputs are accepted as new evaluation trials."""
from progress import *
import knee_audit as audit
def load_all():
    jobs={}
    for manifest in sorted((STAGE/'moments').glob('*/SHA256SUMS')):
        m={line.split('  ',1)[1]:line.split('  ',1)[0] for line in manifest.read_text().splitlines()}
        for root in sorted(manifest.parent.glob('A1/support/*/knee/*')):
            role=root.parent.parent.name
            if role not in ('A','B') or len(list(root.glob('??.json')))!=24:continue
            dst=STAGE/'evaluation'/role/root.name
            if not (STAGE/'manifest'/(role+'-'+root.name+'.sha256')).exists():continue
            gate=read(dst/'gate.json')
            rows=[];checks=[]
            for i in range(24):
                f=root/f'{i:02}.json'
                code=sha(f)
                assert code==m[str(f.relative_to(manifest.parent))]
                r=read(f);d=read(dst/'90'/f.name)
                assert r['index']==d['index']==i and r['mode']==gate['mode']
                assert r['init']==d['init_hash'] and r['role']==role and r['job']==root.name
                assert d['policy']==r['weights']==gate['weights'] and r['trajectory']==d['trajectory']
                assert r['selection'] is False and r['maxerr_Nm']<=1.e-8 and r['activation_order']==audit.NAMES
                assert r['version']==P['version'] and r['code']==sha(HERE/'knee_audit.py')
                assert r['strict']==d['strict'] and r['complete']==(d['nsub']==108000) and r['fall']==d['fall']
                rows.append(r);checks.append(code)
            entry=dict(rows=rows,checks=checks,weights=gate['weights'])
            if root.name in jobs:assert jobs[root.name]['checks']==checks
            jobs[root.name]=entry
    return jobs
def events(rows,leg,window):
    return [r['by_side'][leg][window] for r in rows if r['by_side'][leg][window]['events']]
def median(rr,k,period='after'):
    return np.median([r[k][period] for r in rr],axis=0)
def digest(jobs):
    details=[]
    for key,j in jobs.items():
        rows=j['rows']
        for window in ('early','steady'):
            for group in ['all_available','complete','strict']:
                candidate=rows if group=='all_available' else [r for r in rows if r[group]]
                for leg in SIDES:
                    sample=events(candidate,leg,window)
                    for t in ('before','after'):
                        rec=dict(job=key,leg=leg,window=window,subset=group,peri_contact=t,
                            total=24,episodes=len(candidate),contributing=len(sample),weights=j['weights'])
                        if sample:
                            for name in ('total_extension_Nm','extensor_Nm','flexor_magnitude_Nm','knee_flexion_deg','vGRF_BW'):
                                rec[name]=median(sample,name,t)
                            for name in ('activated','individual_Nm'):
                                rec.update({n+'_'+name:v for n,v in zip(audit.NAMES,median(sample,name,t))})
                        details.append(rec)
    table(STAGE/'evaluation/diagnostics/knee.csv',details)
def plot(jobs,chosen):
    cols=[('knee_flexion_deg','Knee flexion','degrees',None),
          ('activated','Rectus femoris','activation',2),
          ('activated','Hamstrings','activation',0),
          ('total_extension_Nm','Net muscle moment','N m',None)]
    fig,axes=plt.subplots(2,4,figsize=(14,7.6),sharex=True,sharey='col')
    fig.subplots_adjust(left=.062,right=.98,bottom=.16,top=.78,wspace=.32,hspace=.38)
    fig.text(.039,.92,'How the simulated knee loads at foot contact',fontsize=21,weight='bold',color=DARK)
    fig.text(.04,.869,'A1   /   Development diagnostics      •      10–90 s      •      Median over completed trials      •      Positive moment extends the knee',color=GRAY,fontsize=11)
    caption=[]
    for row,(key,title) in enumerate(chosen):
        complete=[r for r in jobs[key]['rows'] if r['complete']]
        caption.append(f'{title}  •  {len(complete)}/24 completed')
        for j,(k,label,unit,channel) in enumerate(cols):
            ax=axes[row,j]
            for leg,c,legname in zip(SIDES,(ORANGE,AFTER),('Right','Left')):
                data=events(complete,leg,'steady')
                assert len(data)==len(complete)
                vals=median(data,k,'timecourse')
                if channel is not None:vals=vals[:,channel]
                ax.plot(data[0]['per_event_offset_ms'],vals,color=c, label=legname,lw=2.2,marker='o',markersize=3.2)
            ax.set_xlim(-100,100)
            ax.axvline(0,color=GRAY,lw=.8,ls='--')
            if k=='activated':ax.set_ylim(-.04,1.04)
            if k in ('knee_flexion_deg','total_extension_Nm'):ax.axhline(0,color=GRAY,lw=.7)
            ax.set_ylabel(unit)
            if not row:ax.set_title(label,loc='left',fontsize=12,pad=11,weight='bold')
            else:ax.set_xlabel('Time from contact (ms)')
            ax.set_xticks([-100,-50,0,50,100])
        fig.text(.06,[.828,.455][row],caption[-1],fontsize=11,color=DARK,weight='bold')
    fig.legend(*axes[0,-1].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.974,.968),ncol=2,fontsize=11)
    fig.text(.04,.047,'Time zero marks confirmed ground contact. Each row uses a different policy and training budget. Muscle activations are simulated. No EMG comparison.',fontsize=10,color=GRAY)
    stem='knee-loading';result={}
    for ext in ('svg','png'):
        file=STAGE/'figures'/(stem+'.'+ext)
        with atomic(file) as f:fig.savefig(f,format=ext,dpi=150)
        result[file.name]=sha(file)
    plt.close(fig)
    chosen_jobs=[dict(name=key,weights=jobs[key]['weights'],checks=jobs[key]['checks'],
        episode_ids=[r['index'] for r in jobs[key]['rows'] if r['complete']],
        episodes=[r['trajectory'] for r in jobs[key]['rows'] if r['complete']]) for key,_ in chosen]
    put(STAGE/'manifest'/(stem+'.json'),dict(source_s=[10,90],jobs=chosen_jobs,outputs=result,code=sha(__file__),seed=5601,
          replay=sha(HERE/'knee_audit.py'),version=P['version'],training=False,selection=False))
def run():
    jobs=load_all()
    if not jobs:raise ValueError('missing verified sweeps')
    digest(jobs)
    chosen=[('sequential-027-bare','No device    /    block 27'),('direct-003-passive','Passive device    /    block 3')]
    plot(jobs,chosen)
    lines=['## 脚落地时，哪些肌肉在发力','',
           '模型的两条腿在落地时都接近伸直，但左右肌肉出力有差别。下表取确认触地至随后 100 毫秒内的 6 个控制帧。对每个走满回合，先对该侧第 10–90 秒内有完整前后窗口的触地事件取平均，再在回合之间取中位数。正力矩表示肌肉合计使膝关节伸直，负力矩表示使膝关节弯曲。','',
           '|条件|走满|侧别|屈膝角 °|股直肌激活|腘绳肌激活|肌肉净伸膝力矩 N·m|',
           '|---|---:|---|---:|---:|---:|---:|']
    for key,caption in [('baseline-bare-0.9','冻结 H1 无设备'),(chosen[0][0],'无设备第 27 段'),('baseline-passive-0.9','冻结 H1 被动穿戴'),(chosen[1][0],'被动穿戴第 3 段')]:
        for leg,name in zip(SIDES,('右','左')):
            sample=events([r for r in jobs[key]['rows'] if r['complete']],leg,'steady')
            act=median(sample,'activated')
            lines.append(f"|{caption}|{len(sample)}/24|{name}|{median(sample,'knee_flexion_deg'):.2f}|{act[2]:.2f}|{act[0]:.2f}|{median(sample,'total_extension_Nm'):+.2f}|")
    vals=[median(events([r for r in jobs[chosen[0][0]]['rows'] if r['complete']],leg,'steady'),'knee_flexion_deg','timecourse')[2] for leg in SIDES]
    lines+=['',f'无设备第 27 段在确认触地前 60 毫秒的屈膝角右侧约 {vals[0]:.2f}°、左侧约 {vals[1]:.2f}°。角度为负表示膝关节已经越过模型的伸直零位。触地时刻按力阈值和去抖规则确认，不等同于首次物理碰撞。该现象已出现在确认触地之前，因此增加了检查摆动末期伸膝速度的训练假设。']
    errs=[r['maxerr_Nm'] for j in jobs.values() for r in j['rows']]
    lines+=['','第 27 段右腿落地时股直肌和腘绳肌的激活相差较大，左腿腘绳肌激活较高。冻结人体也有类似现象。仅凭此表不能把左右差异归因于设备、某块肌肉或某个训练参数。','',
           f'核对了 {len(jobs)} 组、共 {len(errs)} 个回合，包含跌倒记录。逐帧读回肌骨状态，重新计算 26 条肌肉的力和力臂。双膝各肌肉力矩总和与 MuJoCo 同帧肌肉广义力之差均低于 1e−8 N·m。还保留了前 10 秒和严格走稳子组的单独汇总。','',
           '肌肉净力矩包括肌肉模型的主动和被动贡献。地面反力、关节限位和其他外力另计。这里不能推断膝关节压力或真人肌电，也不构成减负证据。两组训练预算不同。']
    put(STAGE/'evaluation/diagnostics/KNEE.md','\n'.join(lines)+'\n')
    print(len(jobs),len(errs),max(errs))
if __name__=='__main__':run()
