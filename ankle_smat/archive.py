"""Create the simulation-only A0 audit package. No Git or network access."""
from film import median_index,verify
from trials import *
from gait import target,compare,LABELS
import zipfile
from PIL import Image
import xml.etree.ElementTree as ET
D=A0/'evaluation'
def mirrored(h):return ROOT/'mirrors'/h/'private/ankle_smat/ankle-v1.1/A0'
def local_archive():
    dirs={}
    for h in 'AB':
        src=mirrored(h)
        items=(src/'manifest/server.sha256').read_text().splitlines()
        for row in items:
            dg,path=row.split('  ')
            if not path.startswith('A0/') or '..' in Path(path).parts:raise ValueError('invalid path')
            assert sha(src.parent/path)==dg,path
        put(A0/f'manifest/host-{h}.sha256','\n'.join(items)+'\n')
        cross=src/'crosscheck'/h;pre=read(cross/'preflight.json')
        snapshot=ROOT/'locks/preflight/ankle_smat'
        if not snapshot.is_dir():snapshot=HERE
        for k,digest in pre['code'].items():
            assert Path(k).name==k and sha(snapshot/k)==digest,k
        for k in ('trials.py','common.py','crosscheck.py','bench.py','protocol.yaml','gait.py','hardware.yaml'):
            assert sha(HERE/k)==pre['code'][k],k
        put(A0/f'manifest/preflight-{h}.json',pre['code'])
        cpu=[json.loads(l) for l in (cross/'cpu.jsonl').read_text().splitlines()]
        values=[r for r in read(cross/'queue.json').values() if 'mode' in r]
        assert len(values)==24 and all(r['in_bounds'] and not r['hard_force'] for r in values)
        dirs[h]=dict(count=len(items),action=pre['split']['original_human_action'],short={m:sha(cross/(m+'.npz')) for m in ('bare','phase')},
            formal=pre['formal_metadata'],cores=pre['resources']['capacity'],cpu=cpu,complete=read(cross/'finished.json'),
            strict=sum(r['strict'] for r in values),falls=sum(r['fall'] for r in values),hard=sum(r['hard'] for r in values),
            alternating=sum(r['alternating'] for r in values),speed_finish=np.mean([r['speed_m_s'] for r in values if not r['fall']]),
            drift_finish=np.mean([abs(r['lateral_m']) for r in values if not r['fall']]))
    for key in ['action','short']:assert dirs['A'][key]==dirs['B'][key]
    assert dirs['A']['formal']['present'] and not dirs['A']['formal']['data_opened']
    old=[]
    for duration,ref in [(5,'first5'),(90,'one90')]:
        for mode in ['bare','mass','passive','pulse']:
            src=A/'results'/ref/(mode+'.csv')
            new=D/('replay'+str(duration))/(mode+'.csv')
            assert sha(src)==sha(new)
            host='A' if mode in ('passive','pulse') else 'B'
            rec=dict(duration=duration,mode=mode,bytes_match=True,sha256=sha(new))
            if duration==90:
                other=mirrored(host)/'crosscheck'/host/'legacy'/src.name
                a,b=[np.loadtxt(f,delimiter=',',skiprows=1,usecols=[1,2,3]) for f in (src,other)]
                assert a.shape==b.shape==(4500,3)
                rec.update(server=host,first_xyz_max_m=np.max(abs(a[0]-b[0])),
                 end_y_delta_m=b[-1,1]-a[-1,1],end_x_delta_m=b[-1,0]-a[-1,0],server_sha=sha(other))
            old.append(rec)
    table(D/'regression.csv',old)
    return dirs
def verify_traces():
    records=[];gait=[]
    for f in sorted((D/'closed').glob('*.json')):
        data=read(f);r=data['summary'];records.append(r)
        _,p=paths(r['mode'],r['index'])
        assert data['sha256']==sha(p) and data['protocol']==sha(HERE/'protocol.yaml')
        with np.load(p) as z:
            assert len(z['time'])==r['ticks']+1 and r['nsub']==z['physics'].shape[0]
            if r['fall']:
                compressed(A0/'trajectories/tails'/p.name,**{k:z[k][-101:] for k in ['time','qpos','act','action','vgrf_N','command_N']})
            for key,window in [('steady',(10,90)),('early',(0,10))]:
                out=compare(z,r['mass_kg'],window,key)
                row=dict(mode=r['mode'],index=r['index'],strict=r['strict'],window=key,valid=out is not None)
                if out is not None:
                    row.update(zip(LABELS,out['worst']));row['cycles']=out['strides'].tolist()
                gait.append(row)
    assert len(records)==36
    table(D/'gait_exploratory.csv',gait)
    table(D/'failed.csv',[r for r in records if not r['strict']])
    table(D/'matched.csv',[dict(index=r['index'],mode=r['mode'],paired=False,reason='A0 diagnostic only') for r in records])
    return records
def summarize(rows):
    agg=[]
    for m in C['closed_loop']:
        g=[r for r in rows if r['mode']==m];z=[r for r in g if not r['fall']]
        agg.append(dict(mode=m,n=len(g),finished=len(z),strict=sum(r['strict'] for r in g),
           speed=np.mean([r['speed_m_s'] for r in z]),abs_y=np.mean([abs(r['lateral_m']) for r in z]),
           cap_R_pct=100*np.mean([r['R_at_cap'] for r in z]),cap_L_pct=100*np.mean([r['L_at_cap'] for r in z]),
           limits=sum(r['hard'] for r in g),force_hard=sum(r['hard_force'] for r in g)))
    table(D/'groups.csv',agg);return agg
def attach_anatomy():
    folder=mirrored('A')/'anatomy'
    meta=read(folder/'muscles.json')
    i=median_index()
    assert meta['index']==i and meta['version']==P['version']
    assert meta['checkpoint']==sha(A0/'checkpoints/human.npz')
    assert meta['source']==sha(paths('phase',i)[1]) and meta['renderer']==sha(HERE/'anatomy.py')
    assert meta['seconds']==36 and meta['source_s']==[12,30] and meta['playback']==.5
    for src,dest in [('muscles.mp4','videos/muscles.mp4'),('preview.png','figures/muscle_preview.png'),
                    ('encode.log','logs/encode.log'),('muscles.json','manifest/muscles.json')]:
        shutil.copyfile(folder/src,A0/dest)
        assert sha(A0/dest)==sha(folder/src)
    info=verify(A0/'videos/muscles.mp4',1080)
    assert all(meta[k]==v for k,v in info.items())
    preview={k:v for k,v in meta.items() if k not in ('sha256','seconds','decoded_frames','format','playback')}
    put(A0/'manifest/muscle_preview.figure.json',dict(preview,source_s=round((12+20/60)*50)/50,
        outputs={'muscle_preview.png':sha(A0/'figures/muscle_preview.png')}))
    put(A0/'肌骨演示说明.md',f"""# 如何看这段肌骨仿真

[三维回放](videos/muscles.mp4)来自冻结 H1 的步相控制组。六组共同走完的样本中，选取组间侧移中位数接近总体中位数的起点 {i:02}。第 12–30 秒的连续仿真以半速播放 36 秒。这个历史起点在首帧就超出了踝角范围，STRICT FAIL 表示整次试走没有通过。新开发集另行锁定。

- 米色为模型中的骨骼网格，红线沿肌肉和肌腱路径，颜色随仿真激活变化。
- 青色为拉索，黄色为挂点，深色方块为附加质量的等效外观。
- 右侧放大右踝。Gastroc、Soleus、Tibialis ant. 依次是腓肠肌、比目鱼肌和胫骨前肌。R 表示右腿，L 表示左腿。
- Target 和 actual 分别是指令与仿真实际张力。零指令时绑带仍可能被动受拉。Stroke 是收缩行程，踝矩按背屈方向为正。

仿真直接由 MuJoCo 加载 SMAT 的 myoLeg26_BASELINE.xml 与柔性踝外骨骼 v1.1 适配层。H1 输出 26 路肌肉兴奋度，肌肉激活随时间变化并产生肌肉力。原模型有 31 个网格、26 条肌腱路径。运行时没有通过 MyoSuite 或 MyoAssist 注册环境，没有外部稳定力、实机电机或真人肌电。
""")
def main():
    preflight()
    for path in HERE.glob('*.yaml'):shutil.copyfile(path,A0/'configs'/path.name)
    hosts=local_archive()
    bench=read(D/'bench.json');motion=read(D/'moving.json')
    assert read(mirrored('A')/'evaluation/bench.json')['ok'] and read(mirrored('A')/'evaluation/moving.json')['ok']
    tests={'v11':7,'bridge':7,'protocol':11}
    for name,n in tests.items():
        s=(A0/'logs'/(name+'.log')).read_text()
        assert f'Ran {n} tests' in s and s.strip().endswith('OK')
    rows=verify_traces();agg=summarize(rows)
    correction=read(D/'correction.json')
    assert correction['n']==36 and correction['unchanged_controls']==30 and correction['max_generalized_error_N']<1e-6
    attach_anatomy()
    pair=max(r['pair_error_N'] for r in rows);moment=max(r['tau_error_Nm'] for r in rows)
    assert bench['ok'] and motion['ok'] and all(not r['hard_force'] and r['in_bounds'] for r in rows)
    assert pair<=.01 and moment<=.05
    for p in (A0/'manifest').glob('*.figure.json'):
        for n,digest in read(p)['outputs'].items():
            f=A0/'figures'/n
            assert digest==sha(f)
            if f.suffix=='.png':
                with Image.open(f) as im:im.verify()
            else:ET.parse(f)
    for f in (A0/'videos').glob('*.mp4'):
        info=read(A0/'manifest'/(f.stem+'.json'))
        assert info['sha256']==sha(f)
    assert len(list((A0/'videos').glob('*.mp4')))==5
    raw=bank('wide');h,an=host()
    j=[12,29];q=raw['state'][:,1+h.HUMAN[j]]
    lo,hi=an.assemble(h.exosuit.read_config(),False).joint('ankle_angle_r').range.copy()
    outside=np.flatnonzero(np.any((q<lo)|(q>hi),axis=1))
    assert outside.tolist()==[9,14,16]
    for i in range(24):
        assert (mirrored('A')/'evaluation/closed'/f'passive-{i:02d}.json').exists()
    table(D/'init_audit.csv',[dict(index=i,q0_R_deg=np.degrees(x[0]),q0_L_deg=np.degrees(x[1]),outside=i in outside) for i,x in enumerate(q)])
    ref=read(ROOT/'reference/dev_reference.json');starts=read(ROOT/'reference/starts/cohort.json')
    ab=list(csv.DictReader((A0/'ablation/speed_feature.csv').open()))
    velocity=[np.mean([float(r['speed_m_s']) for r in ab if r['fall']=='False' and float(r['feature'])==x]) for x in (1.25,.9)]
    gate=dict(A0='PASS simulation controllability only',version=P['version'],physics=True,hardware=False,
          human_validation='NO STRICT EPISODES',benefit='NOT TESTED',development='A0 mechanics pass; H1 gait fail',
          formal='SEALED',correction=correction,tests=tests,groups=agg,bench=bench,motion=motion,hosts=hosts,pair_N=pair,torque_Nm=moment,
          max_rom_excursion_deg=max(r['ankle_over_deg'] for r in rows),baseline_invalid=outside,
          new_cohort=starts['sha256'],ref_lock=ref['reference_sha256'],delivery='verify via run-level receipt',
          next='A1',weights=sha(A0/'checkpoints/human.pt'),additional_steps=0,protocol=sha(HERE/'protocol.yaml'))
    put(A0/'gate.json',gate)
    r,l=motion['response']
    assert r['side']=='R' and l['side']=='L'
    counts=[]
    for side in SIDES:
        rows40=[item for item in csv.DictReader((D/f'cycle_response_{side}.csv').open()) if int(item['target_N'])==40]
        counts.append(f"{sum(it['passed']=='True' for it in rows40)}/{len(rows40)}")
    losses=[float(it['lost_frac'])*100 for it in csv.DictReader((D/'phase_loss.csv').open())
            if it['side']=='R' and int(it['lo_pct']) in [80,85,90]]
    assert len(losses)==3
    utilization=[np.mean([r['project_cpu'] for r in hosts[h]['cpu'] if r['window_s']>=60])*100 for h in 'AB']
    assert all(h['strict']==0 and h['hard']==24 and h['falls']==2 for h in hosts.values())
    assert all(a['finished']==5 and a['strict']==0 and a['limits']==6 for a in agg)
    assert all(r['fall']==(r['index']==0) for r in rows)
    report=f"""零指令可以放回安装原长，最低可到 0 N。右侧在重放步态的 80%–95% 区间经常无法再调节，左侧在本条轨迹上未见同类区间。

# A0 柔性踝外骨骼补验

**开发结论**　仿真传力与可控性通过。冻结 H1 未通过走稳，不能据此宣称接近真人、穿戴获益或硬件一致。正式 30 起点仍封存。收益尚未测试，交付凭据单独记录。

**评估修订 {P['version']}**　原评估只累计直接属于世界的地形碰撞，漏掉固定在世界上的地面平面。此次合计两者，保持物理模型、控制频率、初态和验收界限不变。重跑 {correction['n']} 回合。非步相控制的 {correction['unchanged_controls']} 回合关节位置逐点一致，其中 {correction['matched_finish']} 个完整回合的双足平均垂直地面反力从体重的 {correction['mean_BW'][0]:.3f} 倍修正为 {correction['mean_BW'][1]:.3f} 倍。另用 250 个时刻的骨盆平移广义约束力独立核对，最大误差 {correction['max_generalized_error_N']:.3g} N。步相控制依赖触地时序，已重新闭环运行。旧评估的地面反力、步相与选模结果作废，原始记录保留。

**模型**　MuJoCo 直接加载 SMAT 的 26 肌下肢模型和外骨骼接入包。人体网络输出肌肉兴奋度指令，经过激活动力学产生肌肉力。三维回放使用原有骨骼网格与肌腱路径。同步简图只用于观察步态、足迹和控制信号。

## 设备能拉多少，能松多少

从站姿安装原长开始，左右各 248.656 mm。控制器把目标张力换成目标收缩行程，再受 30% 行程和每秒收 300 mm、放 500 mm 限制。实际张力由路径长度和弹性伸长决定，刚度假设为 4 N/mm，单侧总力封顶 100 N。鞋跟与小腿受到一对反向力。零指令请求最大释放，不能超过安装原长。仅质量组没有传力，断电响应没有建模。

|双侧踝角|零目标残余 N|稳态最高 N|
|---|---:|---:|
"""
    for key,(a,b) in bench['R']['bounds'].items():
        label='19.996°（名义 20°）' if key=='20' else key+'°'
        report+=f'|{label}|{a:.2f}|{b:.2f}|\n'
    report+=f"""
约 14.555° 即可由被动张力触顶。模型上限为 0.349 rad，名义 20° 只在允许范围内实测。双侧扫角、六档升降共 168 格，另做 28 次固定姿态脉冲。最大稳态迟滞 {bench['max_hysteresis_N']:.2g} N，回落到当前被动力最长 {bench['max_release_ms']:.1f} ms，收缩行程回到零最长 {bench['max_payout_ms']:.1f} ms。敏感性覆盖绑带刚度、收放速度、后跟偏置的给定边界与刚性对照。没有擅自引入额外放绳、阻尼或摩擦。

原 7+7 项和新增 {tests['protocol']} 项检查通过。两端合力最大误差 {pair:g} N，门槛 0.01 N。独立叉乘投影与实际施加踝矩的最大差为 {moment:.2g} N·m，门槛为 0.05 N·m 与参考幅值 2% 中较大者。力方向与极性通过。在同一物理时刻取力、力臂和关节轴。线端功按张力乘收缩速度计算，人体踝肌肉功和设备踝功分别用各自广义力乘关节角增量，均单列正负功。线端功未计电机效率。

同一被动踝轨迹上，按同侧落脚标定周期，仅用于离线反事实。助力窗口为 30%–55%，前半段升至 100 N，后半段比较保持与释放。实际力可双向改变至少 1 N 的周期为右 {r['both']}/{r['cycles']}、左 {l['both']}/{l['cycles']}，零指令回放最大数值噪声为 {max(r['noise_N'],l['noise_N']):g} N，双向较小幅度的中位数右 {r['median_paired_N']:.2f} N、左 {l['median_paired_N']:.2f} N。40 N 对照为右 {counts[0]}、左 {counts[1]}。右侧 80%–85%、85%–90%、90%–95% 三段可调幅度不足 1 N 的采样占比分别约 {losses[0]:.1f}%、{losses[1]:.1f}%、{losses[2]:.1f}%。上述相位比例限于这条重放路径。

## 走满和走稳分开计数

本机 6 个相位分层起点配对，冻结 H1，单次移动起步。表中速度、侧移和触顶时间比例是完成者均值。硬违规按全部回合计数。时间步 1/1200 s，决策 50 Hz，额外训练 0 步。

|条件|走满|严格|速度 m/s|终点绝对侧移 m|右 / 左触顶 %|踝角越界回合|
|---|---:|---:|---:|---:|---:|---:|
"""
    for t in agg:report+=f"|{t['mode']}|{t['finished']}/6|{t['strict']}/6|{t['speed']:.3f}|{t['abs_y']:.3f}|{t['cap_R_pct']:.2f} / {t['cap_L_pct']:.2f}|{t['limits']}/6|\n"
    report+=f"""
原开发起点 00 在六条件均发生早期跌倒，所有失败已保留。36 回合均有踝角超出模型软限位，严格记为硬失败。设备自身受力或行程越界 0/36。平地扩至前向 −10 到 190 m、横向 ±30 m，保持网格间距，全部记录的骨盆和双下肢标志点未出界。原场地止于 90 m，新回放最大前向坐标 {max(r['max_x_m'] for r in rows):.2f} m。世界前向为 X，侧向量直接由骨盆世界 Y 相对起步值计算，无纠偏。初始朝向、全程航向及横移、足滑和回退均在逐回合表记录。

服务器独立复核原 24 起点。无设备和被动均走满 22/24、严格 0/24，各跌倒 2 次，均有 24/24 踝角硬失败，均无设备硬失败。严格要求连续 90 s、速度 0.81–0.99 m/s、终点侧移不超过 1 m、稳态左右交替且任意连续 5 s 双侧有着地，全部硬违规为零。开发需 22/24，正式需 27/30。

原型的 1.25 是第 65 维历史输入。只改变该输入的训练起点 30 s 对照中，两组各走满 5/6，均速由 {velocity[0]:.3f} 变成 {velocity[1]:.3f} m/s，仍有侧移。第 1–16 维为关节位置，第 17–34 维为速度，第 35–60 维为真实激活，第 61–64 维为足跟、足趾的右左接触读数除以当前总重，最后两维为横移及滤波侧速的双曲正切。旧髋矩没有写入人体输入。26 维动作按右 13、左 13 排列，从 −1 至 1 映射到 0 至 1。初始动作核对沿用兼容输入。后续速度目标固定为 0.90 m/s。

## 可追溯性与下一步

本机原场地四组 5 s 与 90 s CSV 均与存档逐字节相同。两台 Linux 机固定动作和两个 5 s 短轨迹逐字节相同。Linux 与本机原场地首次 20 ms 位置差小于 3×10⁻¹⁰ m，90 s 终点横向差最大约 1.21 m。不同架构的浮点轨迹随接触积分分离，后续统一在两台服务器比较，不混合平台结果。60 s 窗口项目 CPU 利用率均值 A 为 {utilization[0]:.1f}%，B 为 {utilization[1]:.1f}%，末批不足 60 s 单列。

训练 96 起点。原开发 24 曾参与 H1 选模，09、14、16 在首个动作前已超过 0.349 rad，原库最多只能严格通过 21/24。完整保留为历史诊断，未修改任何旧回合。按缺少干净开发库的规则，从同一参考的非测试区间重新生成完整步态，排除训练、原开发与挑战来源，先锁定顺序与初始合法性才考察候选。检查 {starts['attempts']} 个来源，新开发 24 个起点每层 4 个。另留 12 个未用于 H1 拟合的挑战起点复核。只有一个原始记录，不能声称跨人泛化。正式库只读封存元数据，6 层各 5 个，未读状态。

已核对[健康步态研究表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9669008/)及[官方条件表](https://doi.org/10.6084/m9.figshare.19714639.v1)，只使用 0.90 m/s 自选步态，排除指定步长和步频。[处理数据](https://doi.org/10.6084/m9.figshare.21341784.v1)按文件元数据为 CC0。开发被试 1–7，独立 8–10 仅封存。跑台记录只有 60 s，取 10 s 起至末帧的完整周期，另列前 10 s。仿真为平地，主窗口 10–90 s。七人留一法的第 90 百分位容差为下表所示，样本小且标志点和设备条件不同，未验证肌电。

|主指标|锁定容差|
|---|---:|
"""
    for key in LABELS:report+=f"|{key}|{ref['steady']['tolerance'][key]:.5f}|\n"
    report+="""
A1 先训练无设备与直接穿戴对照，处理起步、漂移、踝角和步态。走稳与真人门槛未同时满足时不得进入 A2。A0 不提供减负结论。
"""
    put(A0/'RESULTS.md',report)
    put(HERE.parent/'experiments/ankle_smat/A0/RESULTS.md',report)
    put(A0/'configs/environment.json',dict(python=sys.version,numpy=np.__version__,mujoco=mj.__version__,stage='frozen rollout',seed=None,base=P['base'],
        source={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.yaml','.md')}))
    put(A0/'manifest/selection.json',dict(index=median_index(),rule='median of across-condition median absolute end drift among all common finishes',failure=0))
    with atomic(A0/'Meeting.zip') as out,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in sorted(A0.rglob('*')):
            if p.is_file() and (p.name in ('RESULTS.md','gate.json','groups.csv','肌骨演示说明.md','correction.json') or p.suffix in ('.png','.svg','.mp4') or p.parent.name=='manifest'):
                z.write(p,p.relative_to(A0))
    with zipfile.ZipFile(A0/'Meeting.zip') as z:assert z.testzip() is None
    checksum(A0)
    print('A0 verified',hosts['A']['count'],hosts['B']['count'],sha(A0/'Meeting.zip'))
def checksum(directory):
    paths=sorted(p for p in directory.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS','.DS_Store') and not p.name.startswith('._'))
    put(directory/'SHA256SUMS',''.join(f'{sha(p)}  {p.relative_to(directory)}\n' for p in paths))
    for line in (directory/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);assert sha(directory/name)==expected
if __name__=='__main__':main()
