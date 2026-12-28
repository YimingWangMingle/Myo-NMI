"""Build the private H2 tables, aggregate report, meeting materials and checksums."""
from h2stats import *
from h2plots import plots,show
from h2archive import streamsha
import zipfile,shutil

def pct(v):
    return show(v,'+.3f')+'%' if v is not None else '—'
def ci(v):
    if v['J_lo'] is None:return '不足 10 对'
    return f"[{v['J_lo']:+.3f}, {v['J_hi']:+.3f}]"
def effect(v):
    return f"{pct(v['J_pct'])}，n={v['n']}，95% 区间 {ci(v)}" if v else '无符合要求的候选'
def fmt(v):
    return show(v,'.4f')
def reason(v):
    if not v:return '无可用方案'
    if v['identical']:return '同一分支，差值为零' if v['n'] else '同一分支，无有效配对'
    if v['n']<10:return '证据不足'
    if v['positive']:return '开发集正向信号'
    fail=[]
    if v['J_lo']<=0:fail.append('区间下界未大于零')
    if v['passed_test']<v['passed_ref']:fail.append('通过减少')
    if v['falls_test']>v['falls_ref']:fail.append('跌倒增加')
    if v['speed_MAE_test']>v['speed_MAE_ref']:fail.append('速度误差增加')
    if v['severe_test'] or v['severe_ref']:fail.append('严重违规')
    return '、'.join(fail)
def write_report(s):
    m=[]
    def add(*lines):
        m.extend(lines)
        m.append('')
    def grid(header,rows):
        head=header.split('|')
        m.append('| '+' | '.join(head)+' |')
        m.append('|'+'|'.join(['---']*len(head))+'|')
        for r in rows:
            assert len(r)==len(head),(r,header)
            m.append('| '+' | '.join(str(v) for v in r)+' |')
        m.append('')
    r=s.audit
    pp=s.results
    primary=pp['Phase-Passive','Mild','']
    base=s.cond['Normal',P]
    follow=next(v for v in s.conditions if v['split']=='challenge')
    dev=[v for v in s.rows if v['split']=='wide']
    added=get(R/'auxiliary.json')
    starts=sum(x['start'] for x in r['assignments'].values())
    retries=sum(x['exception'] for x in r['assignments'].values())
    executions=sum(x['done'] for x in r['assignments'].values())
    assert added['total']==40
    same=[c for c in CAP[:4] if s.look[c]==s.uni and s.uni]
    positive=[c for c in CAP[:4] if pp.get(('lookup-uniform',c,''),{}).get('positive')]
    assert len(dev)==816
    add('# H2｜冻结人体策略后的肌力变化与外骨骼辅助',
        '同一运动记录上的仿真开发评估。开发与校准各用 24 个来源，另用 12 个来源复核。测量的是脚本化主动产力变化与单位前进距离的激活平方积分。')
    add('## 主要结果')
    add('**E1**　'+'、'.join(c+' '+str(s.cond[c,P]['passed'])+'/24' for c in CAP)+'。'
        +f" 单列 challenge 为 {follow['passed']}/12。前 20 秒各肌力条件的被动轨迹完全一致。")
    conclusion='达到开发集正向信号判据' if primary['positive'] else '未证实减负'
    add(f"**E2**　Mild 下 Phase 相对 Passive 的配对减负率为 {effect(primary)}。{conclusion}。")
    if not s.uni and not any(s.look.values()):
        add('**E3**　五条主动曲线在四种肌力下均因绑带超限被校准规则排除。统一与查表方案都未选出，无法估计肌力信息的增益。')
    else:
        add('**E3**　训练来源锁定的统一曲线为 '+str(s.uni)+'。四条件中有 '+str(len(same))+' 个查表结果与统一曲线相同。'
            +('、'.join(positive)+' 满足开发集正向信号判据。' if positive else '没有条件满足查表优于统一曲线的完整判据。'))
    add('## E1　被动穿戴的能力边界',
        '通过计数包含全部起点。到达取相应秒数的已积分步数。速度和终点绝对侧移中位数仅在走满者上计算。')
    grid('条件|20 s|50 s|60 s|走满|严格通过|跌倒|绑带超限|严重违规|均速 m/s|终点侧移 m',
        [[c,v['at20'],v['at50'],v['at60'],v['completed'],v['passed'],v['falls'],v['gap50'],v['severe'],
          fmt(v['speed']),fmt(v['med_end_abs_dy'])] for c,v in [(c,s.cond[c,P]) for c in CAP]+[('challenge · Normal (12)',follow)]])
    grid('跌倒区间|0–5 s|5–20 s|20–50 s|50–60 s|60–90 s',
         [[c]+[v[f'fall_{l}_{h}'] for l,h in zip([0,5,20,50,60],[5,20,50,60,90])] for c,v in
          [(c,s.cond[c,P]) for c in CAP]+[('challenge · Normal',follow)]])
    add('被动 Normal 逐例复现 H1 的 22/24。00 和 19 在首秒跌倒，19 的绑带峰值约 58.43 mm。'
        '该超限进入全部超限计数。原严重违规口径仅对走满者应用 50 mm 绑带阈值，另对全体检查执行和髋限位。'
        '前 20 秒失败发生在降力前。Moderate 与 Severe 仅为模型压力测试。')
    add('**完成后仍未通过的原因**　'+'。'.join(
        f"{c} 走满 {s.cond[c,P]['completed']} 例，其中 {s.cond[c,P]['drift_over_1']} 例终点绝对侧移超过 1 m，"
        f"{s.cond[c,P]['speed_fail']} 例均速越界，{s.cond[c,P]['alt_fail']} 例交替触地不足"
        for c in CAP[4:])+'。各失败原因可能重叠。两组均无严格有效配对，不能给出配对减负结论。')
    add('### 肌肉负担分解',
        '同源严格通过且速度匹配的 90 秒样本。ΔJ 为各组相对 Normal 的平均绝对变化，单位 s/m。正值代表负担增加。'
        '末列列出平均增加最多的三块肌肉，结果仅作探索，目标四肌与其他 22 肌之和等于总体。')
    def muscles(c):
        z=sorted([v for v in s.muscle if v['comparison']=='capacity-Normal' and v['cap']==c and v['window']=='w0_90'
                  and v['delta_J'] is not None and v['delta_J']>0],key=lambda v:-v['delta_J'])
        return '、'.join(f"{v['muscle']} +{v['delta_J']:.4f}" for v in z[:3]) or '—'
    grid('相对 Normal|配对 n|全体 ΔJ|目标四肌 ΔJ|其他 22 肌 ΔJ|减负率|95% 区间 %|增加较多的肌肉',
         [[c,v['n'],fmt(v['J_delta']),fmt(v['J4_delta']),fmt(v['J22_delta']),pct(v['J_pct']),ci(v),muscles(c)]
          for c in CAP[1:] for v in [pp['capacity-Normal',c,'']]])
    grid('条件|0–20 s|20–50 s|50–60 s|60–90 s|20–90 s',
         [[c]+[fmt(pp['capacity-Normal',c,win(a,b)]['J_delta'])+' ('+str(pp['capacity-Normal',c,win(a,b)]['n'])+')'
                for a,b in [(0,20),(20,50),(50,60),(60,90),(20,90)]] for c in CAP[1:]])
    mild=pp['capacity-Normal','Mild','']
    if mild['J_delta'] and mild['J_delta']>0 and mild['J22_delta']>0:
        add(f"轻度不对称降力时，配对 J 平均增加 {mild['J_delta']:.4f} s/m。目标四肌增加 {mild['J4_delta']:.4f} s/m，"
            f"其余 22 肌贡献总增量的 {100*mild['J22_delta']/mild['J_delta']:.1f}%。双侧趾长屈肌的增量较大。"
            "这提示其他肌群可能承担了部分代偿。单位距离指标也受行走速度影响。")
    add('上表列出各时间窗 ΔJ 与有效对数。每窗重新检查速度和距离，不能用不同样本构成和步态阶段的均值推断因果。')
    add('![Capacity and survival](figures/01_capacity.png)','![Muscle groups](figures/04_muscles.png)')
    add('下图仅描述每个条件内完整走过相应一秒时间窗者的激活平方和，灰线给出该窗人数。'
        '构成随时间变化，未对这些非配对曲线做推断，不能据此判断减负。')
    add('![Activation over time](figures/07_activation.png)')
    add('## E2　同起点外骨骼辅助',
        '四种控制器全程不读肌力。表内走满、通过、跌倒均以 24 为分母。负担均值与力矩、机械功只在完成组计算，减负结论使用后面的配对结果。')
    grid('条件|控制器|走满|通过|跌倒|超限|严重|J s/m|电机 RMS L/R N·m|正功 J|负功 J|回退 %',
        [[c,a,v['completed'],v['passed'],v['falls'],v['gap50'],v['severe'],fmt(v['J']),
          fmt(v['motor_rms_L_Nm'])+' / '+fmt(v['motor_rms_R_Nm']),fmt(v['positive_J']),fmt(v['negative_J']),
          show(100*v['fallback'],'.1f') if v['fallback'] is not None else '—']
           for c in CAP[:4] for a in ALL[:4] for v in [s.cond[c,a]]])
    def comp(v):
        return [v['cap'],v['comparison'],v['common_complete'],v['common_strict'],v['n'],v['test_only'],v['ref_only'],
                pct(v['J_pct']),ci(v),fmt(v['speed_MAE_test'])+' / '+fmt(v['speed_MAE_ref']),reason(v)]
    head='条件|方案−对照|共同走满|共同严格|匹配 n|仅方案通过|仅对照通过|减负率|95% 区间 %|速度 MAE 方案 / 对照|判定'
    grid(head,[comp(pp[tag,c,'']) for c in CAP[:4] for tag in ('Fixed-Passive','Phase-Passive','Nominal-Passive','Phase-Fixed')])
    signals=sum(pp[a+'-Passive',c,'']['positive'] for c in CAP[:4] for a in (F,Y,M))
    add(f"12 项主动控制器与 Passive 的同条件比较中，{signals} 项满足全部正向判据。"
        "Mild 下 Phase 保持了通过数，但主窗和两个附加窗的区间均跨过零。Fixed 的平均减负率略为正，严格通过减少两例且出现严重违规。"
        "Nominal 的严格通过减少三例。")
    add('Phase 对 Fixed 单独检验实时触地反馈。Nominal 为旧 4 维策略迁移。'
        '髋部传递力矩包含被动绑带作用，主动与被动在相同时刻可能处于不同步态相位。电机输出或正功本身无法证明人体减负。')
    add('![Assistance](figures/02_assistance.png)','![Transfer](figures/05_transmission.png)')
    add('## E3　肌力信息与有限曲线库',
        '统一曲线和分条件曲线仅依据 24 个训练来源的 480 条主动回合选择。对称 Phase 为配对参照，Passive 不参与选优。'
        '不同条件独立报告，未把同一来源在四种条件的结果当作 96 个独立样本。')
    if not s.uni and not any(s.look.values()):
        add('每个格子为严格通过数 / 走满数 / 严重违规数。每个格子的分母均为 24，触发严重违规的候选在排序前剔除。')
        grid('校准条件|Phase|Left|Right|Lead|Lag',[[c]+[
             f"{v['passed']} / {v['full']} / {v['severe']}" for v in s.choice['lookup'][c]['scores']] for c in CAP[:4]])
        assert len(s.screen)==2 and all(q['same_2s'] and q['n']==20 and q['all_full_gap'] for q in s.screen)
        add('**排除原因**　40 条严重违规集中在同两个校准起点。两者各自的 20 条主动轨迹在前两秒具有完全相同的绑带间隙。'
            '首次越限发生在下表所示的 20 ms 控制区间内，早于肌力下降与分支切换。相同起点的正常被动校准也越限。'
            '这将问题定位到起步与装置耦合阶段，现有证据无法区分初始接触状态和后续瞬态传力的具体贡献。')
        grid('校准例|主动首次越限 s|主动峰值 mm|被动首次越限 s|被动峰值 mm|峰值侧',
            [[j+1]+[u for v in (q['active'],q['passive']) for u in
            (f"{v['first_s']:.2f}–{v['first_s']+.02:.2f}",f"{v['peak_mm']:.3f}")]+[q['active']['side']] for j,q in enumerate(s.screen)])
        add('统一曲线和四种查表分支均无合规候选。查表对统一、左右交换诊断均不可估计，不能写为零收益。'
            '04 号视频明确标为未入选，仅展示 Mild 与 Mirrored 的同源 Passive 和 Phase 参照。'
            '下表和热图完整保留原 4×6 开发矩阵，未用于反向选曲线。')
    else:
        grid('校准范围|锁定曲线|严格通过|走满|对 Phase 的配对数|等权平均减负率',
            [[c,str(q['chosen']),v['passed'],v['full'],' / '.join(map(str,v['n'])),pct(v['mean'])]
              for c,q in [('统一',s.choice['uniform'])]+[(c,s.choice['lookup'][c]) for c in CAP[:4]]
              for v in [next((v for v in q['scores'] if v['ctl']==q['chosen']),dict(passed='—',full='—',n=[],mean=None))]])
        grid('条件|系统|实际选择|统一|通过 方案 / 对照|跌倒 方案 / 对照|n|减负率|95% 区间 %|判定',
            [[c,label,str(ctl),str(s.uni),str(v['passed_test'])+' / '+str(v['passed_ref']),
              str(v['falls_test'])+' / '+str(v['falls_ref']),v['n'],pct(v['J_pct']),ci(v),reason(v)]
             for c in CAP[:4] for label,tag,ctl in [('查表','lookup-uniform',s.look[c]),('交换左右','swapped-uniform',s.swap[c])]
             for v in [pp.get((tag,c,''))] if v is not None])
        if s.unavailable:add('存在无合规候选的条件。相关比较在审计清单列为缺失，未用近似曲线替代。')
        add('所有主动分支在前 20 秒使用相同 Phase，随后 1 秒线性混合。每步依据当前左右能力判别，交换信息时物理肌力保持原值。'
            '在该脚本中，20 秒后的下降模式保持一致，逐步校验分支等价后直接复用原始闭环轨迹。同一曲线的比较只产生零差值。'
            '热图的单格优劣不用于选择策略。')
    grid('条件|曲线|严格通过|跌倒|超限|严重|相对 Passive 的 n|减负率|95% 区间 %|RMS L / R N·m|正 / 负功 J',
          [[c,a,v['passed'],v['falls'],v['gap50'],v['severe'],u['n'],pct(u['J_pct']),ci(u),
            fmt(v['motor_rms_L_Nm'])+' / '+fmt(v['motor_rms_R_Nm']),fmt(v['positive_J'])+' / '+fmt(v['negative_J'])]
           for c in CAP[:4] for a in [P]+ACT for v in [s.cond[c,a]] for u in [pp[a+'-Passive',c,'']]])
    cells=[pp[a+'-Passive',c,'']['J_pct'] for a in ACT for c in CAP[:4]]
    if None not in cells and max(cells)<0:
        add('开发矩阵中 20 个主动格的平均减负率均为负值。该描述没有校准选优效力，也不能排除其他助力曲线有收益。')
    add('![Library](figures/03_library.png)','![Lookup](figures/06_lookup.png)')
    add('## 重点比较的敏感性分析',
        '主窗为 0–90 秒。每个附加窗仍要求双方完整回合严格通过，重新检查窗内速度差与前进距离。')
    grid('条件|比较|时间 s|n|减负率|95% 区间 %|ΔJ 四肌|ΔJ 其他|判定',
         [[v['cap'],v['comparison'],v['window'][1:].replace('_','–'),v['n'],pct(v['J_pct']),ci(v),
           fmt(v['J4_delta']),fmt(v['J22_delta']),reason(v)] for v in s.pairs if v['comparison']=='lookup-uniform'
           or (v['comparison']=='Phase-Passive' and v['cap']=='Mild')])
    add('## 审计与解释边界',
        f"- 冻结 H1 A 线 7,995,392 步入选权重和 C2 4 维 Nominal。H2 训练步数为零。H1 基线提交为 {BASE}。",
        f"- 1,308 条唯一任务包含 wide 816、challenge 12、校准 480。1,596 个逻辑任务复用 288 条。"
        f" 双机分工为 A {r['assignments']['A']['n']} 条、B {r['assignments']['B']['n']} 条。",
        f"- 主队列含 2 条跨机复核，启动 {starts} 次，完成 {executions} 次，记录异常 {retries} 次。另有 24 条周期校准、16 条冒烟。"
        f" 补存辅助时序时逐条复核 {added['total']} 条相同轨迹，未计入新样本。主队列墙钟 {r['wall_s']/60:.1f} 分钟。",
        f"- 1,308 条中严格通过 {sum(v['passed'] for v in s.rows)} 条，跌倒 {sum(v['fall'] for v in s.rows)} 条，"
        f"绑带超限 {sum(v['gap50'] for v in s.rows)} 条，严重违规 {sum(v['severe'] for v in s.rows)} 条。仅作任务核账。",
        f"- 双机运行前后模型、物理指纹和同输入动作一致，最大动作差为 0。复核两例完整轨迹一致。"
        f" {r['prefix_groups']} 个同源同控制前缀组一致，包括五条主动曲线。未加载封存的 30 个正式起点。",
        '- 负担 J 为 1,200 Hz 积分的 26 肌激活平方和除以前进距离。目标为双侧臀大肌和跨髋腘绳肌。'
        '双方严格通过、同一来源、速度差不超过 0.03 m/s 才计入。每对计算 100 × (1 − J方案 / J对照)，再求平均。',
        '- n ≥ 10 时按来源有放回重采样 10,000 次，种子 5601，报告双侧 95% 百分位区间。'
        '下界大于零、通过不减、跌倒不增、配对速度 MAE 不增、无严重违规才标为开发集正向信号。',
        '- 预设主要问题为 Mild 下 Phase 相对 Passive，以及各肌力状态下查表相对统一曲线。其余为探索性。'
        '全部来源来自同一运动记录。结果不能证明真人生理疲劳、真实代谢节省、Context PPO 的效果或正式独立验收。')
    add('## 建议',
        '优先排查首秒起步姿态、绑带峰值和侧移。'
        +('在新的独立开发来源上复核预设方向，并检查速度与肌肉代偿。' if positive or primary['positive'] else
          '先在训练来源检验助力相位、有效传力和剂量差异能否产生可重复的减负，再决定是否继续研究条件化控制。'))
    put(O/'RESULTS.md','\n'.join(m).replace('。 ','。').replace(')\n![',')\n\n![')+'\n')
    summary_data=dict(base=base,challenge=follow,e1=[s.cond[c,P] for c in CAP],
          e2=[pp[tag,'Mild',''] for tag in ['Fixed-Passive','Phase-Passive','Nominal-Passive','Phase-Fixed']],
          e3=[pp.get(('lookup-uniform',c,'')) for c in CAP[:4]],uniform=s.uni,lookup=s.look,
          positive=positive,duration=r['wall_s'],n=1308,falls=sum(v['fall'] for v in s.rows),
          strict=sum(v['passed'] for v in s.rows),gap=sum(v['gap50'] for v in s.rows))
    put(O/'brief.json',summary_data)

def finish():
    files=[v for v in get(O/'video_manifest.json')['files']]
    assert len(files)==5
    for v in files:
        assert v['full_decode'] and streamsha(O/'videos'/v['file'])==v['sha256']
    for n in ('protocol.json','manifest.csv','choice.json','sources.json','reproduced.json','identity.json',
              'crosscheck.json','locked.json','wave.json','smoke.json','auxiliary.json'):
        shutil.copy2(R/n,O/n)
    repro=(SRC/'H2_REPRODUCE.md').read_text()
    root='https://github.com/YimingWangMingle/Myo-NMI/blob/feature/h2-frozen-human-eval/'
    for name in ('REPRODUCE.md','C2_REPRODUCE.md'):repro=repro.replace(']('+name+')',']('+root+name+')')
    put(O/'REPRODUCE.md',repro.replace('](experiments/H2/RESULTS.md)','](RESULTS.md)'))
    docs=['RESULTS.md','REPRODUCE.md','video_manifest.json','conditions.csv','paired.csv']
    print('packaging meeting bundle',flush=True)
    zipfile_path=R/'H2_meeting.zip'
    with zipfile.ZipFile(zipfile_path.with_suffix('.part'),'w',compression=zipfile.ZIP_STORED) as z:
        for x in sorted([O/n for n in docs]+list((O/'figures').glob('*'))+list((O/'videos').glob('*.mp4'))):
            z.write(x,x.relative_to(O))
    zipfile_path.with_suffix('.part').replace(zipfile_path)
    with zipfile.ZipFile(zipfile_path) as z:assert z.testzip() is None
    files=[x for x in sorted(O.rglob('*')) if x.is_file() and x.name!='SHA256SUMS']
    put(O/'SHA256SUMS',''.join(f'{streamsha(x)}  {x.relative_to(O)}\n' for x in files))
    put(R/'handoff.sha',''.join(f'{streamsha(x)}  {x.relative_to(R)}\n' for x in (O/'SHA256SUMS',zipfile_path)))
    print('ready',len(files),streamsha(O/'SHA256SUMS'))

if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='finish':finish()
    else:
        study=Study()
        study.analyze()
        write_report(study)
        if 'tables' not in sys.argv:plots(study)

