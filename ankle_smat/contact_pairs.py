"""Descriptive same-start kinematics after training. Never used for gating or benefit tests."""
from contact_study import landing_samples
from progress import *
NAMES=('sequential-047-bare','sequential-056-bare')
def matched():
    direct=STAGE/'evaluation/A'
    jobs=[]
    for name in NAMES:
        root=direct/name
        digests={l.split('  ',1)[1]:l.split('  ',1)[0] for l in (STAGE/'manifest'/f'A-{name}.sha256').read_text().splitlines()}
        def check(p):
            assert sha(p)==digests[str(p.relative_to(ROOT))]
            return read(p)
        gate=check(root/'gate.json')
        assert gate['group']=='dev' and gate['n']==24 and gate['mode']=='bare' and gate['input_speed']==.90
        assert gate['protocol']==sha(HERE/'protocol.yaml') and gate['reference']==sha(ROOT/'reference/dev_reference.npz')
        assert gate['weights']==sha(STAGE/'checkpoints/A'/name/'latest.npz')
        items={}
        for i in range(24):
            path=root/'90'/f'{i:02}.json'
            r=check(path)
            assert r['index']==i and r['policy']==gate['weights'] and r['single_reset']
            items[i]=dict(strict=r['strict'],hard=r['hard'],fall=r['fall'],init=r['init_hash'])
            if r['strict']:
                assert r['nsub']==108000 and sha(path.with_suffix('.npz'))==r['trajectory']
                with np.load(path.with_suffix('.npz')) as v:
                    items[i].update(impact=landing_samples(v),worst=np.array(r['steady']['worst']))
        jobs.append((gate,items))
    assert all(jobs[0][1][i]['init']==jobs[1][1][i]['init'] for i in range(24))
    both=[i for i in range(24) if all(items[i]['strict'] for g,items in jobs)]
    assert both
    return jobs,both
def run():
    jobs,ids=matched()
    measures=[];rows=[];labels=['heel_z_m','heel_vz_m_s','flexion_deg','flexion_velocity_deg_s','rectfem_act','rectfem_exc','rectfem_exc_over_99_fraction']
    for g,items in jobs:
        for i in ids:
            for j,s in enumerate('RL'):
                rows.append(dict(job=g['job'],start=i,side=s,**dict(zip(labels,items[i]['impact'][j]))))
        measures.append(dict(job=g['job'],strict=g['strict'],completed=g['complete'],fall=g['fall'],hard=g['hard'],
             impact=np.mean([items[i]['impact'] for i in ids],0),paired_median=np.median([items[i]['worst'] for i in ids],0),
             fall_ids=[i for i in items if items[i]['fall']],hard_ids=[i for i in items if items[i]['hard']]))
    folder=STAGE/'evaluation/diagnostics'
    put(folder/'contact_pairs.json',dict(included=ids,excluded=sorted(set(range(24))-set(ids)),data=measures,code=sha(__file__)))
    table(folder/'contact_pairs.csv',rows)
    lines=['## 放慢脚跟下落后，步态发生了什么','',
        '比较无设备的第 47 段和第 56 段。后者在训练奖励中加入脚跟接近地面时下落过快的代价，继续使用同一套人体、接触参数和评估标准。','',
        '|候选|走满 90 秒|严格走稳|跌倒|硬违规|',
        '|---|---:|---:|---:|---:|']
    for key,g in zip([47,56],measures):
        lines.append(f"|第 {key} 段|{g['completed']}/24|{g['strict']}/24|{g['fall']}/24|{g['hard']}/24|")
    lines+=['',f"下面仅在两者都严格走稳的 {len(ids)} 个配对起点上比较，另有 {24-len(ids)} 个起点未进入配对。脚跟速度取确认触地前 40 到 20 毫秒，向上为正。膝角和股直肌激活取确认触地前 60 毫秒。对各回合的完整窗口先求平均，再等权汇总。角度为负表示超过模型的伸直零位。",'',
       '|候选|腿侧|脚跟垂直速度 m/s|屈膝角 °|股直肌激活|',
       '|---|---|---:|---:|---:|']
    for key,g in zip([47,56],measures):
        for side,m in zip(('右','左'),g['impact']):
            lines.append(f"|第 {key} 段|{side}|{m[1]:+.3f}|{m[2]:+.2f}|{m[4]:.3f}|")
    a,b=measures
    assert (b['impact'][:,1]>a['impact'][:,1]).all() and (b['impact'][:,1]<0).all()
    assert a['fall_ids']==b['fall_ids'] and set(b['hard_ids'])<=set(b['fall_ids'])
    lines+=['',f"在共同走稳的起点上，两脚的平均下落速度都减小了。按较差侧统计的垂直地面反力曲线误差中位数从体重的 {a['paired_median'][3]:.3f} 倍变为 {b['paired_median'][3]:.3f} 倍，仍高于容差 {target()['tol'][3]:.3f} 倍。",'',
       '同样的 4 个起点仍然跌倒。第 56 段的 3 个硬违规都发生在跌倒回合中。两个候选来自同一条开发训练路线，差异用于定位问题，不能作为某一奖励项具有独立因果效果的证据，也不能推断外骨骼减负。']
    (folder/'CONTACT-PAIRS.md').write_text('\n'.join(lines)+'\n')
    print(len(ids),[np.round(m['impact'][:,1],3).tolist() for m in measures])
if __name__=='__main__':run()
