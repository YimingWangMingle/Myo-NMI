"""Audit evidence for A1 review. A report cannot promote a model or release the held-out cohort."""
from progress import *
def audit():
    d=read(STAGE/'decision.json')
    assert d['formal']=='sealed' and not d['active_training_permitted'] and not d['eligible_for_release_audit']
    cand=d['best']['bare']
    assert cand['job']=='sequential-056-bare' and not cand['development_pass']
    n=d['verified_full_blocks']['A']
    items=[];used=set();repeats=[]
    for k in range(1,n+1):
        job=f'sequential-{k:03}-bare'
        base=STAGE/'evaluation/A'/job
        digests={l.split('  ',1)[1]:l.split('  ',1)[0] for l in (STAGE/'manifest'/('A-'+job+'.sha256')).read_text().splitlines()}
        def checked(p):
            assert sha(p)==digests[str(p.relative_to(ROOT))]
            return read(p)
        g=checked(base/'gate.json')
        assert g['group']=='dev' and g['n']==24 and g['mode']=='bare' and not g['development_pass']
        assert g['protocol']==sha(HERE/'protocol.yaml') and g['reference']==sha(ROOT/'reference/dev_reference.npz')
        assert g['weights']==sha(STAGE/'checkpoints/A'/job/'latest.npz')
        cfg=checked(STAGE/'checkpoints/A'/job/'config.json')
        assert cfg['seed']==5601 and cfg['steps']==BLOCK
        if g['weights'] in used:repeats.append(k);continue
        used.add(g['weights'])
        rows=[checked(base/'90'/f'{i:02}.json') for i in range(24)]
        assert sum(row['strict'] for row in rows)==g['strict']
        for i,r in enumerate(rows):
            assert r['policy']==g['weights'] and r['index']==i and r['single_reset'] and r['horizon_s']==90
            if items:assert r['init_hash']==items[0][1][i]['init_hash']
        items.append((g,rows,k,cfg))
    assert max(items,key=lambda x:x[0]['rank'])[0]['weights']==cand['weights']
    out=[]
    for i in range(24):
        r=[v[i] for g,v,k,c in items]
        out.append(dict(start=i,weights=len(r),falls=sum(a['fall'] for a in r),strict=sum(a['strict'] for a in r),
             hard=sum(a['hard'] for a in r),min_s=min(a['elapsed_s'] for a in r),max_s=max(a['elapsed_s'] for a in r)))
    diag=STAGE/'evaluation/diagnostics'
    table(diag/'repeat-failure.csv',out)
    fail=[r for r in out if r['falls']==len(items)]
    strict=[v['median'] for v,r,k,c in items if v.get('median') is not None]
    minima=np.min(strict,axis=0)
    tol=target()['tol']
    selected=next(v for v,r,k,c in items if v['job']==cand['job'])
    assert len(fail)>=3 and selected['strict']==20
    stats=read(STAGE/'live.json')
    assert stats['selected']['A']==selected['job']
    last=d['verified_full_blocks']['B']
    labels=['髋角 °','膝角 °','踝角 °','垂直地面反力，体重倍数','步频，步/分','步长 / 腿长','支撑相比例']
    lines=['## A1 未放行的原因','',
        f'这份快照已核验无设备训练 {n} 段，共 {n*BLOCK:,} 个新增环境步，包含回滚前的探索分支。直接被动穿戴对照已核验 {last} 段，共 {last*BLOCK:,} 步。两条分支预算尚未配平，不作效果比较。','',
        f"无设备组去除完全相同的策略权重后，保留 {len(used)} 组不同权重。重复段为 {', '.join(map(str,repeats)) or '无'}。各组均从相同的 24 个开发初态起步，不能当作独立被试或独立训练种子。",'',
        '### 同一批起点反复失败','',
        '|开发起点|跌倒 / 权重数|硬违规 / 权重数|最短至最长持续时间 s|','|---|---:|---:|---:|']
    for r in fail:lines.append(f"|{r['start']:02}|{r['falls']}/{len(used)}|{r['hard']}/{len(used)}|{r['min_s']:.3f}–{r['max_s']:.3f}|")
    lines+=['',f'所有已测权重都在这 {len(fail)} 个开发起点跌倒。即使其余起点全部走稳，仍只能达到 {24-len(fail)}/24，低于要求的 22/24。这个上限只描述已测策略的共同失败，不能证明其他策略也无法恢复。开发起点没有用于采样训练。','',
        '### 走稳回合与真人参考的差距','',
        f'共有 {len(strict)} 组不同权重具备可计算的走稳回合。最后一列是各指标在这些权重中的最低中位误差，各列可能来自不同策略，也可能只来自少量走稳回合。验收只看同一个候选是否全部达标。','',
        '|指标|真人容差|入选第 56 段|各指标最低误差|','|---|---:|---:|---:|']
    for l,t,s,m in zip(labels,tol,selected['median'],minima):lines.append(f'|{l}|{t:.4f}|{s:.4f}|{m:.4f}|')
    lines+=['','### 继承关系与复查','',
        '第 56 段加入了脚跟过快下落的代价。随后检验了伸膝时的股直肌指令、伸膝末期角速度和起步探索的时间结构。表中每行均使用原版全量评估器。', '',
        '|段号|训练因素|严格通过|跌倒|硬违规|真人步态通过|','|---:|---|---:|---:|---:|---|']
    names={'heel_descent':'脚跟下落','extensor_lock':'伸膝时股直肌指令','terminal_velocity':'伸膝末期角速度','correlated_onset':'起步时相关探索'}
    for g,rows,k,c in items:
        if k<55:continue
        key=names.get(c['repair'][-1],c['repair'][-1])
        lines.append(f"|{k}|{key}|{g['strict']}/24|{g['fall']}|{g['hard']}|{'是' if g['gait'] else '否'}|")
    lines+=['','第 56 段仍是开发候选。对应的 A1 仅质量与完整被动顺序训练尚未放行。主动助力、共同适应和肌力下降评估均未开展。30 个正式测试起点与 3 名独立真人仍然封存。']
    (diag/'PLATEAU.md').write_text('\n'.join(lines)+'\n')
    put(diag/'plateau.json',dict(verified=d['verified_full_blocks'],unique=len(used),duplicate=repeats,
          shared_falls=fail,distinct_with_metrics=len(strict),minima=minima,limits=tol,
          selected=selected,release=False,script=sha(__file__),decision=sha(STAGE/'decision.json')))
    print(n,last,len(used),[r['start'] for r in fail],repeats,np.round(minima,3))
if __name__=='__main__':audit()
