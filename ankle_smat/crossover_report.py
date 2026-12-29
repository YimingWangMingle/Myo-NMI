"""Summarize only complete independent diagnostic sweeps of the 96 training starts."""
from evaluate import *
def summarize_sets(directories):
    rows=[];seen={};states={};expected=sha(SEED/'train.npz')
    sources=bank('train')['source']
    for root in directories:
        sums={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (root/'SHA256SUMS').read_text().splitlines()}
        for folder in sorted(root.glob('A1/support/*/landing/*')):
            paths=[folder/f'{i:02}.json' for i in range(96)]
            if not all(p.is_file() for p in paths):continue
            name=folder.name.split('-cross-')[0]
            role=folder.parents[1].name
            if role not in ('A','B'):raise ValueError('role')
            cp=SEED/'h1_selected.npz' if name=='h1' else STAGE/'checkpoints'/role/name/'latest.npz'
            if not cp.is_file():continue
            policy=sha(cp)
            data=[]
            for i,p in enumerate(paths):
                assert sha(p)==sums[str(p.relative_to(root))]
                r=read(p)
                assert r['selection'] is False and r['train_only'] and r['version']==P['version']
                assert r['index']==i and r['source']==sources[i] and r['starts']==expected
                assert r['weights']==policy and r['single_reset'] and r['elapsed_s']<=8.+1.e-8
                assert r['fall'] or abs(r['elapsed_s']-8.)<1.e-8
                assert r['init_hash']==states.setdefault(i,r['init_hash'])
                data.append(r)
            modes={r['mode'] for r in data}
            assert len(modes)==1 and len(data)==96
            mode=modes.pop()
            expected_mode=folder.name.split('-cross-')[-1] if '-cross-' in folder.name else ('bare' if role=='A' else 'passive')
            assert mode==expected_mode
            key=(name,mode)
            hashes=[sums[str(p.relative_to(root))] for p in paths]
            if key in seen:
                assert seen[key]==hashes
                continue
            seen[key]=hashes
            legal=[r for r in data if not r['initial_over']]
            rows.append(dict(candidate=name,mode=mode,full_count=96,initial_legal=len(legal),fall=sum(r['fall'] for r in data),
                    hard=sum(r['hard'] for r in data),new_100ms=sum(r['first_100ms_over'] for r in legal),
                    legal_hard=sum(r['hard'] for r in legal),legal_fall=sum(r['fall'] for r in legal),
                    force_rmse=np.median([r['sensor_rmse_BW'] for r in data],axis=0),weights=policy,sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest()))
    return sorted(rows,key=lambda r:(r['candidate'],['bare','mass','passive'].index(r['mode'])))
def main():
    dst=STAGE/'evaluation/diagnostics'
    sets=summarize_sets(sorted(p.parent for p in (STAGE/'landing').glob('*/SHA256SUMS')))
    if not sets:raise RuntimeError('No full sweeps')
    table(dst/'training-only.csv',sets)
    t=['# A1 训练起点诊断','',
       '每行使用完整 96 个训练起点，各走最多 8 秒。不同设备组使用相同的初态。每份记录均与训练库、模型和文件校验单比对。表中只纳入已收齐 96 条的组合，不以短回放选模或估计减负。','',
       '|固定权重|条件|起点数|跌倒|硬违规|起始踝角合法|合法起点首 100 ms 新越界|合法起点全段硬违规|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    for z in sets:
        name=dict(bare='无设备',mass='仅质量',passive='完整零指令')[z['mode']]
        t.append(f"|{z['candidate']}|{name}|96|{z['fall']}|{z['hard']}|{z['initial_legal']}|{z['new_100ms']}|{z['legal_hard']}|")
    t+=['','起点合法子组用于区分控制前已越界和控制后的新越界。原始起点和失败均保留。第 9 段无设备候选的三组回放使用同一策略，没有用新设备条件更新策略。训练来源与开发验收分开。']
    put(dst/'TRAINING-ONLY.md','\n'.join(t)+'\n')
    print(len(sets),'verified complete training-bank sweeps')
if __name__=='__main__':main()
