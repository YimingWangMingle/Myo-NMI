"""Summarize the fixed 96-start training probes once per distinct unassisted actor."""
from evaluate import *
def review(root):
    checks={k.split('  ',1)[1]:k.split('  ',1)[0] for k in (root/'SHA256SUMS').read_text().splitlines()}
    def verified(f):
        assert sha(f)==checks[str(f.relative_to(root))]
        return read(f)
    fp=sha(SEED/'train.npz')
    b=bank('train')
    actors={};starts={};extra=[]
    for k in range(1,69):
        name=f'sequential-{k:03}-bare'
        folder=root/'A1/support/A/landing'/name
        key=sha(STAGE/'checkpoints/A'/name/'latest.npz')
        assert key==read(STAGE/'evaluation/A'/name/'gate.json')['weights']
        group=[]
        for i in range(96):
            r=verified(folder/f'{i:02}.json')
            assert r['starts']==fp and r['index']==i and r['source']==b['source'][i] and r['weights']==key
            assert r['init_hash']==starts.setdefault(i,r['init_hash']) and r['version']==P['version']
            assert r['mode']=='bare' and r['train_only'] and not r['selection'] and r['single_reset']
            assert 0.<r['elapsed_s']<=8.000001 and (r['fall'] or abs(r['elapsed_s']-8.)<1.e-6)
            group.append((r['fall'],r['hard'],r['elapsed_s'],r['initial_over']))
        if key in actors:
            assert group==actors[key]
            extra.append(k)
        else:actors[key]=group
    assert len(actors)==67 and extra==[7]
    data=[]
    for i,rows in enumerate(zip(*actors.values())):
        falls,hard,elapsed,invalid=zip(*rows)
        assert len(set(invalid))==1
        data.append(dict(index=i,policies=len(actors),falls=sum(falls),early=sum(f and t<5 for f,t in zip(falls,elapsed)),
                 hard=sum(hard),invalid_t0=invalid[0],min_s=min(elapsed),max_s=max(elapsed)))
    return data
def main():
    root=max((STAGE/'landing').glob('A-*/SHA256SUMS'),key=lambda f:f.stat().st_mtime).parent
    rows=review(root)
    out=STAGE/'evaluation/diagnostics'
    table(out/'training-failure-counts.csv',rows)
    repeated=[r for r in rows if not r['invalid_t0'] and r['early']==67]
    notes=['## 训练库也有重复跌倒','',
        '把同一批 96 个训练起点分别交给 67 个不同的无设备人体，每次最多走 8 秒。共核查 6,432 个不同的策略与起点组合。第 3 和第 7 段策略权重相同。补齐记录时有 96 个组合被重复回放，已核对跌倒、硬违规、持续时间和起始踝角合规性，统计只计一次。没有把短回放当作开发验收。','',
        f"保留所有起点，其中 {sum(r['invalid_t0'] for r in rows)} 个在首次动作前踝角已越界。另有 {len(repeated)} 个起点初始踝角合规，但 67 个策略均在 5 秒内跌倒。训练库与开发库的起点编号属于不同数据集。",'',
        '|训练起点|5 秒内跌倒|硬违规|最长持续时间 s|','|---|---:|---:|---:|']
    for r in repeated:notes.append(f"|{r['index']:02}|{r['early']}/67|{r['hard']}/67|{r['max_s']:.3f}|")
    notes+=['','结果说明起步问题同样出现在训练数据中。它没有判定初态不可恢复，也不能用来删除这些起点。']
    (out/'TRAIN-FAILURES.md').write_text('\n'.join(notes)+'\n')
    print([(r['index'],r['early'],r['hard']) for r in repeated])
if __name__=='__main__':main()
