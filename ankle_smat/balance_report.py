"""Recompute the A1 training-bank balance check from verified transferred snapshots."""
from balance_study import *
def prepare():
    for file in sorted((STAGE/'landing').glob('A-*/SHA256SUMS'),key=lambda f:f.stat().st_mtime,reverse=True):
        folder=file.parent/'A1/support/A/landing'
        paths=[folder/key/f'{i:02}.json' for i in range(96) for key in COHORTS]
        if not all(p.exists() for p in paths):continue
        lines={item.split('  ',1)[1]:item.split('  ',1)[0] for item in file.read_text().splitlines()}
        assert all(sha(p)==lines[str(p.relative_to(file.parent))] for p in paths)
        proof=prove(folder)
        for c in COHORTS[1:]:
            sums=(STAGE/'manifest'/('A-'+c+'.sha256')).read_text()
            for tag in ('latest.npz','history.json'):
                p=STAGE/'checkpoints/A'/c/tag
                assert f'{sha(p)}  {p.relative_to(ROOT)}' in sums.splitlines()
        return proof
    raise ValueError('no matched transfer')
def main():
    proof=prepare()
    d=STAGE/'evaluation/diagnostics'
    put(d/'balance.json',proof)
    z,v=proof['cut'];loss=proof['exposure']
    rows=['## 起步跌倒和人体质心的关系','',
          '三组冻结权重分别回放同一批 96 个训练起点，每个起点最多 8 秒。保留全部记录。下表只分析初始踝角合规的 89 个起点，按是否在 5 秒内跌倒分组。质心指标取第一个动作之前的人体状态。','',
          '|人体|5 秒内跌倒|其余|质心高度中位数 m，跌倒 / 其余|向前速度中位数 m/s，跌倒 / 其余|',
          '|---|---:|---:|---:|---:|']
    for name,r in zip(('冻结 H1','无设备第 27 段','无设备第 37 段'),proof['scans'],strict=True):
        assert r['n_bad']+r['n_rest']==89
        a,b=r['bad'],r['rest']
        rows.append(f"|{name}|{r['n_bad']}|{r['n_rest']}|{a[0]:.3f} / {b[0]:.3f}|{a[1]:.3f} / {b[1]:.3f}|")
    rows+=['','在这三个策略下，早期跌倒组的起始质心都较低、前进较快。它们共享同一批初态，不能当作三组独立证据。观察到的关联不足以确定跌倒原因。','',
        f"第 37 段训练有 {loss['early']} 个回合在 5 秒内跌倒。即使每次都取满 5 秒，这些回合在 {loss['steps']:,} 个采样步中最多也占 {100*loss['upper_fraction']:.2f}%。增加困难起点的出现次数，仍可能只得到很少的纠错样本。",'',
        f'把全部 96 个训练起点的质心高度第 10 百分位（{z:.3f} m）与前进速度第 90 百分位（{v:.3f} m/s）分别用于前两秒的训练奖励实验。另单独检验延长短时练习的效果。每次只改一个因素。评估仍从相同的移动初态连续运行 90 秒，跌倒原样记录。','',
        '这些假设只针对起步。走稳后仍要按原先锁定的七项真人步态指标逐项核对。']
    (d/'BALANCE.md').write_text('\n'.join(rows)+'\n')
    print(len(proof['scans']),loss['early'],proof['eligible'])
if __name__=='__main__':main()
