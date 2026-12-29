"""Training-only probes and a fixed development-trial diagnostic. Exclude raw identities."""
from contact_study import evidence47
from exploration import *
import correlation
def verified():
    for digest in sorted((STAGE/'recovery').glob('A-*/SHA256SUMS'),key=lambda p:p.stat().st_mtime,reverse=True):
        d=digest.parent/'A1/manifest/A';a=d/'exploration.json';b=d/'correlation.json'
        if not (a.is_file() and b.is_file()):continue
        sums=digest.read_text().splitlines()
        assert all(sha(p)+'  '+str(p.relative_to(digest.parent)) in sums for p in [a,b])
        base=read(a);other=read(b)
        assert base['policy']==other['policy']==sha(STAGE/'checkpoints/A'/NAME/'latest.npz')
        assert other['baseline']==sha(a) and other['code']==sha(HERE/'correlation.py')
        assert not other['ranked'] and other['train_only']
        plan=correlation.trials(base)
        assert plan==[(r['span'],(r['index'],r['scale'],r['replicate'],r['high_risk'])) for r in other['rows']]
        return base,other
    raise ValueError('awaiting verified snapshot')
def main():
    a,b=verified()
    out=STAGE/'evaluation/diagnostics'
    cases=[(0,a['rows'])]+[(n,[r for r in b['rows'] if r['span']==n]) for n in (2,6)]
    lines=['## 起步诊断与肌肉控制','',
      '冻结第 37 段无设备人体，在训练库选用 7 个反复早跌起点和 7 个普通对照起点。每个起点、每种噪声设置各 12 次，随机输入一一配对。普通对照起点来自该策略此前 8 秒无跌倒且无硬违规的训练回放。每格的 84 次采样仍来自同一组 7 个初态。','',
      '噪声加入模型的 26 路肌肉动作，倍率相对继承的训练标准差。时间相关试验保持各通道的边际方差，用 40 或 120 毫秒为相关时间常数。只统计 5 秒内是否跌倒，不能代替完整的 90 秒开发验收。','',
      '|探索时间结构|标准差倍率|困难组未跌倒 / 84|曾成功的困难起点 / 7|普通组未跌倒 / 84|',
      '|---|---:|---:|---:|---:|']
    metrics=[];never=set(a['proof']['high_risk'])
    for n,rows in cases:
        block=summarize(rows)
        for k in LEVELS:
            h,l=[r for r in block if r['scale']==k]
            assert h['high_risk'] and not l['high_risk']
            metrics.append(dict(span=n,**h,ordinary_no_fall=l['no_fall']))
            label=f'{20*n} ms' if n else '独立噪声'
            lines.append(f"|{label}|{k:g}|{h['no_fall']}|{h['starts']}|{l['no_fall']}|")
        never.difference_update(r['index'] for r in rows if r['high_risk'] and not r['fall'])
    lines+=['',f'在这些预设范围内，有 {len(never)} 个困难起点一直没有走满 5 秒。没有修改模型、初始状态或策略权重，无法据此断言这些起点在物理上不可恢复。','']
    measurement=evidence47(STAGE/'evaluation/A/sequential-047-bare')
    x=measurement['RL']
    lines+=['### 落脚前发生了什么','',
       '无设备第 47 段有 18 个严格走稳回合。取各回合 10–90 秒内有完整前后窗口的确认触地事件，先逐回合平均，再等权汇总。膝角正值为屈曲，脚跟速度正值为向上。脚跟速度取确认触地前 40 到 20 毫秒的差分，其他量在确认触地前 60 毫秒读取。','',
       '|腿侧|脚跟垂直速度 m/s|膝屈角 °|膝屈速度 °/s|股直肌激活|股直肌兴奋度|兴奋度超过 0.99 的事件占比|',
       '|---|---:|---:|---:|---:|---:|']
    for side,row in zip(('右','左'),x,strict=True):
        lines.append(f'|{side}|{row[1]:.3f}|{row[2]:.2f}|{row[3]:.1f}|{row[4]:.3f}|{row[5]:.3f}|{100*row[6]:.1f}%|')
    lines+=['','落地前双膝接近伸直，左侧股直肌兴奋度经常接近上限。为检验原因，分别测试脚跟下落速度、膝盖接近伸直时的股直肌指令和伸膝末期角速度这三个训练因素。没有直接改动肌肉动作、关节约束或接触参数。这些是仿真指标，不能推断真人肌电或减负。']
    (out/'STARTS.md').write_text('\n'.join(lines)+'\n')
    table(out/'exploration.csv',metrics)
    put(out/'contact-mechanism.json',measurement)
    print(len(never),'unrecovered',[(r['span'],r['scale'],r['no_fall'],r['starts']) for r in metrics])
if __name__=='__main__':main()
