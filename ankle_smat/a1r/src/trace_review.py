"""Verify paired checkpoint tests on the Mac independently of Linux qualification."""
from host_gate import require_worker
require_worker()
from learn_trace import card,stages
from visual_stage import *
from saturation_review import short
def collection():
    seen=set();cases=[];steps=0
    for path in sorted(Path('logs/train-transfer').glob('cycle-A-*.json')):
        d=read(path)
        assert d['split']=='train' and d['host']=='Mac' and d['mode']=='bare' and not d['ppo']
        assert d['code']==sha('src/learn_trace.py') and d['candidate']==path.stem
        fields={}
        for x,y in zip(d['checkpoints'],stages(d['candidate']),strict=True):
            assert all(x[k]==v for k,v in y.items())
            p=path.parent/x['file'];a=read(p)
            assert x['archive']==sha(p) and x['model']==a['policy']==sha(x['path'])
            assert a['source']==sha('src/recovery_replay.py') and len(a['rows'])==24
            assert all(r['split']=='train' and not r['frames'] for r in a['rows'])
            hard=read('queue/stride.json')['hard']
            assert a['ids']==hard+x['hold']==[r['index'] for r in a['rows']]
            assert card(a['rows'],hard)==x['cards']
            if p not in seen:steps+=sum(v['steps'] for v in a['rows']);seen.add(p)
            fields[x['label']]=x['cards']
        cases.append(dict(name=short(path.stem),fields=fields,physical=d['physical']))
    assert len(cases)==8 and steps==sum(v['physical'] for v in cases)
    return cases,steps
def charts_transfer(root):
    rows,physical=collection();keys=['parent','imitation','PPO']
    f,a=start('恢复训练之后，困难起点与普通起点的表现并不总是同步',
       'Mac    ·    首批 8 份恢复候选    ·    每份策略各 12 个困难、12 个普通训练起点    ·    独立运行 10 秒    ·    不含残差引导',1,3,7.2)
    for j,(k,title) in enumerate([('difficult','困难起点合格 / 12'),('good','普通起点合格 / 12'),('violations','踝角越界 / 24')]):
        ax=a[j]
        y=np.arange(len(rows))
        for r in y:
            vals=[rows[r]['fields'][x][k] for x in keys]
            ax.plot([min(vals),max(vals)],[r,r],color='#A9BBC4',lw=2,zorder=1)
        for i,(lab,color,symbol) in enumerate([('父策略',grey,'o'),('模仿后',amber,'s'),('PPO 后',blue,'D')]):
            ax.scatter([t['fields'][keys[i]][k] for t in rows],y+(i-1)*.145,s=48,c=color,marker=symbol,label=lab,zorder=2)
        ax.set_yticks(y,[t['name'] for t in rows]);ax.invert_yaxis()
        ax.set_title(title,loc='left',fontsize=12);ax.grid(axis='x',alpha=.15)
        ax.set_xlim(*[(-.65,12.65),(-.65,12.65),(-.35,4.35)][j])
        ax.set_xticks(range(0,13,2) if j<2 else range(5));ax.set_xlabel('回合数')
    a[1].legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.02),fontsize=9)
    a[1].set_ylim(8.32,-.5)
    for i in (0,2):a[i].set_ylim(8.32,-.5)
    save(f,root,'17_retention','同一任务内的普通起点独立于保持损失样本。所有训练复查与 Linux 的 24 个开发起点分列，未跨平台选取有利结果。训练起点可跨候选重复。')
if __name__=='__main__':
    q=Path('logs/preview-renew');charts_transfer(q);print('checkpoints verified',collection()[1])
