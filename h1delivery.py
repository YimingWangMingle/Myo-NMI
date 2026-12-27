"""Private, offline evidence assembly. Derived tables are separate from original traces."""
from pathlib import Path
import os,stat,time,sys,csv,json,shutil,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from h1bridge import digest,read,put,stamp,agreement,qualified
from h1policy import measure,paired,reasons
R=Path(os.environ['RUN'])
H=os.environ['H']
D=R.parent/'delivery'
def linked(f,d):
    assert f.is_file() and not f.is_symlink()
    d.parent.mkdir(parents=True,exist_ok=True)
    if not d.exists():os.link(f,d)
    assert digest(f)==digest(d)
def table(path,rows):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sums(folder):
    dest=folder/'SHA256SUMS'
    files=sorted(p for p in folder.rglob('*') if p.is_file() and p!=dest)
    dest.write_text(''.join(digest(p)+'  '+str(p.relative_to(folder))+'\n' for p in files))
def confirm():
    rec=read(R/'confirmed.json')
    assert rec and agreement(rec['candidate'],rec['verdict'])
    assert (R/'controls/STOP').exists() and rec['candidate']['inputs']==digest(R/'inputs.json')
    return rec['candidate'],rec['verdict']
def select():
    c,v=confirm()
    a=R/'selected'
    ref=H==c['host']
    z=R/c['folder'] if ref else R/'recheck'/c['sha']
    model=z/'human.npz' if ref else R/'inbox/human.npz'
    assert digest(model)==c['sha']
    rows=read(z/'summary.json')
    s=measure(rows)
    assert qualified(s) and s==(c if ref else v)['score']
    for r in rows:
        d='passive-%02d'%r['index']
        assert r['human']==c['sha'] and digest(z/d/'trace.npz')==r['trace_sha']
        for f in ('metrics.json','trace.npz','ok'):linked(z/d/f,a/d/f)
    linked(model,a/'human.npz');linked(z/'summary.json',a/'summary.json')
    linked(R/'confirmed.json',a/'confirmed.json')
    if ref:
        t=R/c['checkpoint']['path']
        assert digest(t)==c['checkpoint']['sha']
        from h1ppo import load_local,as_np,net,T,actor
        state=load_local(t)
        assert state['added']==c['added'] and state['host']==H
        pi=net(state['config']['width'],26)
        pi.load_state_dict(state['actor'])
        for x,y in zip(as_np(pi),actor(model)):np.testing.assert_array_equal(x,y)
        linked(t,a/'human.pt');linked(t.with_suffix('.sha.json'),a/'human.sha.json')
        put(a/'config.json',state['config'])
        linked(z/'node.json',a/'node.json')
    table(a/'paired.csv',paired(read(R/'baseline/summary.json'),rows))
    put(a/'score.json',s)
    sums(a)
    print('selected',H,c['host'],c['added'],s['passed'],s['bad'])
INK='#162d43';GRAY='#496177';A='#09698b';B='#a84e24';GREEN='#00826c';L='#d9e3e8'
def label(d,x,y,t,n=22,c=INK,b=False,align='lt'):
    f=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',n)
    d.text((x,y),str(t),anchor=align,font=f,fill=c)
def page(title,subtitle):
    im=Image.new('RGB',(1600,940),'white');d=ImageDraw.Draw(im)
    label(d,68,52,title,42,b=True);label(d,70,120,subtitle,24,GRAY)
    return im,d
def axis(d,r,xlim,ylim,dx,dy):
    x,y,w,h=r
    def point(a,b):
        return (int(x+(a-xlim[0])*w/(xlim[1]-xlim[0])),int(y+h-(b-ylim[0])*h/(ylim[1]-ylim[0])))
    for a in np.linspace(*xlim,dx+1):
        px,py=point(a,ylim[0]);d.line((px,y,px,py),L,1)
        label(d,px,py+16,'%g'%a,19,GRAY,False,'mt')
    for b in np.linspace(*ylim,dy+1):
        px,py=point(xlim[0],b);d.line((px,py,x+w,py),L,1)
        label(d,px-15,py,'%g'%b,19,GRAY,False,'rm')
    return point
def series(d,points,c,w=4):
    if len(points)>1:d.line(points,fill=c,width=w,joint='curve')
    if points:
        x,y=points[-1];d.ellipse((x-5,y-5,x+5,y+5),fill=c)
def histories():
    hist={}
    for name,loc in [(H,R),('A' if H=='B' else 'B',R/'other')]:
        if (loc/'progress.jsonl').is_file():
            hist[name]=[json.loads(l) for l in (loc/'progress.jsonl').read_text().splitlines()]
    return hist
def charts(out,hist,root,base,rows):
    init=measure(base);score=measure(rows)
    im,d=page('H1   /   Continuous human PPO','All 24 development starts per point.   Strict passes (solid), completed walks (light).   22 required with zero severe violations.')
    lim=max(1,max(len(h) for h in hist.values()))
    interval=max(1,int(np.ceil(lim/8)))
    upper=int(np.ceil(lim/interval))*interval
    pt=axis(d,(128,230,1370,530),(0,upper),(0,24),upper//interval,6)
    for x in range(128,1498,23):
        y=pt(0,22)[1];d.line((x,y,x+12,y),GREEN,3)
    for name,h in sorted(hist.items()):
        col,sub=(A,'#91c4d1') if name=='A' else (B,'#e6b5a3')
        for key,c in [('completed',sub),('passed',col)]:
            vals=[(0,init[key])]+[(t['added']/65536,t['score'][key]) for t in h]
            series(d,[pt(*p) for p in vals],c)
        label(d,125+(name=='B')*570,841,'Line %s   /   %d added controls'%(name,h[-1]['added'] if h else 0),23,col,True)
    label(d,127,186,'Starts',21,GRAY);label(d,1498,842,'x 65,536 steps',22,GRAY,False,'rt')
    im.save(out/'training.png')
    im,d=page('Falls by time since initialization','First observed fall only.   Each bar counts the full, unchanged set of 24 starts.   Completions include walks outside strict limits.')
    pt=axis(d,(125,224,1370,514),(0,4),(0,24),4,6)
    for i,(k,t) in enumerate([('early','0 to <5 s'),('fall5_20','5 to <20 s'),('fall20_90','20 to 90 s'),('completed','Completed')]):
        for j,s in enumerate((init,score)):
            color=GRAY if j==0 else GREEN
            x,y=pt(i+.37+.26*j,s[k])
            if s[k]:d.rectangle((x-39,y,x+39,737),fill=color)
            label(d,x,y-14,s[k],24,color,True,'mb')
        label(d,pt(i+.5,0)[0],788,t,22,INK,True,'mt')
    label(d,139,860,'C1 baseline',24,GRAY,True);label(d,410,860,'Selected snapshot',24,GREEN,True)
    im.save(out/'falls.png')
    im,d=page('Lateral motion relative to the initial centreline','Every trace stops at the last real state.   Red indicates falls, orange indicates other failed walks.   Horizontal guides at ±1 m.')
    arrays=[]
    for j,(folder,rs) in enumerate([(R/'baseline',base),(root,rows)]):
        group=[]
        for r in rs:
            f=folder/('passive-%02d'%r['index'])/'trace.npz'
            assert digest(f)==r['trace_sha']
            with np.load(f) as z:t=z['time'];y=z['pose'][:,1]
            indices=np.unique(np.r_[np.arange(0,len(t),10),len(t)-1])
            group.append((t[indices],y[indices]-y[0],GREEN if r['passed'] else ('#b33c33' if r['fall'] else '#c67a09')))
        arrays.append(group)
    span=max(2,int(np.ceil(max(abs(y).max() for a in arrays for t,y,c in a))))
    for j,group in enumerate(arrays):
        left=100+755*j
        label(d,left,195,['C1 baseline','Selected snapshot'][j],26,INK,True)
        pt=axis(d,(left,270,635,470),(0,90),(-span,span),3,4)
        for q in [-1,0,1]:d.line([pt(0,q),pt(90,q)],fill=GRAY,width=2)
        for t,y,c in group:series(d,[pt(x,v) for x,v in zip(t,y)],c,2)
    label(d,100,834,'Time (s)    /    Pelvis displacement (m)    /    Identical scale in both panels',23,GRAY)
    im.save(out/'lateral.png')
def fmt(v):
    return '—' if v is None else '%.3f'%v
def report(draft=False):
    hist=histories()
    if draft:
        b=read(R/'best_wide.json');root=R/b['folder'];out=R/'draft'
        host=H;step=b['added'];sha=b['sha']
        note='阶段快照，未完成跨机复核，未达标。'
    else:
        c,v=confirm()
        assert H==c['host'] and len(hist)==2
        root=R/'selected';out=D
        host=H;step=c['added'];sha=c['sha']
        note='**通过开发验收。** %s 线在原 wide 的 24 个起点中严格通过 %d 例，严重违规 %d。%s 机独立加载同一份冻结权重，24 例的起点、步数、通过判定和关键指标一致。'%(host,c['score']['passed'],c['score']['bad'],v['host'])
    out.mkdir(parents=True,exist_ok=True)
    base=read(R/'baseline/summary.json');rows=read(root/'summary.json')
    init,s=measure(base),measure(rows)
    if not draft:assert qualified(s) and s==c['score']
    assert all(r['human']==sha for r in rows)
    charts(out,hist,root,base,rows)
    pair=paired(base,rows)
    rows2=[q for q in pair if q['both_full']]
    win=sum(q['after'] and not q['before'] for q in pair)
    loss=sum(q['before'] and not q['after'] for q in pair)
    def line(name,u):
        return '| '+' | '.join([name]+[str(u[k]) for k in ('passed','completed','early','fall5_20','fall20_90','bad','gap_over')]+
                    [fmt(u[k]) for k in ('speed','med','p90','peak_gap')])+' |'
    lines=['# H1 正常肌力被动穿戴 Human PPO','',note,'',
        '只评估被动 Hippo 下的 26 路人体控制。逐物理步检查双侧电机实际力矩为零。未启用疲劳、主动助力或外骨骼策略，未读取封存正式测试集。本结果不能证明独立泛化或肌肉减负。','',
        '## 开发结果','',
        '| 模型 | 严格通过 | 完成 | <5 s 跌倒 | 5–20 s 跌倒 | 20–90 s 跌倒 | 严重 | 绑带超限 | 速度 m/s | 绝对侧移中位 m | P90 m | 最大间隙 mm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        line('C1',init),line('入选快照',s),'',
        '速度和侧移统计只包含各自走满的回合。间隙峰值和超限数覆盖所有起点，包括跌倒者。原 C2 hard 对绑带峰值的严重违规判定仅针对走满回合。跌倒回合的全部超限另列，仍判为失败。每次评估固定 24 个起点，原开发集复核不增加独立样本量。','',
        '逐起点比较有 %d 例从失败变为通过，%d 例从通过变为失败。共同走满的 %d 例中，终点绝对侧移变化均值为 %s m。'%(win,loss,len(rows2),fmt(float(np.mean([q['abs_dy_change'] for q in rows2])) if rows2 else None)),'',
        '## 训练记录','',
        '人体继承 151552 步。入选为 %s 线新增 %d 步时的快照。推理权重 SHA-256 为 ‘%s’。'%(host,step,sha),'']
    if not draft:
        full=[r for r in rows if r['passed']]
        matched=[(b,t) for b,t in zip(sorted(base,key=lambda u:u['index']),sorted(rows,key=lambda u:u['index'])) if b['completed'] and t['completed']]
        assert all(b['start_sha']==t['start_sha'] for b,t in matched)
        extra=[]
        audit=read(R/'control_comparison.json')
        if audit and audit['local']==audit['peer'] and audit['policy']==sha:
            extra.extend(['额外核验覆盖 %d 例、%s 个控制步、%s 个物理步。两机按控制时刻对齐后，%d 组数组的逐例 SHA-256 一致，包括状态、肌肉控制、激活、肌力、足部接触和绑带信号。'%(audit['starts'],format(audit['controls'],','),format(audit['substeps'],','),audit['fields']),''])
        if matched:
            before=np.array([b['abs_dy'] for b,t in matched]);after=np.array([t['abs_dy'] for b,t in matched])
            extra.append('共同走满的 %d 例中，%d 例的绝对侧移变小。配对样本的中位数从 %.3f m 降到 %.3f m。以上比较使用各自初始骨盆位置作为固定中心线。'%(len(before),int(sum(after<before)),np.median(before),np.median(after)))
        extra+=['','通过回合均为单次初始化后连续 90 秒，每例 4,500 个控制步、108,000 个物理步。目标 0.90 m/s，通过回合实测均速范围 %.3f–%.3f m/s，最低骨盆高度 %.3f m，最少交替触地 %d 次。最大终点绝对侧移 %.3f m，最大绑带间隙 %.2f mm。'%(min(r['speed'] for r in full),max(r['speed'] for r in full),min(r['min_height'] for r in full),min(r['alt'] for r in full),max(r['abs_dy'] for r in full),max(r['gap'] for r in full)),'']
        lines[lines.index('## 训练记录'):lines.index('## 训练记录')]=extra
    totals=[]
    for name,h in sorted(hist.items()):
        st=read((R if name==H else R/'other')/'status.json')
        real=st.get('actual',st['added']);totals.append(real)
        secs=round(h[-1]['elapsed']) if h else 0
        lines.append('- %s 线新增 %s 步，共 %d 次全量评估。至最后评估用时 %d 小时 %02d 分 %02d 秒，其中 %d 份快照有严重违规。零严重违规下最佳严格通过 %d/24。'%(name,format(real,','),len(h),secs//3600,secs//60%60,secs%60,sum(t['score']['bad']>0 for t in h),st['best']['score']['passed']))
    lines+=['','合计新增 %s 个训练控制步，不含冒烟、评估和复核。每轮从当前检查点续训，未反复回到最佳权重。'%format(sum(totals),','),'',
            '两线并行，时间不能相加。时长包含评估、保存和恢复，未计入最终跨机复核与渲染。A 为 67 维输入，B 为 69 维输入，额外使用 1 秒方向和有效标志。两线的训练步数和中途参数调整不同，不能据此判断方向输入的因果效果。','']
    if not draft:
        h=hist[host]
        lines+=['### 入选线的实际调整','','| 全量评估序号 | 已新增控制步 | 只调整一项 | 原值 | 新值 |','|---:|---:|---|---:|---:|']
        for row in h:
            a=row.get('decision') or {}
            if a.get('action')=='change':
                # Old logs used zero for an absent parameter. The actual multiplier
                # on the unweighted PPO surrogate was one. Keep the source log intact.
                old=1. if a['field']=='startup_weight' and a['old']==0 else a['old']
                lines.append('| %d | %s | %s | %g | %g |'%(a['node'],format(row['added'],','),a['field'],old,a['new']))
        lines+=['','表中记录实际生效的值。原始变更日志曾用 0 表示尚未设置的 startup_weight，实际默认权重为 1。训练起点仅来自 96 个训练来源。调参过程保留当前优化器、随机流和必要历史。前后变化不能直接证明某项奖励的独立贡献。历史模型有波动，通过结论只适用于冻结权重。','']
    lines+=['## 剩余失败','']
    frows=[q for q in rows if not q['passed']]
    for q in frows:
        labels=dict(fall='跌倒',short='未走满',speed='速度超出范围',contact='交替触地不足',gap='绑带超限',drift='侧移超限',reset='初始化异常',hinge='髋限位异常',actuator='执行异常')
        lines.append('- 起点 %02d 持续 %.3f 秒，%s。终点侧移 %+.3f m，绑带峰值 %.2f mm。'%(q['index'],q['seconds'],'、'.join(labels[k] for k in reasons(q)),q['dy'],q['gap']))
    if not frows:lines.append('本轮 24 例无失败。会议材料使用明确标明来源的历史失败。')
    if not draft:
        ordered=sorted([r for r in rows if r['passed']],key=lambda r:(r['abs_dy'],r['index']))
        e=ordered[(len(ordered)-1)//2]
        lines+=['','## 会议视频','','完整 90 秒视频和俯视图选择严格通过回合中按终点绝对侧移排序的下中位样本，起点 %02d，均速 %.3f m/s，终点侧移 %+.3f m。30 秒对照同步展示同一起点两份策略从起步开始的真实轨迹。'%(e['index'],e['speed'],e['dy']),'',
            '俯视图在固定的世界坐标中显示初始中心线和两侧 1 m 的标记。失败视频按跌倒时间取下中位样本。末帧保留 3 秒供观察，仿真计时停在真实跌倒时刻。详细选片信息与哈希见 video_manifest.json。']
    lines+=['','## 图表','','![训练过程](training.png)','','![分时跌倒](falls.png)','','![横向运动](lateral.png)','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    table(out/'paired.csv',pair)
    put(out/'metrics.json',dict(stage='draft' if draft else 'confirmed',before=init,selected=s,added=totals,weight=sha))
    print('report',s['passed'],s['bad'],out.name)
def meeting(media=None):
    c,v=confirm()
    assert c['host']==H
    if media is None:media=R/'media'/('H1-'+H)
    manifest=read(media/'video_manifest.json')
    assert len(manifest['videos'])==4
    assert [f['request']['type'] for f in manifest['videos']]==['full','compare','top','failure']
    assert [f['request']['frames'] for f in manifest['videos'][:3]]==[2250,750,2250]
    for f,z in zip(sorted(media.glob('*.mp4')),manifest['videos']):
        assert digest(f)==z['sha256']
        linked(f,D/f.name)
    assert len(list(D.glob('*.mp4')))==4
    linked(media/'video_manifest.json',D/'video_manifest.json')
    linked(R.parent/'src/REPRODUCE.md',D/'REPRODUCE.md')
    dst=D/'Myo-NMI-H1-Meeting.zip'
    items=sorted(p for p in D.iterdir() if p.is_file() and p.name not in (dst.name,'SHA256SUMS') and not p.name.startswith('.'))
    with zipfile.ZipFile(D/'.meeting.tmp','w',zipfile.ZIP_STORED,allowZip64=True) as z:
        for f in items:z.write(f,f.name)
        z.writestr('SHA256SUMS',''.join(digest(f)+'  '+f.name+'\n' for f in items))
    (D/'.meeting.tmp').replace(dst)
    with zipfile.ZipFile(dst) as z:assert z.testzip() is None
    sums(D)
    print('meeting',len(items),digest(dst))
if __name__=='__main__':
    os.umask(0o077)
    {'select':select,'draft':lambda:report(True),'report':report,'meeting':meeting}[sys.argv[1]]()
