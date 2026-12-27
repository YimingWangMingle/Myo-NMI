"""Reconstruct C2 figures and paired tables from measurements only."""
from pathlib import Path
import csv, sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from c2common import R,dump,get,sha

def write(f,rows):
    with f.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=sorted(set().union(*(v.keys() for v in rows))),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def export(fig,path):
    fig.savefig(path,dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def avg(x):return float(np.mean(x)) if len(x) else None
def diagnosis():
    dst=R/'charts';dst.mkdir(exist_ok=True)
    src=R/'diagnostics'
    pairs=get(src/'switch.json');valid={a['index'] for a in pairs if 'new' in a}
    assert len(pairs)==24 and all(d['old']['replay_max']==0 and ('new' not in d or d['new']['replay_max']==0) for d in pairs)
    baseline=get(src/'baseline/summary.json')
    result=[];phase=[]
    groups=[('Old / C1',[v for v in baseline if v['mode']=='passive']),
      ('No Exo / C1',[v for v in baseline if v['mode']=='bare']),
      ('Old / Old',get(src/'legacy/summary.json')),
      ('C1 / Old',get(src/'current-old/summary.json')),
      ('C1 / C1',get(src/'current-current/summary.json'))]
    for name,rows in groups:
        assert len({v['index'] for v in rows})==len(rows)
        matched=[v for v in rows if v['index'] in valid]
        result.append(dict(generator_controller=name,attempted=24,generated=len(rows),failed_generation=24-len(rows),
            falls=sum(v['fall'] for v in rows),full=sum(v['completed'] for v in rows),pass_count=sum(v['passed'] for v in rows),
            paired_n=len(matched),paired_full=sum(v['completed'] for v in matched),paired_pass=sum(v['passed'] for v in matched)))
        for i in range(6):
            indices=[r['index'] for r in pairs if int(6*r['phase'])==i]
            z=[v for v in rows if v['index'] in indices]
            r=dict(group=name,phase=i,n=len(indices),gen_fail=len(indices)-len(z),
                fall0_5=sum(v['fall'] and v['seconds']<5 for v in z),
                fall5_20=sum(v['fall'] and 5<=v['seconds']<20 for v in z),
                fall20_90=sum(v['fall'] and v['seconds']>=20 for v in z),
                outside=sum(v['completed'] and not v['passed'] for v in z),passed=sum(v['passed'] for v in z))
            assert sum(list(r.values())[3:])==len(indices)
            phase.append(r)
    write(dst/'start-switch.csv',result);write(dst/'phase.csv',phase)
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.8),sharey=True)
    for ax,(name,_) in zip(axs,groups[:2]):
        bottom=np.zeros(6)
        for key,label,c in [('fall0_5','Fall <5s','#992d45'),('fall5_20','Fall 5–20s','#d4624e'),('fall20_90','Later fall','#eda16b'),('outside','90s outside limits','#e1c270'),('passed','Strict pass','#15867e')]:
            vals=np.array([a[key] for a in phase if a['group']==name])
            ax.bar(range(6),vals,bottom=bottom,label=label,color=c,width=.74)
            bottom+=vals
        ax.set_xticks(range(6),['0–17','17–33','33–50','50–67','67–83','83–100'])
        ax.set_xlabel('Starting phase (% of stride)')
        ax.set_yticks(range(5));ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('Starts');axs[0].set_title('Passive wearer');axs[1].set_title('No exoskeleton')
    fig.suptitle('C2  /  Start stability on the same 24 development sources',fontweight='bold',y=1.02)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.08),ncol=5,frameon=False)
    fig.tight_layout();export(fig,dst/'start-failures.png')
    print('switch panels',len(result))
def paired(x,y):
    assert [v['source'] for v in x]==[v['source'] for v in y]
    c=[(a,b) for a,b in zip(x,y) if a['completed'] and b['completed']]
    s=[(a,b) for a,b in c if a['passed'] and b['passed']]
    p=[(a,b) for a,b in s if abs(a['speed']-b['speed'])<=.03]
    def data(k):return [100*(1-a[k]/b[k]) for a,b in p if b[k]>0]
    z=data('per_m');lo=hi=None
    if len(z)>=10:
        lo,hi=np.percentile(np.random.default_rng(5601).choice(z,size=(10000,len(z)),replace=True).mean(1),[2.5,97.5])
    se=avg([abs(a['speed']-.90)-abs(b['speed']-.90) for a,b in p])
    novel=sum(a['passed'] and not b['passed'] for a,b in zip(x,y))
    losses=sum(b['passed'] and not a['passed'] for a,b in zip(x,y))
    no_loss=novel>=losses and sum(v['fall'] for v in x)<=sum(v['fall'] for v in y)
    summary=dict(n=len(x),both=len(c),both_strict=len(s),matched=len(p),only_active=novel,only_control=losses,
        total=avg(z),target=avg(data('target')),other=avg(data('other')),speed_error_delta=se,low=lo,high=hi,
        supported=bool(lo is not None and lo>0 and se<=0 and no_loss))
    return summary,[dict(source=a['source'],index=a['index'],matched=True,total=g,contrast_target=100*(1-a['target']/b['target']),
          contrast_other=100*(1-a['other']/b['other'])) for (a,b),g in zip(p,z)]
def library(folder):
    from c2probe import CONDITIONS,CURVES,select
    root=R/folder;dst=root/'charts';dst.mkdir(exist_ok=True)
    train=get(root/'train.json');val=get(root/'wide.json')
    pred=get(root/'training-choice.json')
    assert pred['seal']==sha(root/'train.json') and select(train)=={k:pred[k] for k in ['common','chosen']}
    assert len(train)==288 and len(val)==576
    assert not {r['source'] for r in train}&{r['source'] for r in val}
    assert all(get(f)['error']==0 for f in root.glob('*/*/replay.json'))
    assert len(list(root.glob('*/*/replay.json')))==36
    write(dst/'curves.csv',train+val)
    def group(cond,k):return sorted([v for v in val if v['curve']==k and v['condition']==cond],key=lambda v:v['source'])
    table=[];comparisons=[];raw=[];curves=list(CURVES)
    for cond in CONDITIONS:
        base=group(cond,'zero')
        assert len(base)==24
        for k in curves:
            x=group(cond,k);s,_=paired(x,base)
            table.append(dict(condition=cond,curve=k,full=sum(v['completed'] for v in x),passed=sum(v['passed'] for v in x),
              motor_rms=avg([v['motor_rms'] for v in x]),transfer_rms=avg([v['transfer_rms'] for v in x]),
              mean_power=avg([v['power'] for v in x]),activation=avg([v['activation'] for v in x]),**s))
        a=pred['chosen'][cond];b=pred['common']
        for key,active,control in [('lookup-common',a,b),('common-zero',b,'zero'),('lookup-zero',a,'zero')]:
            q,records=paired(group(cond,active),group(cond,control))
            comparisons.append(dict(condition=cond,pair=key,active=active,control=control,**q))
            raw.extend([dict(condition=cond,pair=key,**v) for v in records])
    write(dst/'conditions.csv',table);write(dst/'comparisons.csv',comparisons);write(dst/'matched.csv',raw)
    fig,ax=plt.subplots(figsize=(11,4.7))
    z=np.array([v['total'] if v['total'] is not None else np.nan for v in table]).reshape(4,6)
    lim=max(.01,np.nanmax(abs(z)))
    ax.imshow(z,cmap='BrBG',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(6),['Zero','Nominal','Lead','Lag','Left bias','Right bias'])
    ax.set_yticks(range(4),['Normal','Standard','Mirrored','Bilateral'])
    for j,r in enumerate(table):
        label=('—' if r['total'] is None else f"{r['total']:+.3f}%")+f"\nn={r['matched']}"
        ax.text(j%6,j//6,label,ha='center',va='center',color='white' if abs(r['total'] or 0)>.55*lim else '#173549',fontweight='medium')
    ax.set_title('Paired cost reduction vs zero torque   /   12-second diagnostic branches',pad=14,fontweight='bold')
    ax.set_xlabel('24 development starts per cell. Positive values indicate lower activation cost per metre.',labelpad=14)
    fig.tight_layout();export(fig,dst/'heatmap.png')
    fig,ax=plt.subplots(figsize=(10,5))
    chosen=[r for r in comparisons if r['pair']=='lookup-common']
    for j,r in enumerate(chosen):
        g=[v['total'] for v in raw if v['condition']==r['condition'] and v['pair']=='lookup-common']
        if g:
            ax.scatter(g,np.linspace(j-.10,j+.1,len(g)),s=18,c='#36888c',alpha=.5)
            ax.scatter(r['total'],j,s=50,marker='D',c='#1a4165',zorder=4)
        if r['low'] is not None:ax.plot([r['low'],r['high']],[j,j],lw=3,color='#1a4165')
    ax.set_yticks(range(4),[v['condition'].title()+'  (n='+str(v['matched'])+')' for v in chosen])
    ax.axvline(0,ls='--',color='#7c8893',lw=1)
    ax.set_xlabel('Cost reduction (%)    ·    matched starts, mean (diamond) and 95% CI when n ≥ 10')
    ax.set_title('Strength-specific choice vs one shared curve   /   development only',pad=12,fontweight='bold')
    ax.spines[['top','right']].set_visible(False);ax.invert_yaxis();fig.tight_layout();export(fig,dst/'paired.png')
    print('kept',len(table),len(comparisons),len(raw))
if __name__=='__main__':
    if sys.argv[1]=='switch':diagnosis()
    else:library(sys.argv[1])
