"""Private P0 report and locked paired analysis. No video or model selection."""
from p0 import *
import sys
import math
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

names=['No Exo','Passive Exo','Nominal PPO','Context PPO','Scripted Context']
colors=['#477090','#267565','#a35812','#6450ad','#6a7680']
display=dict(zip(MODES,names))


def merge(parts):
    rows=[]
    for host,part in zip(('A','B'),parts,strict=True):
        ids=set(range(15) if host=='A' else range(15,30))
        assert len(part)==75
        assert all(r['host']==host and r['index'] in ids and r['split']=='heldout' for r in part)
        rows.extend(part)
    assert len(set(r['source'] for r in rows))==30
    assert {(r['index'],r['mode']) for r in rows}=={(i,m) for m in MODES for i in range(30)}
    assert len({r['human'] for r in rows})==1
    for i in range(30):
        assert len({r['start_sha'] for r in rows if r['index']==i})==1
    return sorted(rows,key=lambda r:(r['index'],r['mode']))


def table(path,rows):
    with path.open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def average(rows,key):
    v=[r[key] for r in rows if r.get(key)!=None]
    return float(np.mean(v)) if v else None


def desc(rows):
    return [describe([r for r in rows if r['mode']==mode],mode) for mode in MODES if any(r['mode']==mode for r in rows)]


def describe(rows,mode):
    full=[r for r in rows if r['completed']]
    return dict(mode=mode,n=len(rows),completed=len(full),old=sum(r['old'] for r in rows),
        passed=sum(r['passed'] for r in rows),falls=sum(r['fall'] for r in rows),
        mean_seconds=average(rows,'seconds'),speed=average(full,'speed'),abs_dy=average(full,'abs_dy'),
        mean_abs_dy_all=average(rows,'abs_dy'),peak_abs_dy_mean=average(full,'peak_dy'),
        burden=average(full,'per_m'),per_s=average(full,'per_s'),per26=average(full,'normalized'),
        hard_violations=sum(not r['hard'] for r in rows),gap_fail=sum((r['gap'] or 0)>50 for r in rows),
        completed_gap_fail=sum((r['gap'] or 0)>50 for r in full),hinge_fail=sum(bool(r['hinge']) for r in rows),
        peak_motor=max((r['motor'] or 0 for r in rows)) if mode!='bare' else None,
        peak_gap=max(r['gap'] for r in rows) if mode!='bare' else None,
        avg_motor_positive_J=average(full,'pos_work'),avg_motor_negative_J=average(full,'neg_work'))


def by_index(rows,mode):
    return {r['index']:r for r in rows if r['mode']==mode}


def paired(rows):
    rng=np.random.default_rng(5601)
    stats=[];data=[]
    for method in ['nominal','context']:
        for base in ['passive','bare']:
            a=by_index(rows,method);b=by_index(rows,base)
            valid=[];full=[];short=[]
            for idx in sorted(a):
                x,y=a[idx],b[idx]
                assert x['source']==y['source'] and x['start_sha']==y['start_sha']
                gain=100*(1-x['per_m']/y['per_m']) if x['per_m'] and y['per_m'] else None
                completed=x['completed'] and y['completed']
                eligible=x['passed'] and y['passed'] and abs(x['speed']-y['speed'])<=.03
                if eligible: valid.append(gain)
                if completed:full.append((x['per_s'],y['per_s'],gain,x['speed']-y['speed']))
                if x['first5']!=None and y['first5']!=None:short.append((x['first5'],y['first5']))
                data.append(dict(index=idx,source=x['source'],method=method,base=base,eligible=eligible,
                    completed=completed,delta_speed=x['speed']-y['speed'],gain=gain if completed else None,
                    active_per_s=x['per_s'],base_per_s=y['per_s'],active_first5=x['first5'],base_first5=y['first5']))
            ci=[None,None]
            if valid:
                ci=np.percentile(rng.choice(valid,size=(10000,len(valid))).mean(1),[2.5,97.5]).tolist()
            av=lambda v,k:float(np.mean([p[k] for p in v])) if v else None
            stable=all(sum(r[k] for r in a.values())>=sum(r[k] for r in b.values()) for k in ('completed','passed'))
            matched=[d['delta_speed'] for d in data if d['eligible'] and d['method']==method and d['base']==base]
            demonstrated=(len(valid)>=10 and ci[0]>0 and stable and np.mean(matched)>=0)
            stats.append(dict(method=method,base=base,N=len(valid),mean=float(np.mean(valid)) if valid else None,
               median=float(np.median(valid)) if valid else None,ci_low=ci[0],ci_high=ci[1],
               common=len(full),coverage=len(full)/len(a),common_active_per_s=av(full,0),common_base_per_s=av(full,1),
               common_gain=av(full,2),common_delta_speed=av(full,3),first5=len(short),coverage5=len(short)/len(a),
               first5_active=av(short,0),first5_base=av(short,1),demonstrated=bool(demonstrated)))
    return stats,data


def fmt(x):
    return 'NA' if x is None else f'{x:.3f}'


def draw(root,out,results,stage,stats,raw):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.titlelocation':'left','axes.grid':True,'grid.alpha':.16,
        'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
    def save(name):
        plt.tight_layout(pad=1.7)
        for ext in ['png','pdf']:plt.savefig(out/(name+'.'+ext),dpi=170)
        plt.close()
    fig,ax=plt.subplots(1,2,figsize=(11,4.6))
    ix=np.arange(4)
    for j,(k,l,c) in enumerate([('completed','Completed','#9eb4c4'),('old','Original gates','#266791'),('passed','All P0 gates','#169981')]):
        rect=ax[0].bar(ix+.23*(j-1),[r[k] for r in stats[:4]],.22,label=l,color=c)
        ax[0].bar_label(rect,padding=2)
    ax[0].set(ylim=(0,36),xticks=ix,xticklabels=['Bare','Passive','Nominal','Context'],ylabel='Episodes / 30',title='90 s outcomes')
    ax[0].legend(loc='upper center',ncol=3,fontsize=8,frameon=False)
    for j,mode in enumerate(MODES[:4]):
        v=[r['speed'] for r in results if r['completed'] and r['mode']==mode]
        ax[1].scatter(j+np.linspace(-.12,.12,len(v)),sorted(v),c=colors[j],s=14)
    ax[1].axhspan(.81,.99,color='#dff3ed');ax[1].axhline(.9,ls='--',c='#267565')
    ax[1].set(title='Speed of completed trials',xticks=ix,xticklabels=['Bare','Passive','Nominal','Context'],ylabel='Forward speed (m/s)')
    save('01_outcomes')
    fig,ax=plt.subplots(figsize=(9,4.6))
    for i,m in enumerate(MODES):
        v=[r['seconds'] for r in results if r['mode']==m and r['fall']]
        ax.scatter(v,i+np.linspace(-.14,.14,len(v)),c=colors[i],s=30)
    ax.set(yticks=np.arange(5),yticklabels=names,xlim=(0,90),xlabel='Time at fall (s)',title='Fall times by condition     /     completed episodes omitted')
    save('02_falls')
    fig,ax=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    for i,split in enumerate(['baseline','active']):
        for j in range(6):
            p=np.load(root/'A'/split/'compact'/f'passive-{j:02d}.npz')['pose']
            x,y=(p[:,:2]-p[0,:2]).T
            ax[i].plot(x,y,c=colors[i],alpha=.75)
            ax[i].plot(x[-1],y[-1],marker='o' if len(x)==4501 else 'x',c=colors[i])
        ax[i].axhspan(-1,1,color='#e1f1dd')
        ax[i].set(title=['Original wearer','Selected wearer'][i],xlabel='Forward distance (m)',xlim=(0,85))
    ax[0].set_ylabel('World lateral displacement (m)')
    fig.suptitle('Passive Hippo   /   six development starts     •     ×  fall')
    save('03_paths')
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for ax,method in zip(axes,['nominal','context']):
        pairs=[x for x in raw if x['base']=='passive' and x['method']==method and x['completed']]
        ax.scatter([r['delta_speed'] for r in pairs],[r['gain'] for r in pairs],
            c=['#138975' if r['eligible'] else '#9daeb9' for r in pairs],s=32)
        ax.axhline(0,c='#203846');ax.axvspan(-.03,.03,color='#e9f4f7',zorder=-1)
        ax.set_title(f"{display[method]}    /    eligible {sum(r['eligible'] for r in pairs)} of {len(pairs)} pairs")
        ax.set_xlabel('Active minus passive speed (m/s)')
    axes[0].set_ylabel('Reduction in I/D (%)')
    fig.suptitle('Common completions   /   gray points excluded from the primary test')
    save('04_burden')
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for j,m in enumerate(['nominal','context']):
        z=np.load(root/'A/final/compact'/f'{m}-00.npz')
        t=z['time'][1:]
        for k in [0,1]:
            for side in [0,1]:
                axes[k,j].plot(t,z['interval'][:,[3,1][k]+side],lw=.7,c=['#226597','#c45127'][side],label=['R','L'][side])
            axes[k,j].set_xlim(0,90)
            axes[k,j].legend(ncol=2,frameon=False,loc='upper right')
        axes[0,j].set_title(display[m]+'    /    held-out start 0')
        axes[1,j].axhline(50,color='#a42f20',ls='--')
        axes[1,j].set_xlabel('Time (s)')
    axes[0,0].set_ylabel('Device torque (Nm)');axes[1,0].set_ylabel('Peak strap gap (mm)')
    save('05_transmission')
    fig,axes=plt.subplots(2,2,figsize=(11,6.5))
    for path in sorted(root.glob('[AB]/*/training.jsonl')):
        if path.parent.name=='interrupted':continue
        a=[json.loads(s) for s in path.read_text().splitlines()]
        name=path.parts[-3]+' '+path.parts[-2]
        start=a[0]['step']-4096
        j=0 if 'human' in name else 1
        axes[0,j].plot([v['step']-start for v in a],[v['reward'] for v in a],label=name)
        dev=[v for v in a if 'dev' in v]
        axes[1,j].plot([v['step']-start for v in dev],[sum(e[6]==0 for e in v['dev']) for v in dev],marker='o',label=name)
    for j in range(2):
        axes[0,j].set_title(['Human PPO','Exoskeleton PPO'][j])
        axes[0,j].legend(fontsize=8,ncol=2,frameon=False)
        axes[1,j].set_xlabel('Added transitions')
        axes[1,j].set_ylim(-.3,6.4)
    axes[0,0].set_ylabel('Training reward per step');axes[1,0].set_ylabel('90 s completions / 6')
    save('06_training')

def main():
    root=Path(sys.argv[1]).resolve()
    pack=root/'analysis'
    ev=pack/'evaluation'
    fg=pack/'figures'
    for folder in [ev,fg]:folder.mkdir(parents=True,exist_ok=True)
    def read(h,name):
        return json.loads((root/h/name/'summary.json').read_text())
    results=merge([read(h,'final') for h in 'AB'])
    lock=json.loads((root/'models/lock.json').read_text())
    for r in results:
        assert r['human']==lock['files']['human.npz']
        if r['policy']:assert r['policy']==lock['files'][('context' if r['mode']=='dynamic' else r['mode'])+'.npz']
    table(ev/'normal.csv',[x for x in results if x['mode']!='dynamic'])
    table(ev/'regression.csv',[x for x in results if x['mode']=='dynamic'])
    stats=desc(results)
    table(ev/'summary.csv',stats)
    tests,data=paired(results)
    table(ev/'pairs.csv',data)
    table(ev/'contrast.csv',tests)
    write(ev/'summary.json',dict(summary=stats,contrasts=tests))
    stage={}
    for step in ['baseline','active']:
        samples=read('A',step)+read('B',step)
        stage[step]=desc(samples)
        table(ev/(step+'_dev.csv'),samples)
    selected=read('A','show')+read('B','show') if (root/'A/show/summary.json').exists() else []
    if selected:
        stage['selected']=desc(selected)
        table(ev/'selected_dev.csv',selected)
    write(ev/'development.json',stage)
    draws=draw(root,fg,results,stage,stats,data)
    write(pack/'checks.json',dict(cells=len(results),duplicates=0,missing=0,locked_models=True,
            sources=30,by_host=[75,75],command_violations=sum(x['hard_violations'] for x in stats),
            old_dynamic_pass=stats[4]['old'],new_dynamic_pass=stats[4]['passed']))
    for r in stats:
        print(r['mode'],r['completed'],r['old'],r['passed'],r['falls'],*[fmt(r[k]) for k in ['mean_seconds','speed','abs_dy','burden']])
    for r in tests: print(r['method'],r['base'],r['N'],r['common'],fmt(r['common_gain']),r['demonstrated'])

if __name__=='__main__':main()

