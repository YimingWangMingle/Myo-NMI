"""Collect both independently fitted CPU arms, with no formal evaluations."""
from c2common import R,S,H,C,dump,get,iso,path,sha,lock
from c2human import baseline,eligible
from p0r_conf import summarize,key
from c2plots import write,export,plt
from pathlib import Path
from datetime import datetime
import numpy as np
import sys,json,shutil

def seed_rows():
    return [r for r in get(R/'diagnostics/baseline/summary.json') if r['mode']=='passive']

def slim(r,trial):
    d={k:r[k] for k in ('index','start_sha','source','stride_fraction','seconds','completed','fall','speed',
        'dy','peak_dy','abs_dy','yaw_change_deg','alt','gap','hinge','hard','passed','per_m','resets','min_height')}
    return dict(trial=trial,**d)

def host():
    finish=get(R/'human-finished.json');assert finish
    out=R/'arms'/H;out.mkdir(parents=True,exist_ok=True)
    initial=baseline();winner=initial
    trials=[];updates=[];wide=[];episodes=[]
    check={v['start_sha'] for v in seed_rows()}
    for folder in sorted((R/'train').glob('[0-9][0-9]')):
        i=int(folder.name)
        result=get(folder/'result.json')
        if not result:raise ValueError('unfinished block '+str(i))
        cfg=get(folder/'config.json');a=cfg['base_step'];b=cfg['budget']
        assert i%2==(H=='A') and cfg['seed']==C['human_seeds'][i-1]
        assert cfg['train_hash']==sha(path('train')) and b==C['steps_per_block'] and a+b==result['step']
        assert result['trial']==i and result['pt']==sha(folder/f'{a+b:08d}.pt')
        assert result['sha']==sha(folder/f'{a+b:08d}.npz')
        rows=get(folder/'wide/summary.json')
        assert len(rows)==24 and {v['start_sha'] for v in rows}==check
        assert all(v['human']==result['sha'] and v['mode']=='passive' and v['split']=='wide' for v in rows)
        assert result['score']==summarize(rows) and all(x>0 for x in result['changes'].values())
        wide.extend(slim(v,i) for v in rows)
        # On a crash, only the latest saved continuation for each training step counts.
        log=[json.loads(l) for l in (folder/'training.jsonl').read_text().splitlines() if l.strip()]
        z={v['step']:v for v in log if a<v['step']<=a+b}
        assert sorted(z)==list(range(a+4096,a+b+1,4096))
        for step in sorted(z):
            t=z[step];e=t['episode_rows']
            updates.append(dict(trial=i,step=step-a,episodes=len(e),**{k:t[k] for k in
                ('reward','kl','pi_batches','value_loss','max_s','sps','late_steps','after60')}))
            for v in e:
                assert len(v)==8 and 100<=v[5]<3000
                episodes.append(dict(trial=i,step=step-a,seconds=v[0],speed=v[1],fall=int(v[2]),
                                phase=int(v[3]),horizon=int(v[4]/50),source=int(v[5]),drift=v[6],last_min_height=v[7]))
        if key(result['score'])>key(winner['score']):winner=result
        ts=(folder/'config.json').stat().st_mtime
        trials.append(dict(trial=i,host=H,seed=cfg['seed'],steps=b,origin=cfg['initial_hash'],candidate=result['sha'],
            lr=cfg['lr'],std=cfg['std'],long=cfg['long'],width=cfg['width'],lateral=cfg['lateral'],position=cfg['position'],
            heading=cfg['heading'],started=iso(ts),ended=result['ended'],kept=winner['trial']==i,
            perturb=bool(cfg['perturb']),actor_l2=result['changes']['actor'],critic_l2=result['changes']['critic'],**result['score']))
    assert winner==finish['best'] and finish['qualified']==eligible(winner)
    if not eligible(winner):assert len(trials)==8
    win=winner['trial']
    for suffix in ('pt','npz'):
        src=Path(winner['file']).with_suffix('.'+suffix)
        shutil.copy2(src,out/('human.'+suffix))
    chosen=get(R/'train'/f'{win:02d}'/'wide/summary.json') if win else seed_rows()
    dump(out/'summary.json',chosen)
    dump(out/'records.json',dict(train=sha(path('train')),wide=sha(path('wide')),host=H,baseline=initial['score'],
        trials=trials,updates=updates,episodes=episodes,dev=wide,winner=win,
        checkpoint=sha(out/'human.pt'),human=sha(out/'human.npz')))
    print(H,'steps',sum(v['steps'] for v in trials),'winner',win,'strict',winner['score']['passed'])

def plots(t,u,s):
    dst=R/'charts';fig,axs=plt.subplots(2,2,figsize=(11.5,7.3))
    for host,c in [('A','#0c8279'),('B','#3562a1')]:
        q=[v for v in t if v['host']==host]
        ids=[v['trial'] for v in q]
        axs[0,0].plot(ids,[v['passed'] for v in q],'-o',color=c,label='CPU '+host,ms=5)
        axs[0,0].scatter(ids,[v['completed'] for v in q],facecolors='none',edgecolors=c)
        axs[0,1].plot(ids,[v['med'] for v in q],'-o',color=c,ms=5)
        for i in ids:
            a=[r for r in u if r['trial']==i]
            for ax,y in zip(axs[1],['reward','value_loss']):
                ax.plot([r['step']/1024 for r in a],[r[y] for r in a],color=c,alpha=.62,lw=1.0)
    axs[0,0].axhline(22,ls='--',color='#a83943',lw=1.3,label='Guard (22)')
    axs[0,0].axhline(s['passed'],ls=':',color='#425267',label='C1 strict')
    axs[0,0].set_ylim(-1,25)
    axs[0,0].legend(loc='lower left',ncol=4,bbox_to_anchor=(-.01,1.14),frameon=False,fontsize=9)
    axs[0,1].axhline(s['med'],ls=':',color='#425267')
    axs[0,1].axhline(1,ls='--',color='#a83943',lw=1.3)
    for ax,name in zip(axs.flat,['Strict passes (solid) and completions (open) / 24','Median absolute drift of completions (m)',
                          'Mean rollout reward per step','Critic loss']):
        ax.set_title(name,fontsize=11,loc='left',weight='bold');ax.grid(axis='y',alpha=.23)
        ax.spines[['right','top']].set_visible(False)
    for ax in axs[0]:ax.set_xlabel('Human PPO block ID');ax.set_xticks(range(1,17))
    for ax in axs[1]:ax.set_xlabel('Thousands of control steps per block (×1024)')
    fig.tight_layout(h_pad=2.3);export(fig,dst/'training.png')

def merge():
    assert H=='A' and not (R/'final').exists()
    dst=R/'charts';dst.mkdir(exist_ok=True)
    folders=[R/'arms'/h for h in 'AB']
    aa,bb=[get(f/'records.json') for f in folders]
    for f,d in zip(folders,(aa,bb)):
        assert d['host']==f.name and d['checkpoint']==sha(f/'human.pt') and d['human']==sha(f/'human.npz')
        assert d['train']==sha(path('train')) and d['wide']==sha(path('wide')) and d['baseline']==baseline()['score']
    def union(k):return sorted(aa[k]+bb[k],key=lambda v:v['trial'])
    t=union('trials');u=union('updates');e=union('episodes')
    assert len(set(v['trial'] for v in t))==len(t)<=len(C['human_seeds'])
    s=baseline()['score']
    win=max([dict(trial=0,**s)]+t,key=key)
    i=win['trial'];qualified=win['passed']>=C['guard'] and win['bad']==0
    assert qualified or len(t)==16
    f=folders[0 if i%2 else 1] if i else None
    if f:assert get(f/'records.json')['winner']==i
    rows=get(f/'summary.json') if f else seed_rows()
    sd=R/'selected';sd.mkdir(exist_ok=True)
    for suffix in ('pt','npz'):shutil.copy2((f or S)/('human.'+suffix),sd/('human.'+suffix))
    assert all(r['human']==sha(sd/'human.npz') for r in rows)
    assert summarize(rows)=={k:win[k] for k in s}
    lock(sd/'summary.json',rows)
    data=dict(trial=i,passive=summarize(rows),qualified=qualified,perturbation_checked=bool(qualified and win.get('perturb')),
        human=sha(sd/'human.npz'),checkpoint=sha(sd/'human.pt'),steps=sum(v['steps'] for v in t),
        after30=sum(v['late_steps'] for v in u),after60=sum(v['after60'] for v in u),episodes=len(e),
        train_falls=sum(v['fall'] for v in e),max_training_time=max(v['max_s'] for v in u),
        train_sources=len({v['source'] for v in e}),started=min(v['started'] for v in t),ended=max(v['ended'] for v in t),
        locked=False)
    data['wall_s']=int((datetime.fromisoformat(data['ended'])-datetime.fromisoformat(data['started'])).total_seconds())
    lock(R/'selection.json',data)
    write(dst/'trials.csv',t);write(dst/'updates.csv',u);write(dst/'episodes.csv',e)
    write(dst/'wide.csv',[slim(r,0) for r in seed_rows()]+union('dev'))
    plots(t,u,s)
    print('selected',i,win['passed'],'/',win['n'],'qualified',qualified,'steps',data['steps'])
if __name__=='__main__':{'host':host,'merge':merge}[sys.argv[1]]()
