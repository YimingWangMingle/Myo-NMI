"""Secondary plateaus, cuff work and compensation. No additional selection."""
from c2common import R,get,sha
from c2probe import CONDITIONS,CURVES
from c2plots import np,write,export,plt,avg
import sys

def window(row,s,name):
    ramp=name=='ramp'
    a,b=(0,200) if ramp else (200,600)
    if len(s)<b or s[b-1,0] < b/50-1e-7:return None
    dx=s[b-1,3]-(s[a-1,3] if a else 0.)
    t=s[a:b]
    assert np.isclose(t[-1,0],b/50,atol=1e-6)
    if not ramp:
        expect=1-np.array(CONDITIONS[row['condition']])
        np.testing.assert_allclose(t[:,1:3]-expect,0.,atol=1e-8,rtol=0)
    def rms(z):return float(np.mean(z**2)**.5)
    cost=t[:,16].sum()/50
    target=t[:,17].sum()/50
    p=t[:,14:16]
    return dict(index=row['index'],source=row['source'],condition=row['condition'],curve=row['curve'],window=name,
      full_pass=row['passed'],full_speed=row['speed'],distance=dx,speed=dx/((b-a)/50),
      torque_request=rms(t[:,8:10]),torque_motor=rms(t[:,10:12]),torque_cuff=rms(t[:,12:14]),
      guard_fraction=np.mean(t[:,18]!=0),power_positive=np.maximum(0,p).sum(1).mean(),
      power_negative=np.minimum(0,p).sum(1).mean(),power=p.sum(1).mean(),a2=t[:,16].mean(),
      cost=cost/dx if dx>0 else None,target=target/dx if dx>0 else None,other=(cost-target)/dx if dx>0 else None)

def main(folder):
    root=R/folder;out=root/'charts';out.mkdir(exist_ok=True)
    pred=get(root/'training-choice.json')
    assert pred['seal']==sha(root/'train.json')
    by={};rows=[]
    for split,n in [('train',288),('wide',576)]:
        q=get(root/(split+'.json'));assert len(q)==n
        for r in q:
            p=root/split/('%03d'%r['index'])/(r['condition']+'-'+r['curve']+'.npz')
            assert r['trace']==sha(p)
            with np.load(p) as z:s=z['signal']
            assert s.shape[1]==19 and np.isfinite(s).all() and len(s)<=600
            dt=np.diff(s[:,0],prepend=0.)
            assert (dt>0).all() and dt.max()<=.020001
            if r['per_m'] is not None:
                np.testing.assert_allclose([dt@s[:,j]/s[-1,3] for j in [16,17]],[r['per_m'],r['target']],rtol=1e-8)
            if split!='wide':continue
            for what in ('ramp','hold'):
                a=window(r,s,what)
                if a:
                    rows.append(a)
                    by[(a['condition'],a['curve'],what,a['source'])]=a
    assert len(by)==len(rows)
    write(out/'windows.csv',rows)
    mech=[];paired=[]
    for cond in CONDITIONS:
        for w in ('ramp','hold'):
            def where(k):return [v for v in rows if (v['condition'],v['curve'],v['window'])==(cond,k,w)]
            for k in CURVES:
                x=where(k)
                cols=['torque_request','torque_motor','torque_cuff','power_positive','power_negative','power','a2','guard_fraction']
                mech.append(dict(condition=cond,curve=k,window=w,complete=len(x),**{c:avg([v[c] for v in x]) for c in cols}))
            common=pred['common'];lookup=pred['chosen'][cond]
            for label,left,right in [('lookup-common',lookup,common),('common-zero',common,'zero'),('lookup-zero',lookup,'zero')]:
                pair=[]
                for u in where(left):
                    v=by.get((cond,right,w,u['source']))
                    if not v or not (u['full_pass'] and v['full_pass']):continue
                    if abs(u['full_speed']-v['full_speed'])>.03 or abs(u['speed']-v['speed'])>.03:continue
                    if min(u['distance'],v['distance'])<=0:continue
                    pair.append((u,v))
                row=dict(condition=cond,window=w,comparison=label,active=left,reference=right,n=len(pair))
                for col in ('cost','target','other'):
                    row[col+'_pct']=avg([100*(1-a[col]/b[col]) for a,b in pair])
                for col in ('power_positive','power_negative','power','a2','torque_cuff','speed'):
                    row['delta_'+col]=avg([a[col]-b[col] for a,b in pair])
                paired.append(row)
    write(out/'window-mechanics.csv',mech);write(out/'window-pairs.csv',paired)
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.7))
    keys=['torque_motor','torque_cuff','power']
    for ax,key,label in zip(axes,keys,['Motor RMS (Nm)','Cuff hip moment RMS (Nm)','Mean net cuff power (W)']):
        for i,(cond,color) in enumerate(zip(CONDITIONS,['#275481','#ce5148','#19857a','#996531'])):
            z=[v[key] for v in mech if v['window']=='hold' and v['condition']==cond]
            ax.scatter(z,np.arange(6)+.12*(i-1.5),s=30,color=color,label=cond.title())
        ax.set_yticks(range(6),[k.title() for k in CURVES])
        ax.set_title(label,fontsize=11,loc='left',fontweight='bold');ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('4–12 s plateau   /   all completed development windows',fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.99))
    export(fig,out/'transfer.png')
    print('validated 864 raw traces,',len(rows),'development windows')
if __name__=='__main__':main(sys.argv[1])
