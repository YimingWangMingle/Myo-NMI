"""What drives the gait? Activation per muscle plus two independently gated quantities."""
from progress import *
from gait import features,from_sim
LABEL=['Hip abductors','Hip adductors','Hamstrings','Biceps femoris, short head',
       'Extensor digitorum longus','Flexor digitorum longus','Gluteus maximus','Iliopsoas',
       'Rectus femoris','Vasti','Gastrocnemius','Soleus','Tibialis anterior']
KEYS=['abd','add','hamstrings','bifemsh','edl','fdl','glutmax','iliopsoas','rectfem','vasti','gastroc','soleus','tibant']
def cycle(signal,hit):
    loc=np.flatnonzero(hit)
    loc=loc[(loc>=10*HZ)&(loc<=90*HZ)]
    if len(loc)<2:raise ValueError('too few complete strides')
    def sample(a,b):
        x=np.arange(a,b+1)
        q=np.linspace(a,b,101)
        return np.stack([np.interp(q,x,y) for y in signal[a:b+1].T])
    return np.mean([sample(a,b) for a,b in zip(loc,loc[1:])],axis=0),len(loc)-1
def extract(name):
    folder=STAGE/'evaluation/A'/name
    gate=read(folder/'gate.json')
    assert gate['group']=='dev' and gate['n']==24 and gate['mode']=='bare' and gate['reference']==sha(ROOT/'reference/dev_reference.npz')
    assert gate['protocol']==sha(HERE/'protocol.yaml') and gate['weights']==sha(STAGE/'checkpoints/A'/name/'latest.npz')
    sums={l.split('  ',1)[1]:l.split('  ',1)[0] for l in (STAGE/'manifest'/('A-'+name+'.sha256')).read_text().splitlines()}
    checked=lambda f:sha(f)==sums[str(f.relative_to(ROOT))]
    assert checked(folder/'gate.json')
    h=host()[0]
    expected=[stem+'_'+leg for leg in 'rl' for stem in KEYS]
    assert list(h.IDENTITY['names'][:26])==expected
    ids=[];acts=[];curves=[];hashes=[];strides=[]
    for i in range(24):
        path=folder/'90'/f'{i:02}.json'
        r=read(path);assert checked(path) and r['index']==i and r['policy']==gate['weights']
        if not r['strict']:continue
        data=path.with_suffix('.npz')
        assert checked(data) and sha(data)==r['trajectory'] and r['nsub']==108000
        with np.load(data) as z:
            obs=z['act'];hit=z['hit']
            assert obs.shape==(4501,26) and (obs>=-1.e-7).all() and (obs<=1+1.e-7).all()
            right,n=cycle(obs[:,:13],hit[:,0]);left,m=cycle(obs[:,13:],hit[:,1])
            g=from_sim(z,r['mass_kg'])
            np.testing.assert_array_equal(g['strides'],[n,m])
            ids.append(i);hashes.append(r['trajectory']);strides.append([n,m]);acts.append([right,left]);curves.append(g['curves'])
    assert len(ids)==gate['strict'] and len(ids)>0
    return gate,np.mean(acts,axis=0),np.mean(curves,axis=0),dict(ids=ids,inputs=hashes,strides=strides)
def render(name):
    gate,a,curves,source=extract(name)
    with np.load(ROOT/'reference/dev_reference.npz') as z:
        ref=z['steady_curves'];human=z['steady_subjects_curves']
    assert human.shape==(7,2,4,101)
    fig=plt.figure(figsize=(14.4,10.2),dpi=110)
    fig.text(.04,.949,'Which muscles drive each step?',weight='bold',fontsize=24)
    fig.text(.04,.912,f"26 simulated muscle actuators     /     no device     /     block {int(name.split('-')[1])}     /     {len(source['ids'])} of 24 starts met strict walking criteria",color=GRAY,fontsize=13)
    cmap=mpl.colors.LinearSegmentedColormap.from_list('excitation',['#F4F5EF','#FBD89B','#F69153','#D63D37','#771D4E'])
    x=np.arange(101)
    for j,(label,l) in enumerate(zip(('Right leg','Left leg'),(.191,.576))):
        ax=fig.add_axes([l,.484,.343,.342])
        ax.set_title(label,loc='left',pad=11,weight='bold',fontsize=15)
        ax.grid(False)
        image=ax.imshow(a[j],aspect='auto',interpolation='nearest',extent=[-.5,100.5,12.5,-.5],cmap=cmap,vmin=0.,vmax=1.)
        ax.set_yticks(range(13),labels=LABEL if j==0 else ['']*13)
        ax.set_yticks(np.arange(.5,12,1.),minor=True)
        ax.tick_params(axis='both',which='both',length=0,pad=6)
        ax.grid(which='minor',axis='y',color='white',lw=1.4,alpha=1.)
        ax.set_xticks(range(0,101,20),labels=[f'{i}%' for i in range(0,101,20)])
        for sp in ax.spines.values():sp.set_visible(False)
    cb=fig.colorbar(image,cax=fig.add_axes([.939,.484,.011,.342]),ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False)
    fig.text(.918,.844,'Activation',weight='bold',ha='left',fontsize=11)
    fig.text(.555,.419,'Same-side contact to next contact   /   normalized gait cycle',color=GRAY,ha='center',fontsize=11)
    axes=[fig.add_axes([l,.135,.396,.206]) for l in [.075,.56]]
    for ax,metric,title,unit in zip(axes,[1,3],['Knee flexion','Vertical ground reaction force'],['Degrees','Body weights']):
        mean_line=ref[:,metric].mean(axis=0)
        q=human[:,:,metric].mean(axis=1)
        ax.fill_between(x,q.min(axis=0),q.max(axis=0),color=REF,alpha=.13,lw=0)
        ax.plot(x,mean_line,lw=2.2,color=REF)
        ax.plot(x,curves[0,metric],lw=2.0,color='#C34C33')
        ax.plot(x,curves[1,metric],lw=1.9,color='#1C5D9A',ls='--')
        ax.set_title(title,loc='left',fontsize=14,pad=11,weight='bold')
        ax.set_xticks(range(0,101,20),labels=[f'{i}%' for i in range(0,101,20)])
        ax.set_xlim(0,100);ax.set_ylabel(unit);ax.spines['left'].set_color('#c2cfd6');ax.spines['bottom'].set_color('#c2cfd6')
    fig.legend([Line2D([],[],color='#C34C33',lw=2),Line2D([],[],color='#1C5D9A',lw=2,ls='--'),Line2D([],[],color=REF,lw=2),Patch(facecolor=REF,alpha=.15)],
               ['Simulation, right','Simulation, left','Human mean, both legs','Range of 7 human subject means'],ncol=4,loc='center',bbox_to_anchor=(.51,.078),fontsize=11)
    fig.text(.5,.028,'Complete cycles at 10–90 s averaged within each trial, then across trials. Activation is simulated. No measured EMG. Human curves are for orientation only.',ha='center',fontsize=10.5,color=GRAY)
    stem='muscle-map-'+name.split('-')[1];outputs={}
    for ext in ['png','svg']:
        f=STAGE/'figures'/(stem+'.'+ext)
        with atomic(f) as fd:fig.savefig(fd,format=ext,dpi=140)
        outputs[f.name]=sha(f)
    plt.close(fig)
    data=STAGE/'evaluation/diagnostics'/(stem+'.csv')
    table(data,[dict(pct=k,**{key+'_'+s:float(a[j,i,k]) for j,s in enumerate('rl') for i,key in enumerate(KEYS)}) for k in range(101)])
    put(STAGE/'manifest'/(stem+'.json'),dict(job=name,source_s=[10,90],seed=5601,weights=gate['weights'],reference=gate['reference'],
         code=sha(__file__),active=False,split='development',strict=gate['strict'],csv=sha(data),outputs=outputs,**source))
    print(stem,len(source['ids']),a.shape,np.round(a[:,11,0],3))
if __name__=='__main__':
    if len(sys.argv)!=2 or not sys.argv[1].isdecimal():raise SystemExit('supply a block number')
    render(f'sequential-{int(sys.argv[1]):03}-bare')
