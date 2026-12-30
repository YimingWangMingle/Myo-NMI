"""Mac evidence ledger. Every posted label depends on a physical result or artifact."""
from analyze import *
import csv,collections
from concurrent.futures import ThreadPoolExecutor
import shutil
def grid(n):
    with open(E/(n+'.csv')) as f:return list(csv.DictReader(f))
def inspect(p):
    j=read(p);f=p.with_suffix('.npz')
    assert sha(f)==j['archive'] and sha('lock.json')==j['lock']
    key=p.stem;host=j['role'];typ=j['task'][0]
    q=orig(host)/'logs/audit'/p.name
    check=read(q)
    assert check['valid'] and check['sha']==j['archive'] and check['key']==key
    if typ=='closed':
        r=j['result'];assert check['cid']==r['cid'] and check['idx']==r['index'] and check['n']==r['nsub']
    folder=ROOT/'trajectories'/typ/host;folder.mkdir(exist_ok=True,parents=True)
    for source in (p,f):
        dest=folder/source.name
        if not dest.exists():os.link(source,dest)
        assert os.path.samefile(source,dest)
    return dict(host=host,key=key,task=typ,seconds=j['wall'],size=j['size'],archive=j['archive'],receipt=sha(p),audit=sha(q),actor_error=check.get('actor_error'),
            trajectory=str((folder/f.name).relative_to(ROOT)),record=str((folder/p.name).relative_to(ROOT)))
def package():
    validate();s=read('logs/originals.json')
    for v in ('11','14'):
        original=s['packages'][v]
        assert all(sha(Path(original['path'])/k)==val for k,val in original['files'].items())
    packages=[];res=[];frames=[];fingerprints={};frozen=[];jobs=[];cp=[];util={}
    for h in ['A','B','Mac']:
        d=orig(h)/'logs' if h!='Mac' else LOG
        for v in ('11','14'):
            pre,post=[read(d/f'{h}-{v}-{k}.json') for k in ('pre','post')]
            assert pre['frozen']==post['frozen']
            vendor_log=(d/f'{h}-{v}-vendor.log').read_text()
            assert 'OK' in vendor_log and int(vendor_log.split('Ran ')[-1].split()[0])==(7 if v=='11' else 18)
            if h!='Mac':assert pre['adapt']['vendor']==(7 if v=='11' else 18)
            for k,m in pre['modules'].items():
                assert m['sha']==s['required'][v][k] and m['sha']==post['modules'][k]['sha']
                packages.append(dict(role=h,version=v,module=k,sha256=m['sha'],path=m['path']))
            if h!='Mac':
                assert 'Ran 8 tests' in (d/f'{h}-{v}-adapter.log').read_text() and 'OK' in (d/f'{h}-{v}-adapter.log').read_text()
                if v in fingerprints:assert pre['adapt']==fingerprints[v]
                fingerprints[v]=pre['adapt']
            assert pre['frozen']['train_steps']==0
            frozen.append(dict(role=h,v=v,**pre['frozen'],post_exact=True))
        if h=='Mac':continue
        assert read(d/'finished.json')['train_steps']==0
        assert read(d/'audit-done.json')['files']==len(read(d/'finished.json')['done'])
        assert read(d/f'{h}-checkpoint.json')['matched']
        assert read(d/'ready.json')['lock']==sha('lock.json')
        jobs.extend(sorted((orig(h)/'out'/PH).glob('*.json')))
        cpu=[json.loads(x) for x in (d/'cpu.jsonl').read_text().splitlines()]
        for x in cpu:res.append(dict(host=h,**x))
        render=[dict(json.loads(x)) for x in (orig(h)/'video_jobs/resources.jsonl').read_text().splitlines()]
        frames.extend(render)
        u=[x for x in cpu if x['seconds']>=59 and x['live']==x['workers']]
        retr=(d/'retries.jsonl')
        util[h]=dict(capacity=cpu[0]['capacity'],n=len(cpu),windows60=len([a for a in cpu if a['seconds']>=59]),low_windows=len([a for a in cpu if a['seconds']>=59 and a['utilization']<.95]),
          all=sum(a['cpu_s'] for a in cpu)/sum(a['seconds']*a['capacity'] for a in cpu),full_med=np.median([a['utilization'] for a in u]),
          peak=max(a['utilization'] for a in cpu),t_s=sum(a['seconds'] for a in cpu),min_free_MiB=min(a['free_MiB'] for a in cpu),max_rss_MiB=max(a['rss']/2**20 for a in cpu),
          throttled_us_delta=cpu[-1]['cgroup_throttled_us']-cpu[0]['cgroup_throttled_us'],swap_delta_MiB=cpu[-1]['swap_MiB']-cpu[0]['swap_MiB'],
          retries=len(retr.read_text().splitlines()) if retr.exists() else 0,bench=read(d/'ready.json')['bench'],render_frames=render[-1]['frames'],render_wall_s=sum(r['dt'] for r in render))
        l=orig(h)/'legacy'/h
        assert all(sha(l/k)==v for k,v in read(l/'paused.json')['sha'].items())
    for k in ['pt','export','total','additional','config','norm','fixed_in']:assert len({r[k] for r in frozen})==1
    assert len({r['action'] for r in frozen if r['role']!='Mac'})==1
    assert len({r['action'] for r in frozen if r['role']=='Mac'})==1
    put(LOG/'frozen.json',frozen);table(LOG/'modules.csv',packages)
    table(LOG/'utilization.csv',res);table(LOG/'render-cpu.csv',frames);put(LOG/'throughput.json',util)
    with ThreadPoolExecutor(6) as pool:checked=list(pool.map(inspect,jobs))
    assert len(set(x['key'] for x in checked))==len(checked)==292
    assert {tuple(read(f)['task']) for f in jobs}=={tuple(t) for group in read('plan.json').values() for t in group}
    assert sum(x['task']=='closed' for x in checked)==192
    table(LOG/'backup.csv',checked)
    short=dict(task_count=len(checked),unique_count=len(set(x['key'] for x in checked)),simulations=sum(x['task']=='closed' for x in checked),
            bytes=sum(x['size'] for x in checked),server_replay_abs=max(x['actor_error'] or 0 for x in checked),
            verified=True,all_modules=len(packages),train_steps=0,lock=sha('lock.json'),verified_at=time.time())
    put(LOG/'backup.json',short)
    print(short)
    print({k:(float(a['full_med']),a['all'],a['retries']) for k,a in util.items()})
    return short
LOG=ROOT/'logs'
def gates():
    confirmed=read('logs/backup.json')
    lock=read('lock.json')
    s=read(E/'static.json');mig=read(E/'migration.json');full=read(E/'migration_full.json')
    stat=grid('static_validation');dyn=grid('dynamic_validation')
    off=read(E/'dynamic.json');c=read(E/'closed.json');p=read(E/'passive_balance.json')
    t=read(E/'mac-observation-11.json');assert t==read(E/'mac-observation-14.json') and len(t)==24
    mac=dict(n=sum(a['frames'] for a in t),outside=sum(a['beyond_1e6'] for a in t),peak=max(a['overall_max'] for a in t))
    put(E/'platform.json',mac)
    row={}
    def add(k,flag,values,threshold,evidence):
        row[k]=dict(status='PASS' if flag else 'FAIL',measurement=values,threshold=threshold,evidence=evidence)
    add('G1',confirmed['verified'] and confirmed['train_steps']==0 and confirmed['server_replay_abs']<=1e-6,
        dict(vendor_tests=[7,18],adapter_per_version=8,hosts=2,unchanged=True,train_steps=0,actor_replay=confirmed['server_replay_abs']),
        P['gates']['G1'],['logs/modules.csv','logs/backup.json','logs/frozen.json','logs/originals.json'])
    add('G2',mig['identical']==24 and max(mig[z] for z in ['action','q20','v20'])<=1e-6 and full['strict']==20 and full['matches']==full['initial']==full['previous_match']==24 and not full['field_divergence'],
       dict(first=mig,closed=full),P['gates']['G2'],['evaluation/migration.csv','evaluation/migration_full.csv','evaluation/platform.json'])
    scans=stat+dyn
    active_min=min([float(r['active_min']) for r in scans if '-14-' in r['task']]+[r['active_min'] for r in c['sides'] if r['cid'] in (5,7,8)])
    active_max=max([float(r['active_max']) for r in scans if '-14-' in r['task']]+[r['active_peak'] for r in c['sides'] if r['cid'] in (5,7,8)])
    close=max(r['peak_N'] for r in c['sides'] if r['cid'] in (5,7,8))
    pk=max(float(r['peak']) for r in scans)
    install0=receipts('static')['static-14-00'][1]
    with np.load(install0) as z:instant=z['data'][0,:,4]
    add('G3',max(abs(x) for x in list(instant)+s['install'])<=.1 and active_max<=100.01 and active_min>=-.01 and pk>100 and max(s['install_max'])>=99.99,
       dict(first_N=instant,settled_N=s['install'],at_100_N=s['install_max'],actual_active=[active_min,active_max],peak_total_N=pk,walking_peak_N=close),
       P['gates']['G3'],['version_diff.md','evaluation/static.csv','evaluation/dynamic_validation.csv','evaluation/side_summary.csv'])
    audit={k:max(float(r[k]) for r in scans) for k in ('pair','torque_error','force_error','reference_error','geometry_mm','state_mm','balance_J','work_error','align_error','bad','force_bad','torque_bad')}
    audit['samples']=sum(int(r['samples']) for r in scans)
    audit['passive_gain_new']=sum(r['count_apparent_gain'] for r in p if r['v']=='14')
    audit['max_exact_cycle_error_J']=max(r['max_exact_error_J'] for r in p)
    audit['converged']=all(p[i]['summed_abs_step_J']>p[i+2]['summed_abs_step_J']>p[i+4]['summed_abs_step_J'] for i in (0,1,6,7,12,13,18,19))
    add('G4',audit['converged'] and audit['force_error']<=.1 and audit['torque_error']<=.05 and audit['pair']<=.01 and audit['balance_J']<=1e-7 and
        max(audit[k] for k in ('bad','force_bad','torque_bad','passive_gain_new'))==0 and audit['max_exact_cycle_error_J']<=1e-7 and audit['state_mm']<1e-6 and audit['geometry_mm']<1e-6 and audit['work_error']<1e-7,
        audit,P['gates']['G4'],['evaluation/static_validation.csv','evaluation/dynamic_validation.csv','evaluation/energy.csv','evaluation/passive_balance.csv','evaluation/convergence.csv'])
    x=[a for a in off if a['version']=='14'];assert len(x)==4
    add('G5',all(a['n']>=10 and a['pass_fraction']>=.9 for a in x) and s['release_n']==s['return_ok']>0 and s['unstable']==0,
        dict(cycles=x,static=s),P['gates']['G5'],['evaluation/step.csv','evaluation/cycles.csv','evaluation/controllability.csv','evaluation/dynamic.csv'])
    x=dict(unique=confirmed['simulations'],completed=c['complete'],falls=c['failures'],terminations=len(grid('episodes')),
            **{k:sum(r[k] for r in c['groups']) for k in ('numeric','terrain','device','human')})
    add('G6',x['unique']==x['terminations']==x['completed']+x['falls']==192 and x['numeric']==x['terrain']==x['device']==0,x,
        P['gates']['G6'],['evaluation/trajectory_index.csv','evaluation/episodes.csv','evaluation/focus.csv','logs/backup.csv'])
    passed=all(a['status']=='PASS' for a in row.values())
    row['G7']=dict(status='BLOCKED',threshold=P['gates']['G7'],measurement='awaiting publication and archive verification',evidence=['SHA256SUMS','logs/delivery.json'])
    result=dict(stage='A0-R',engineering='PASS' if passed else 'FAIL',training_steps=0,auto_continue=False,holdout='sealed',protocol=PH,inputs_and_code=sha('lock.json'),gates=row)
    for a in list(row.values())[:6]:assert all(Path(f).exists() for f in a['evidence']),a
    put('gate.json',result)
    print('engineering',result['engineering'],[k for k,v in row.items() if v['status']!='PASS'],audit)
if __name__=='__main__':
    if '--archives' in sys.argv:package()
    if '--gates' in sys.argv:gates()
