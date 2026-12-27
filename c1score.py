"""C1 paired analysis. Accept only signed-off independent outputs."""
import csv, argparse, hashlib, json
from pathlib import Path
import numpy as np
from c1signal import ALL,FATIGUE

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def mean(a):
    a=list(a)
    return float(np.mean(a)) if a else None
def median(a):
    a=list(a)
    return float(np.median(a)) if a else None
def summary(rows):
    full=[r for r in rows if r['completed']]
    hard=sum(not r['hard'] or r['hinge']>0 or (r['completed'] and r['gap']>50) for r in rows)
    n=sum(r['passed'] for r in rows)
    return dict(n=len(rows),completed=len(full),passed=n,old=sum(r['old'] for r in rows),
      falls=sum(r['fall'] for r in rows),early=sum(r['fall'] and r['seconds']<=20 for r in rows),
      hard=hard,any_gap=sum(r['gap']>50 for r in rows),seconds=mean(r['seconds'] for r in rows),
      speed=mean(r['speed'] for r in full),median_y=median(r['abs_dy'] for r in full),
      mean_y=mean(r['abs_dy'] for r in full),p90_y=float(np.quantile([r['abs_dy'] for r in full],.9)) if full else None,
      burden=mean(r['per_m'] for r in full),peak_motor=max(r['motor'] for r in rows),
      qualifies=(len(rows)==30 and n>=27 and hard==0))

def gain(pairs,metric='per_m'):
    return [100*(1-a[metric]/b[metric]) for a,b in pairs if a.get(metric) is not None and b.get(metric,0)>0]

def pairs(a,b):
    assert len(a)==len(b)>0
    assert len(set(i['source'] for i in a))==len(a)
    pair=list(zip(a,b))
    for x,y in pair:
        assert all(x[k]==y[k] for k in ('index','source','start_sha','human','speed_input','split'))
    both=[(x,y) for x,y in pair if x['completed'] and y['completed']]
    same=[(x,y) for x,y in both if abs(x['speed']-y['speed'])<=.03]
    strict=[(x,y) for x,y in same if x['passed'] and y['passed']]
    delta=gain(strict)
    assert len(delta)==len(strict)
    ci=None
    if len(delta)>=10:
        sample=np.random.default_rng(5601).choice(delta,size=(10000,len(delta)),replace=True)
        ci=np.percentile(sample.mean(1),[2.5,97.5]).tolist()
    wins=sum(x['passed'] and not y['passed'] for x,y in pair)
    losses=sum(y['passed'] and not x['passed'] for x,y in pair)
    dv=mean(abs(x['speed']-.9)-abs(y['speed']-.9) for x,y in strict)
    stability=wins>=losses and sum(x['fall'] for x in a)<=sum(x['fall'] for x in b)
    pre=[(x,y) for x,y in pair if x['first5'] is not None and y['first5'] is not None]
    return dict(n=len(pair),only_correct=wins,only_reference=losses,both_complete=len(both),
        common_pct=mean(gain(both)),common_matched=len(same),matched_pct=mean(gain(same)),
        valid=len(delta),mean_pct=mean(delta),median_pct=median(delta),ci=ci,
        post20_pct=mean(gain(strict,'post_per_m')),speed_error_change=dv,
        prefix_n=len(pre),prefix_pct=mean(gain(pre,'first5')),stability_ok=stability,
        criteria_met=bool(ci and ci[0]>0 and stability and dv<=0))

def check_row(r,lock):
    i=r['index'];host=r['host'];m=r['mode']
    assert i in lock['split'][host] and r['source']==lock['sources'][i] and r['bank']==lock['bank']
    assert r['policy']==lock['policies'][m] and r['human']==lock['human'] and r['split']=='c1test'
    assert r['resets']==1 and r['speed_input']==1.25 and r['fall']==(r['min_height']<.70)
    assert r['completed']==(not r['fall'] and r['steps']==108000 and abs(r['seconds']-90)<1e-6)
    active=m not in ('fatpass','passive')
    ok=r['completed'] and .81<=r['speed']<=.99 and r['alt']>=4 and r['hard'] and r['gap']<=50 and r['hinge']==0
    ok=ok and (r['motor']>1e-5 if active else r['motor']==0)
    assert r['old']==ok and r['passed']==(ok and r['abs_dy']<=1.)
    if r['distance']>0:assert abs(r['per_m']-r['integral']/r['distance'])<1e-8

def analyze(root,out):
    hosts=[root/h/'results' for h in 'AB']
    lock=read(hosts[0]/'c1.lock'); locksha=digest(hosts[0]/'c1.lock')
    choice=read(root/'A/seed/decision.json')
    assert digest(root/'A/seed/decision.json')==lock['selection']
    records=[]
    assert set(lock['modes'])==set(ALL) and len(lock['sources'])==len(set(lock['sources']))==30
    for h,p in zip('AB',hosts):
        signed=read(p/'verified.json')
        assert digest(p/'c1.lock')==locksha==signed['lock'] and signed['host']==h
        assert digest(p/'final/summary.json')==signed['summary']
        assert sorted(r['index'] for r in signed['checks'] if r['early_equal'] and r['physical_equal'])==lock['split'][h]
        local=read(p/'final/summary.json')
        assert len(local)==signed['episodes']==len(lock['split'][h])*len(ALL)
        for r in local:
            assert r['host']==h and r['lock']==locksha
            check_row(r,lock)
        records+=local
    assert len(records)==len({(r['index'],r['mode']) for r in records})==240
    bymode={m:sorted([r for r in records if r['mode']==m],key=lambda r:r['index']) for m in ALL}
    assert all([r['index'] for r in group]==list(range(30)) for group in bymode.values())
    for rows in zip(*bymode.values()):
        assert len({x['start_sha'] for x in rows})==1
    sums={m:summary(bymode[m]) for m in ALL}
    vs={m:pairs(bymode['revised'],bymode[m]) for m in ('fixed','fatpass','fatnom','swapped','oldctx')}
    signal=[r for r in bymode['revised'] if r.get('changed_n',0)>0]
    def pooled(k):
        return float(np.sqrt(np.average([r[k]**2 for r in signal],weights=[r['changed_n'] for r in signal]))) if signal else None
    dr=pooled('delta_rms');mr=pooled('motor_rms')
    both=sums['normal']['qualifies'] and sums['revised']['qualifies']
    system=choice['qualified'] and both and sums['passive']['qualifies']
    effect=system and vs['fixed']['criteria_met']
    report=dict(lock=locksha,summary=sums,vs=vs,information=effect,assistance=effect and vs['fatpass']['criteria_met'],
        guard=choice['qualified'],actor=both,system=system,signal=dict(episodes=len(signal),
        n=sum(r['changed_n'] for r in signal),delta_rms=dr,motor_rms=mr,ratio_pct=100*dr/mr if mr else None))
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,table in [('conditions',sums),('paired',vs)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=['mode',*next(iter(table.values())).keys()],lineterminator='\n')
            wr.writeheader();wr.writerows(dict(mode=k,**v) for k,v in table.items())
    with (out/'episodes.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in records))),lineterminator='\n')
        wr.writeheader();wr.writerows(sorted(records,key=lambda r:(r['index'],r['mode'])))
    print('verified',len(records),'system',system,'information',effect,'assistance',report['assistance'])
    return report

if __name__=='__main__':
    import sys
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))

