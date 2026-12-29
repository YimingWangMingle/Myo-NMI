"""A1. Continue the newly selected focus policy, then test single changes with evidence."""
from loading_study import *

def fresh(q,source,repairs):
    return not any(r['init']==source and r['mode']==q['mode'] and r['changed']==repairs for r in q['jobs'])

def begin(q):
    if not (q['role']=='A' and q['mode']=='bare' and q['needs_audit'] and q.get('loading_done')
            and not q['complete'] and not q.get('sustain_done') and not q.get('remaining_hypotheses')):
        raise ValueError('original queue open or wrong arm')
    b=q['best']['bare']
    if 'focus_starts' not in b['repairs'] or not fresh(q,b['id'],b['repairs']):
        raise ValueError('requires untested continuation from a selected focused parent')
    q.update(sustain_active=True,sustain_start=q['next_id'],sustain_tested=[],sustain_origin=b['id'],
             sustain_mark=None,remaining_hypotheses=True,needs_audit=False,failed_changes=0,tried=[],
             stalls=0,pending_change=False,source=b['id'],repairs=b['repairs'][:])

def decide(q):
    b=q['best'][q['mode']]
    base=b['repairs']
    # No same-parent replay. The first 3 consecutive misses trigger a rollback.
    n=q['next_id']-q['sustain_start']
    last=q['jobs'][-1]
    if n==0:return ('continue',b['id'],base)
    if n>=12:return None
    if last['improved'] or (last['changed']==base and not last.get('rollback') and q['stalls'] in (1,2)):
        if fresh(q,last['id'],base):return ('continue',last['id'],base)
    p=next(r['performance'] for r in q['jobs'] if r['id']==b['id'])
    for k,ok in [('revisit',p['startup_falls']>0),('stratify',p['startup_falls']>0),
                 ('gait',not p['gait'])]:
        if ok and k not in base+q['sustain_tested'] and fresh(q,b['id'],base+[k]):
            return (k,b['id'],base+[k])
    return None

def prep(q):
    if q['sustain_mark']==q['next_id']:return True
    plan=decide(q)
    b=q['best']['bare']
    if not plan or plan[0]!='continue' or q['next_id']==q['sustain_start']:
        examine(b['id'],'bare')
        details=review(SH/b['id'])
        proof=focus.register(STAGE/'support/A/landing',HISTORY/'focus.json')
        put(HISTORY/f"sustain-{q['next_id']:03}.json",dict(code=sha(__file__),audit=details,new_plan=plan,
            best=b,proof=proof,reason='Selected focus model had no continued block. Short failed episodes give few samples. Test reset duration or coverage separately, then angle tracking only on gait failure.'))
    if not plan:
        q.update(sustain_active=False,sustain_done=True,remaining_hypotheses=False,needs_audit=True,
                 repairs=b['repairs'],source=b['id'],pending_change=False)
        put(QUEUE,q)
        status('root_cause_review',added=q['added'],best=q['best'])
        return False
    switch,source,keys=plan
    if switch!='continue':
        q['sustain_tested'].append(switch)
        q.update(stalls=0,pending_change=True)
    else:q['pending_change']=False
    q.update(source=source,repairs=keys,needs_audit=False,sustain_mark=q['next_id'])
    put(QUEUE,q)
    return True

def execute_sustain():
    verify_start()
    if H!='A':raise ValueError('not the sequential branch')
    q=read(QUEUE)
    if q['complete'] or q.get('sustain_done'):return
    if not q.get('sustain_active'):begin(q)
    while q['mode']=='bare' and not q['complete']:
        wait_peers()
        if not prep(q):return
        if not fresh(q,q['source'],q['repairs']):raise ValueError('repeat')
        name=f"{q['branch']}-{q['next_id']:03}-bare"
        c=cfg(q)
        c['sustain_code']=sha(__file__)
        status('training',task=name,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Loading('bare')
        ck=train(c,file_for(q),STAGE/'checkpoints'/H/name)
        summarize_coverage(ck)
        wait_peers()
        status('development',task=name,added=q['added']+W['aligned_steps'])
        g=batch(name,'bare',ck.with_suffix('.npz'),.9)
        q=update(q,name,g,c)
        status('recorded',task=name,added=q['added'],metrics=summary(g))
    q.update(sustain_active=False,sustain_done=True)
    put(QUEUE,q)
    if not q['complete']:run()
    else:status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):execute_sustain()
