"""Recompute affected gates after the welded-plane GRF fix without retraining old policies."""
from dispatch import *
OLD=ROOT.parent/'ankle-v1'
def old_jobs():
    prior=read(OLD/'A1/configs/training.json')
    new=read(LOCKED)
    assert prior['cohort']==new['cohort'] and prior['reference']==new['reference']
    assert {k for k,v in prior['signatures'].items() if new['signatures'][k]!=v}=={'trials.py','protocol.yaml'}
    assert (OLD/'STOP').exists()
    archive=OLD/'A1/checkpoints'/H
    audit=[]
    for d in sorted(archive.iterdir()):
        p=d/'latest.pt'
        if not p.is_file():continue
        meta=read(p.with_suffix('.sha.json'))
        assert meta['digest']==sha(p)
        ck=load_ck(torchlib(),p)
        assert ck['code']==prior['signatures']
        assert ck['config']['reference']==new['reference']
        assert ck['config']['protocol']==prior['protocol']
        for a,b in zip(ck['actor'].values(),actor_weights(p.with_suffix('.npz'))):
            np.testing.assert_array_equal(a.numpy(),b)
        audit.append(dict(name=d.name,parent=ck['lineage'],digest=sha(p),added=ck['added'],config=ck['config'],
             complete=ck['added']==W['aligned_steps'],mode=ck['config']['mode']))
    put(HISTORY/'prior.json',audit)
    return audit

def recompute():
    lease(600);field();preflight()
    if (HISTORY/'reassessed.json').exists():return
    jobs=old_jobs()
    role='bare' if H=='A' else 'passive'
    calibrate()
    for feat in (1.25,.9):
        wait_peers()
        status('reassess_h1',task=f'baseline-{role}-{feat}')
        batch(f'baseline-{role}-{feat}',role,SEED/'h1_selected.npz',feat)
    q=default_queue()
    for item in jobs:
        name=item['name']
        src=OLD/'A1/checkpoints'/H/name
        if not item['complete']:
            # The superseded, incomplete batch remains evidence and never enters model selection.
            dest=STAGE/'interrupted'/H/name
            shutil.copytree(src,dest,dirs_exist_ok=True)
            assert sha(dest/'latest.pt')==item['digest']
            continue
        dest=STAGE/'checkpoints'/H/name
        shutil.copytree(src,dest,dirs_exist_ok=True)
        assert sha(dest/'latest.pt')==item['digest']
        wait_peers()
        status('reassess_checkpoint',task=name,added=q['added']+item['added'])
        new=batch(name,item['mode'],dest/'latest.npz',.9)
        orig=OLD/'A1/evaluation'/H/name
        checks=[]
        for p in sorted((orig/'90').glob('??.json')):
            row=read(p);rerun=read(SH/name/'90'/p.name)
            # Only the exo phase baseline (in A0) depends on the corrected event controller.
            for key in ['init_hash','nsub','fall','strict' if row['hard'] else 'hard','hard','ankle_over_count']:
                if row[key]!=rerun[key]:raise ValueError((name,p.name,key))
            for key in ['speed_m_s','lateral_m','forward_m']:
                if abs(row[key]-rerun[key])>1e-10:raise ValueError((name,p.name,key))
            checks.append(dict(index=row['index'],old_hits=[row['R_hits'],row['L_hits']],hits=[rerun['R_hits'],rerun['L_hits']],
                old_alternating=row['alternating'],new_alternating=rerun['alternating'],same_physics=True))
        table(HISTORY/(name+'-change.csv'),checks)
        init='H1' if item['parent']==sha(A0/'checkpoints/human.pt') else next(x['name'] for x in jobs if x['digest']==item['parent'])
        rec=dict(id=name,init=init,mode=item['mode'],added=item['added'],policy=new['weights'],performance=summary(new),
             changed=item['config']['repair'],replayed=True)
        previous=q['best'].get(role);won=not previous or new['rank']>previous['rank']
        rec['improved']=won
        if won:
            q['best'][role]=dict(id=name,rank=new['rank'],repairs=rec['changed'],passed=new['development_pass'])
            q.update(stalls=0,tried=[],failed_changes=0)
        else:
            q['stalls']+=1
            if rec['changed'] and rec['changed'][-1] not in q['tried']:
                q['failed_changes']+=1
                q['tried'].append(rec['changed'][-1])
        q['jobs'].append(rec);q['added']+=item['added'];q['next_id']+=1
        put(HISTORY/(name+'.json'),rec)
        put(HISTORY/'migration-progress.json',q)
    top=q['best'][role]
    q['source']=top['id'];q['repairs']=top['repairs']
    if q['stalls']>=W['plateau']:
        fix=diagnosis(read(SH/top['id']/'gate.json'),q['tried']+top['repairs'])
        if fix:
            q['tried'].append(fix);q.update(repairs=top['repairs']+[fix],pending_change=True,stalls=0)
    q['prior_unranked_steps']=sum(j['added'] for j in jobs if not j['complete'])
    put(QUEUE,q)
    put(HISTORY/'reassessed.json',dict(rerun=len(q['jobs']),all_jobs=len(jobs),best=q['best'],steps=q['added'],protocol=sha(HERE/'protocol.yaml')))
    status('reassessed',best=q['best'],added=q['added'])

if __name__=='__main__':
    with lock(ROOT/'ops/locks/A1'):
        recompute()
