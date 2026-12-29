"""Independent read-only A1 release check. Neither evaluation nor promotion is requested here."""
from evaluate import *
def audit_one(gdir):
    parent=gdir.parent.name
    if parent not in ('A','B') or gdir.name.startswith('baseline-'):raise ValueError(gdir.name)
    receipt=STAGE/'manifest'/(parent+'-'+gdir.name+'.sha256')
    gate=read(gdir/'gate.json')
    assert receipt.is_file() and gate['job']==gdir.name and gate['group']=='dev' and gate['input_speed']==.9
    assert gate['reference']==sha(ROOT/'reference/dev_reference.npz') and gate['protocol']==sha(HERE/'protocol.yaml')
    assert gate['starts']==sha(START)
    bank=clean_bank()
    ck=STAGE/'checkpoints'/parent/gdir.name
    assert sha(ck/'latest.npz')==gate['weights']
    assert sha(ck/'latest.pt')==read(ck/'latest.sha.json')['digest']
    cfg=read(ck/'config.json')
    assert cfg['mode']==gate['mode'] and cfg['seed']==read(STAGE/'configs/training.json')['seed']
    assert read(ck/'progress.json')['additional']==P['ppo']['aligned_steps']
    # Older checkpoints use their own signed source. Only corrected rescoring is eligible here.
    records=[]
    expected={line.split('  ',1)[1]:line.split('  ',1)[0] for line in receipt.read_text().splitlines()}
    def checked(p):
        assert sha(p)==expected[str(p.relative_to(ROOT))]
        return read(p)
    assert checked(gdir/'gate.json')==gate
    for t in (5,30,90):
        requested=read(START)['short'] if t<90 else list(range(24))
        assert sorted(int(k.stem) for k in (gdir/str(t)).glob('??.json'))==sorted(requested)
        for i in requested:
            p=gdir/str(t)/f'{i:02}.json';r=checked(p)
            assert r['index']==i and r['source']==bank['source'][i] and r['group']=='dev'
            assert r['policy']==gate['weights'] and r['input_speed']==.9 and r['horizon_s']==t
            assert r['mode']==gate['mode'] and r['single_reset']
            if t==90:
                assert r['trajectory']==expected[str(p.with_suffix('.npz').relative_to(ROOT))]
                assert r['strict']==(not r['errors'])
                assert r['hard']==bool(r['hard_force'] or r['ankle_over_count'])
                records.append(r)
    computed=grading(records)
    for k in ('strict','complete','fall','hard','walk','gait','development_pass','force_errors','rank'):
        np.testing.assert_allclose(gate[k],computed[k],atol=1e-10,rtol=0)
    item={k:gate[k] for k in ('job','mode','strict','complete','fall','hard','walk','gait','development_pass','weights','rank')}
    item.update(host=parent,checkpoint=sha(ck/'latest.pt'),screened=[6,6],cohort=gate['starts'],seed=cfg['seed'],
                blocked_by=[k for k,flag in [('strict',gate['strict']<22),('joint_or_force',gate['hard']!=0),
                   ('gait',not gate['gait'])] if flag],failed_indices=[r['index'] for r in records if not r['strict']],
                gait_over={} if 'median' not in computed else {name:float(actual/limit) for name,actual,limit in zip(LABELS,computed['median'],target()['tol']) if actual>limit},
                gate_digest=sha(gdir/'gate.json'),init_hashes=arr(np.array([r['init_hash'] for r in records])))
    return item
def decide(rows):
    best={}
    for h,mode,key in [('A','bare','bare'),('A','mass','mass'),('A','passive','sequential_passive'),('B','passive','direct_passive')]:
        subset=[r for r in rows if r['mode']==mode and r['host']==h]
        best[key]=max(subset,key=lambda r:r['rank']) if subset else None
    a=[r for r in rows if r['host']=='A']
    b=[r for r in rows if r['host']=='B']
    paired=len(a)>0 and len(a)==len(b)
    shared=len({r['init_hashes'] for r in rows})==1
    candidate=best['sequential_passive']
    eligible=bool(best['bare'] and best['bare']['development_pass'] and best['mass'] and candidate and candidate['development_pass'])
    return dict(stage='A1',eligible_for_release_audit=bool(shared and paired and eligible),required_per_arm=22,starts=24,
          hard_max=0,active_training_permitted=False,paired_budget=paired,identical_starts=shared,
          verified_full_blocks=dict(A=len(a),B=len(b)),best=best,formal='sealed',benefit='not tested',
          protocol=sha(HERE/'protocol.yaml'),report_and_release_pending=True)
def build():
    rows=[]
    for role in 'AB':
        for p in sorted((STAGE/'evaluation'/role).glob('*/gate.json')):
            if p.parent.name.startswith('baseline-'):continue
            if not (STAGE/'checkpoints'/role/p.parent.name/'latest.npz').exists():continue
            row=audit_one(p.parent)
            rows.append(row)
    result=decide(rows)
    if rows and not result['identical_starts']:raise ValueError('unpaired initialization')
    put(STAGE/'decision.json',result)
    print(result['verified_full_blocks'],[(k,r['strict']) for k,r in result['best'].items() if r],result['eligible_for_release_audit'])
if __name__=='__main__':build()
