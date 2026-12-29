"""Register early falls shared across three fixed policies, using only the training bank."""
from evaluate import *
HISTORY_KEYS=('h1','sequential-009-bare','sequential-023-bare')
def repeated_failures(sets):
    if len(sets)!=3 or any(len(group)!=96 for group in sets):raise ValueError('incomplete historical sweep')
    eligible=[]
    for i,triplet in enumerate(zip(*sets)):
        if any(r['index']!=i or not r['train_only'] or r['selection'] or r['mode']!='bare' for r in triplet):
            raise ValueError('training starts only')
        if len({r['init_hash'] for r in triplet})!=1:raise ValueError('unmatched initial conditions')
        if all(r['fall'] and r['elapsed_s']<5. and not r['initial_over'] for r in triplet):eligible.append(i)
    return eligible
def evidence(root):
    groups=[];policies={};hashes={}
    source=bank('train')['source']
    fp=sha(SEED/'train.npz')
    for name in HISTORY_KEYS:
        p=root/name
        w=SEED/'h1_selected.npz' if name=='h1' else STAGE/'checkpoints/A'/name/'latest.npz'
        ck=sha(w)
        paths=[p/f'{i:02}.json' for i in range(96)]
        rows=[read(f) for f in paths]
        for i,r in enumerate(rows):
            assert r['starts']==fp and r['source']==source[i] and r['weights']==ck
            assert r['version']==P['version'] and r['single_reset']
        policies[name]=ck
        hashes[name]=hashlib.sha256(''.join(map(sha,paths)).encode()).hexdigest()
        groups.append(rows)
    if len(set(policies.values()))!=3:raise ValueError('duplicate weights')
    risk=repeated_failures(groups)
    return dict(policies=policies,diagnostics=hashes,bank=fp,high_risk=risk,code=sha(__file__),
                rule='3/3 training-bank falls before 5 s, both starting angles legal, no evaluation replay')
def register(root,out):
    proof=evidence(root)
    assert len(proof['high_risk'])>=3
    if out.exists():assert read(out)==proof
    else:put(out,proof)
    return proof
def draw_order(proof,seed):
    values=proof['high_risk']
    assert len(set(values))==len(values) and min(values)>=0 and max(values)<96
    r=np.random.default_rng(np.random.SeedSequence([seed,932]))
    return list(map(int,r.permutation(values)))
def choose(order,n,lane,lanes):
    # Offset lanes across the two reset streams. Each lane still sees the regular bank.
    if (n+lane)%2:return None
    return order[(n//2*lanes+lane)%len(order)]
if __name__=='__main__':
    if H!='A':raise SystemExit('only the unassisted branch has the three complete cohorts')
    print(register(STAGE/'support/A/landing',STAGE/'manifest/A/focus.json')['high_risk'])
