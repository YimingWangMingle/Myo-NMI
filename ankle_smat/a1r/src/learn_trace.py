"""Measure losses, correction coverage and unassisted continuation across each training checkpoint."""
from host_gate import require_worker
require_worker()
from refresh_fit import *
def stages(name):
    root=Path('servers/A/output');case=root/'candidates'/name
    v=read('queue/stride.json');c=read(case/'config.json')
    assert c['mode']=='bare' and c['change'].startswith('renew_') and c['stage']=='R1_recovery'
    lib=root/c['fresh']['library'];q=read(lib/'summary.json')
    assert sha(lib/'summary.json')==c['fresh']['summary'] and q['meta']['parent']==c['fresh']['origin']
    if not c['recover']:return []
    origin=next(r['candidate'] for p in (root/'registry').glob('*.json') if (r:=read(p))['sha']==q['meta']['parent'])
    files=[('parent',root/'candidates'/origin/'latest.npz')]+([('projected',case/'projected.npz')] if c['fresh']['projection'] else [])+[('imitation',case/'bc.npz'),('PPO',case/'latest.npz')]
    assert sha(files[0][1])==q['meta']['parent'] and sha(files[-1][1])==read(case/'trained.json')['model']
    x,y,mask,seen=fresh_samples(lib,'bare')
    data=[];keep=[i for i in v['normal'] if i not in q['meta']['controls']][:12]
    for label,p in files:
        w=weights(p);pred=np.tanh(np.tanh(np.tanh(x@w[0].T+w[1])@w[2].T+w[3])@w[4].T+w[5])
        mse=np.mean((pred-y)**2,axis=1)
        data.append(dict(label=label,path=str(p),model=sha(p),teacher=int(mask.sum()),retained=int((~mask).sum()),fit=float(mse[mask].mean()),control=float(mse[~mask].mean()),hold=keep))
    return data
def run(names):
    assert require_worker() in ('A','B')
    v=read('queue/stride.json');hard=v['hard']
    root=Path('logs/train-transfer');root.mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for tag in names:
            if (root/(tag+'.json')).exists():continue
            probe=stages(tag);work=0
            for q in probe:
                indices=hard+q['hold'];p=Path(q['path'])
                identifier=arr(np.asarray(indices))[:12]
                memo=root/(q['model']+'-'+identifier+'.json')
                if memo.exists():
                    d=read(memo)
                    assert d['policy']==q['model'] and d['ids']==indices and d['source']==sha('src/recovery_replay.py')
                else:
                    jobs=[(i,p,EMPTY,500,None) for i in indices]
                    records=list(pool.map(replay,jobs))
                    work+=sum(r['steps'] for r in records)
                    d=dict(policy=q['model'],ids=indices,rows=records,source=sha('src/recovery_replay.py'))
                    put(memo,d)
                q.update(file=memo.name,archive=sha(memo),cards=card(d['rows'],hard))
            put(root/(tag+'.json'),dict(host=H,candidate=tag,split='train',mode='bare',ppo=False,checkpoints=probe,physical=work,code=sha('src/learn_trace.py')))
            print(tag,[(q['label'],q['cards']['difficult'],q['cards']['good'],q['cards']['violations'],round(q['fit'],6),round(q['control'],6)) for q in probe],flush=True)
if __name__=='__main__':run(sys.argv[1:])
