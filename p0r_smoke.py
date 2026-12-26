"""Use the first equal-budget screen for the restart test, without discarding steps."""
from p0r_trial import *
def main():
    assert get(r/'regression.ok')['code']==version()
    c=fixed(host)
    p=materialize(c)
    assert materialize(c)==p
    if not screens(p):
        dump(p/'PRUNE','checkpoint boundary for startup test',True)
        code=launch(p).wait()
        if code:raise RuntimeError('training failed, inspect '+p.name)
    score=best_quick(p)
    assert score['step']==c['base_step']+16384 and len(score['dev'])==6
    import torch as T
    ck=T.load(p/'latest.pt',weights_only=True,map_location='cpu')
    assert ck['step']==score['step'] and ck['pi_opt']['param_groups'][0]['lr']==c['lr']
    assert ck['actor']['0.weight'].shape[1]==ck['critic']['0.weight'].shape[1]==c['width']
    dump(p/'recovery.json',dict(at=iso(),step=score['step'],checkpoint=sha(p/'latest.pt')))
    (p/'PRUNE').unlink(missing_ok=True)
    if len(screens(p))<4:
        rc=launch(p).wait()
        assert rc==0,rc
    assert len(screens(p))==4
    lead=best_quick(p)
    stem=p/f"{lead['step']:08d}.npz"
    rows=evaluate(r/'eval'/('wide-'+p.name),'wide',['passive'],stem,{})
    if host=='A':
        original=evaluate(r/'eval/wide-base','wide',['passive'],models/'human.npz',{})
        dump(r/'outbox/base.json',summarize(original))
    result=dict(id=p.name,host=host,checkpoint=str(stem),step=lead['step'],config=c,summary=summarize(rows),screen=lead['screen'],
        scores=[a['screen'] for a in screens(p)],at=iso())
    dump(p/'result.json',result)
    dump(r/'outbox'/('control-'+host+'.json'),result)
    print(result['summary'])
if __name__=='__main__':main()

