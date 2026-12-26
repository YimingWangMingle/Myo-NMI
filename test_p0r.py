from p0r_trial import *
import unittest
import test_contract,test_p0,test_report
import torch as T
def main():
    gate(30,True)
    evidence=r/'pre/reference_copy/evaluation/replay.json'
    evidence.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(Path(os.environ['PREV'])/'pre/reference_copy/evaluation/replay.json',evidence)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in [test_contract,test_p0,test_report])
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    sets=[]
    for k in ('train','dev','heldout','wide','blind'):
        with np.load(starts(k)) as a:
            z=set(map(int,a['source']))
            assert not any(z&b for b in sets)
            if k!='train':assert len(z)==len(a['source'])
            if k in ('wide','blind'):assert sha(starts(k))==get(starts(k).with_suffix('.json'))['digest']
            sets.append(z)
    print('source disjoint',list(map(len,sets)))
    p0.init()
    w,_,_=p0.start('dev',0,'passive',1.25,models/'human.npz',None)
    raw=w.obs();w.path_width=66;assert len(w.obs())==66 and w.obs()[-1]==0.
    weights=list(w.human)
    weights[0]=np.pad(weights[0],((0,0),(0,1)))
    err=np.max(np.abs(p0.forward(w.human,raw)-p0.forward(weights,w.obs())))
    assert err<1e-5
    line=w.line_y
    for i in range(3):
        for j in range(200):
            assert not w.step(raw=p0.forward(weights,w.obs()))
            assert w.line_y==line
        assert abs(w.obs()[65]-np.tanh(w.d.body('pelvis').xpos[1]-line))<1.e-6
    pos=w.d.body('pelvis').xpos.copy()
    p0.mj.mj_forward(w.m,w.d)
    np.testing.assert_allclose(pos,w.d.body('pelvis').xpos,atol=1e-10)
    print('right boundary, action delta',err)
    old=get(Path(os.environ['PREV'])/('show/passive-00/metrics.json' if host=='A' else 'show/context-00/metrics.json'))
    mode=old['mode']
    row=evaluate(r/'eval/legacy','dev',[mode],models/'human.npz',p0.devices(models),indices=[0])[0]
    for k in ('dy','speed','seconds','gap','integral','passed'):assert old[k]==row[k],(k,old[k],row[k])
    assert get(r/'stages/02-diag.done')['rc']==0
    dump(r/'regression.ok',dict(at=iso(),code=version(),delta=err))
if __name__=='__main__':main()

