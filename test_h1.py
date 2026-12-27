import os,sys,unittest,numpy as np,tempfile
from pathlib import Path
import h1run as run
from h1policy import qualifies,select,next_action,revise,measure
from h1roll import Training,initial,R,H,S,N,get,dump,path,sha,actor,resources
from h1ppo import PPO,load_local
from h1prep import check
from walker import forward
class Contract(unittest.TestCase):
    def test_decision(self):
        row=measure(get(R/'baseline/summary.json'))
        self.assertEqual((row['passed'],row['falls'],row['bad']),(11,13,0))
        a=dict(row,passed=21,completed=22);b=dict(a,passed=22)
        self.assertFalse(qualifies(a));self.assertTrue(qualifies(b));self.assertFalse(qualifies(dict(b,bad=1)))
        qa=dict(score=b,host='A');qb=dict(score=b,host='B')
        self.assertEqual(next_action(qa,None),'waiting')
        self.assertEqual(next_action(qb,qa),'receive');self.assertEqual(next_action(qa,qb),'waiting')
        self.assertEqual(next_action(qa,qb,stop=True),'stop')
        self.assertEqual(next_action(qb,qa,pending=True),'verify')
        self.assertEqual(select([qa,dict(qb,score=dict(b,passed=23))])['host'],'B')
        self.assertEqual(next_action(dict(host='A',score=a),None),'train')
        cfg=initial('B')
        import p0r_auto
        h=[dict(score=row,sha='test',best=dict(score=row),optimization=dict(pi_batches=42,kl=.002,saturation=0.),
                config_hash=p0r_auto.fingerprint(cfg)) for _ in range(8)]
        cfg2,why=revise(h,cfg,'B',None,[])
        self.assertEqual(sum(cfg2[k]!=cfg[k] for k in cfg),1)
        self.assertEqual(cfg2['recovery'],.2)
    def test_unsafe_windows(self):
        import p0r_auto
        safe=measure(get(R/'baseline/summary.json'))
        cfg=initial('A')
        history=[dict(config_hash=p0r_auto.fingerprint(cfg),score=dict(safe,bad=2,passed=19-i),sha='unit',
            best=dict(score=safe),optimization=dict(pi_batches=6,kl=.017,saturation=.13)) for i in range(8)]
        better=dict(safe,passed=20)
        history[0]['score']=dict(better,bad=2)
        other=dict(added=524288,window_best=dict(score=safe))
        revised,event=revise(history,cfg,'A',other,[])
        self.assertEqual([k for k in revised if revised[k]!=cfg.get(k)],['gap_gain'])
        self.assertEqual(event['unsafe_last8'],8)
        self.assertFalse(qualifies(history[-1]['score']))
        for j,q in enumerate(history):
            q['score']['survived60']=15+j
        revised,event=revise(history,cfg,'A',other,[])
        self.assertTrue(event['raw_trend'])
        self.assertFalse(event['trend'])
        for q in history[-4:]:q['score']['bad']=1
        self.assertEqual(revise(history,cfg,'A',other,[])[0],cfg)
    def test_history(self):
        t=Training(initial('B'),0);w=t.w
        self.assertEqual(len(w.obs()),69)
        self.assertEqual(tuple(w.obs()[-2:]),(0.,0.))
        q=actor(S/'human.npz')
        for k in range(50):
            if w.step(raw=forward(q,w.obs()[:66])):break
            if k<49:self.assertFalse(w.obs()[-1])
        self.assertEqual(len(w.course),51)
        x0,y0=w.course[0];x,y=w.course[-1]
        self.assertAlmostEqual(float(w.obs()[-2]),np.arctan2(y-y0,max(x-x0,.45)),6)
        self.assertEqual(w.obs()[-1],1.)
        t.prev_y=w.path_prev;t.travel=w.course.copy()
        sp=t.physical()
        def go():
            res=[]
            for _ in range(12):
                done=w.step(raw=forward(q,w.obs()[:66]))
                res.append(np.r_[w.save(),w.obs(),w.out,w.hist])
                if done:break
            return res
        a=go();t.reinstate(sp,False);np.testing.assert_array_equal(a,go())
        self.assertEqual(w.line_y,t.line_y)
        for i in (1.,-1.):
            w.course=[(0.,0.)]*50+[(.9,i*.1)]
            self.assertEqual(np.sign(w.obs()[-2]),i)
    def test_startup(self):
        from h1roll import startup_cost
        row=next(r for r in get(R/'baseline/summary.json') if r['completed'])
        with np.load(R/'baseline'/('passive-%02d'%row['index'])/'trace.npz') as z:
            g=z['interval'][:,1:3].max(axis=1)
        prev=charge=0.
        for k,gap in enumerate(g,1):
            self.assertEqual(startup_cost(prev,gap,k,0.),0.)
            charge+=startup_cost(prev,gap,k,1.5)
            prev=max(gap,prev)
        f=lambda x:min(2.,(max(x-35.,0.)/15.)**2)
        self.assertAlmostEqual(charge,1.5*(f(max(g[:100]))-f(g[0])))
    def test_pace(self):
        from h1roll import speed_adjustment,DT
        row=next(r for r in get(R/'baseline/summary.json') if r['completed'])
        with np.load(R/'baseline'/('passive-%02d'%row['index'])/'trace.npz') as z:
            xy=z['pose'][:51,:2];vx=float(np.diff(xy[:,0])[-1]/DT)
        c=dict(initial(),speed_reward=4.)
        self.assertEqual(speed_adjustment(c,xy,vx),0.)
        c['pace_mix']=.7
        self.assertEqual(speed_adjustment(c,xy[:-1],vx),0.)
        q=np.exp(-5*(vx-.9)**2)
        vbar=np.mean(np.diff(xy[:,0])/DT)
        expected=4.*DT*(.3*q+.7*np.exp(-5*(vbar-.9)**2))
        self.assertAlmostEqual(4.*DT*q+speed_adjustment(c,xy,vx),expected)
    def test_training_sources(self):
        from h1roll import startup_distribution
        t=Training(initial(),0)
        bank=t.bank['source']
        p=startup_distribution(bank,t.ids,t.support,[])
        np.testing.assert_allclose(p,1./96.)
        actual=get(R/'smoke/8/proof.json')['post']['episode_rows']
        history=[(int(e[5]),int(e[2] and e[0]<20.),float(e[11])) for e in actual if not e[9]]
        p=startup_distribution(bank,t.ids,t.support,history)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertTrue(np.all(p>=.2/96.))
        with self.assertRaises(KeyError):
            startup_distribution(bank,t.ids,t.support,[(-1,1,52.)])
    def test_weighted_smoke(self):
        model=PPO(initial(),8,R/'smoke/8/second.pt')
        try:
            model.c.update(startup_weight=4.,long=.12,startup_mix=.45)
            rec=model.update()
            self.assertEqual(rec['startup_weight'],4.)
            self.assertGreater(rec['actor_updates'],0)
            self.assertEqual(rec['added'],12288)
            self.assertGreaterEqual(rec['startup_steps'],0)
            self.assertTrue(np.isfinite(rec['value_loss']))
        finally:model.close()
    def test_review(self):
        # Real cached rows and real PPO cost vectors must serialize after a stall.
        rows=get(R/'baseline/summary.json')
        q=dict(added=0,score=measure(rows),optimization={})
        u=get(R/'smoke/8/proof.json')['post']
        with tempfile.TemporaryDirectory(dir=R/'smoke') as d:
            from unittest.mock import patch
            with patch.object(run,'R',Path(d)):
                run.diagnose(rows,[q],[u])
                z=get(Path(d)/'review.json')
                self.assertEqual(z['rolling_term_mean'],u['terms'])
                self.assertEqual(sum(r['n'] for r in z['phase']),24)
    def test_stop(self):
        with tempfile.TemporaryDirectory(dir=R/'smoke') as folder:
            tmp=Path(folder);old=(run.R,run.CP)
            session=run.Session()
            session.m=PPO(initial(),8,R/'smoke/8/second.pt')
            try:
                run.R=tmp;run.CP=tmp/'checkpoints'
                session.added=session.m.added;session.state=tmp/'status.json'
                (tmp/'inputs.json').symlink_to(R/'inputs.json')
                (tmp/'STOP').touch()
                self.assertEqual(run.requested(tmp),'stopped')
                self.assertTrue(session.stop(run.requested(tmp)))
                self.assertIsNone(session.m)
                self.assertEqual(load_local(run.current())['added'],8192)
            finally:
                if session.m:session.m.close()
                run.R,run.CP=old
    def test_offline_and_render(self):
        self.assertFalse(os.getenv('P0R_ACTIVE'))
        self.assertFalse((R/'starts/test.npz').exists())
        self.assertEqual(len(list((R/'previews').glob('*/video_manifest.json')))>0,True)
        self.assertEqual(get(R/'throughput.json')['workers'],max((6,8),key=lambda i:get(R/'throughput.json')['timing'][str(i)]))
if __name__=='__main__':
    check()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    res=unittest.TextTestRunner(verbosity=1).run(suite)
    if not res.wasSuccessful():sys.exit(1)
    dump(R/'preflight.ok',dict(inputs=sha(R/'inputs.json'),tests=res.testsRun,host=H))
