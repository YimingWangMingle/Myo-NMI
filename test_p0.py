"""P0 physical checks and paired sign-reversal diagnostic on development data."""
import p0 as p
from p0 import *
import unittest


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.init()

    def test_alignment(self):
        ws=[]
        for name in MODES[:4]:
            w,pi,z=start('dev',1,name,1.25,D/'models/human.npz',devices(D/'models').get(name))
            if name!='bare':
                ws.append(w.save())
            if pi:
                x=w.device((.98,.95) if name=='context' else ())
                assert len(x)==pi[0].shape[1]
                if name=='context':
                    np.testing.assert_allclose(x[4:],[-.02/.3,-.05/.3])
                    np.testing.assert_array_equal(w.device((1,1))[4:],0)
            else:
                w.step()
                self.assertEqual(np.max(abs(w.out[3:5])),0.)
            np.testing.assert_array_equal(w.scale.ratios(),1.)
        for s in ws: np.testing.assert_array_equal(s,ws[0])

    def test_termination(self):
        w=p.dressed
        w.reset()
        w.d.qpos[w.y]=.68
        mj.mj_forward(w.m,w.d)
        self.assertTrue(w.step())
        self.assertLess(w.n,24)

    def test_original(self):
        r=json.loads((RUN/'pre/reference_copy/evaluation/replay.json').read_text())
        assert r['intervals']==4500 and not max(r['max_abs_error'].values())
        z=np.load(D/'evaluation/trace.npz')
        I=z['physics'][:,14].sum()/1200
        self.assertAlmostEqual(costs(I,90,r['distance_m'])['per_m'],11.40974899,6)
        self.assertIsNone(costs(0,1,0)['per_m'])


def transfer():
    init()
    rows=[]
    for i in range(6):
        for axis in [0,1]:
            for sign in [0,1,-1]:
                w,_,_=start('dev',i,'passive',1.25,D/'models/human.npz',None)
                for k in range(65):
                    a=np.zeros(2)
                    if 50<=k<60: a[axis]=sign*.125
                    if w.step(exo=a): break
                    if k>=49:
                        f=np.array(loads(w,True)).reshape(2,8)
                        rows.append([i,axis,sign,k,*w.out[3:5],*f.ravel()])
    keys=['index','axis','sign','k','motor_R','motor_L']+[s+'_'+x for s in 'RL' for x in
            ('Fx','Fy','Fz','projected','other_constraints','rx','ry','rz')]
    with (RUN/'pre/transfer.csv').open('w') as f:
        csv.writer(f).writerows([keys]+rows)
    arr=np.array(rows)
    for i in range(2):
        mask=(arr[:,1]==i)&(arr[:,3]==50)
        dp=arr[mask&(arr[:,2]==1)]-arr[mask&(arr[:,2]==-1)]
        print('device, delta motor, strap contribution R/L',i,dp[:,4+i].mean(),dp[:,[9,17]].mean(0))
        assert len(dp)==6 and np.allclose(dp[:,4+i],1.0)


if __name__=='__main__':
    if HOST=='B': transfer()
    unittest.main()

