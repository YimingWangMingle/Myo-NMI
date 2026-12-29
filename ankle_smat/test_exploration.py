import unittest
from exploration import *
class Tests(unittest.TestCase):
    def test_pairs(self):
        t=generate(list(range(7)),list(range(7,96)))
        self.assertEqual(len(t),14*TRIALS*4)
        self.assertEqual(len(t),len(set(t)))
        self.assertRaises(ValueError,generate,list(range(7)),list(range(6,50)))
        np.testing.assert_array_equal(draw(2,3),draw(2,3))
        self.assertFalse(np.array_equal(draw(2,3),draw(2,4)))
        rows=[dict(index=i,high_risk=r,scale=k,replicate=j,fall=r,time=1.,clip=0.) for i,k,j,r in t]
        s=summarize(rows)
        self.assertEqual([a['no_fall'] for a in s],[0]*4+[7*TRIALS]*4)
        self.assertRaises(AssertionError,summarize,rows[1:])
    def test_zero_noise(self):
        b=bank('train')
        w=actor_weights(A0/'checkpoints/human.npz')
        e=environment('bare',b)
        r=simulate_start(e,host()[0],w,np.zeros(26),(9,1.,0,True))
        g,_,v,z=simulate('bare',9,seconds=5,starts=b,policy=w,speed_input=.9)
        self.assertEqual(r['fall'],g['fall'])
        self.assertAlmostEqual(r['time'],g['elapsed_s'],places=9)
        self.assertAlmostEqual(r['lateral'],g['lateral_m'],places=9)
if __name__=='__main__':unittest.main()
