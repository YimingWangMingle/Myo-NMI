import unittest
from correlation import *
class Test(unittest.TestCase):
    def test_variance(self):
        for span in (2,6):
            x=np.stack([correlated(i,10,span) for i in range(12)])
            self.assertLess(abs(x.var()-1.),.05)
            self.assertLess(abs(np.mean(x[:,1:]*x[:,:-1])-np.exp(-1./span)),.05)
            np.testing.assert_array_equal(x[0],correlated(0,10,span))
            np.testing.assert_array_equal(x[0,0],iid(0,10)[0])
    def test_separation(self):
        self.assertRaises(ValueError,trials,dict(train_only=False))
        self.assertRaises(ValueError,correlated,1,2,0)
        fp=sha(HERE/'exploration.py')
        tasks=generate(list(range(7)),list(range(7,96)))
        x=trials(dict(train_only=True,ranked=False,code=fp,proof=dict(high_risk=list(range(7))),
                 rows=[dict(index=i,scale=k,replicate=j,high_risk=r) for i,k,j,r in tasks]))
        self.assertEqual(len(set(x)),2*len(tasks))
if __name__=='__main__':unittest.main()
