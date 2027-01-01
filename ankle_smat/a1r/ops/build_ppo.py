import sys as _a1sys
from pathlib import Path as _A1Path
_a1sys.path.insert(0,str(_A1Path(__file__).resolve().parents[1]/"src"))
from host_gate import require_worker
require_worker()
from pathlib import Path as F
s=F('runtime/ppo_original.py').read_text()
s='''"""Original eight-lane PPO, A1-R inputs, restricted to the human networks."""
from basis import *
from tasks import check, Meter, WORK, OUT, LOG, write_log
from concurrent.futures import ProcessPoolExecutor
from adapt import init_lane,reset_lane,shaping,integrate,NAMES
import random,copy,multiprocessing as mp
from collections import deque
W=LOCKED['ppo']
assert all(W[k]==v for k,v in P['ppo'].items())
'''+s[s.index('BATCH='):s.index('MODS=')]+'''TERMS.append('natural')
def signature():
    return {k:sha(ROOT/'src'/k) for k in ('basis.py','adapt.py','ppo.py','replay.py')}
'''+s[s.index('def torchlib'):s.index('def train(c,')]
s=s.replace("P['environment']", "LOCKED['environment']").replace("self.h,self.an=host()","self.an,self.h,_=load()").replace("self.e=environment(mode,self.b)","self.e=make(mode,'train')")
s=s.replace('self.e.reset(0)','self.e.reset(0);init_lane(self)')
s=s.replace("i=int(self.rng.integers(len(self.b['state'])))","i=int(self.rng.choice(c['legal']))\n        if c['recover'] and c['difficult'] and self.rng.random()<c['mix']:i=int(self.rng.choice(c['difficult']))")
s=s.replace('self.start_x=e.x0','self.start_x=e.x0;reset_lane(self)').replace("'anchor','start_x'","'anchor','start_x','memory'")
s=s.replace('        return terms',"""        extra=shaping(self) if c['natural'] else 0.
        return np.append(terms,extra)""").replace('e.step(a[t],zero)','integrate(self,a[t],zero)')
s=s[:s.index("            if init==A0/")]+"""            self.popt.load_state_dict(ck['pi_opt']);self.vopt.load_state_dict(ck['vf_opt'])
            for group in self.popt.param_groups:group['lr']=c['lr_h']
            for group in self.vopt.param_groups:group['lr']=c['lr_value']
            for a,b in zip(weights(init.with_suffix('.npz')),pack(self.pi),strict=True):np.testing.assert_array_equal(a,b)
        self.teacher=None
"""+s[s.index('        self.pool=ProcessPoolExecutor'):]
s=s.replace('h,_=host();','_,h,_=load();').replace('actor_weights(self.path','weights(self.path')
s=s.replace("if kl>W['kl']", "if kl>c['kl_stop']")
s=s.replace('                self.popt.zero_grad(set_to_none=True);loss.backward()',"""                if self.teacher is not None:
                    tx,ta,importance=self.teacher
                    select=self.rng.integers(0,len(tx),size=128)
                    loss=loss+c['aux']*((self.pi(tx[select])-ta[select]).square().mean(1)*importance[select]).mean()
                self.popt.zero_grad(set_to_none=True);loss.backward()""")
s=s.replace('if self.base>8150000:level=2','if self.base>8150000:level=2\n        check()')
s=s.replace("normalization='identity", "input_lock=sha('inputs.lock.json'),stage=self.c['stage'],fixed=timing_model(make(self.c['mode'],'train')),normalization='identity")
s=s.replace('self.logs.append(metrics);return metrics',"""metrics['train_ends']=ended
        metrics['reset_indices']=[int(r[-1]['local']['i']) for r in collected]
        self.logs.append(metrics);return metrics""")
F('src/ppo.py').write_text(s.rstrip()+'\n')
