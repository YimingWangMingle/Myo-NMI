"""Offline ankle control interface for the locked simulator. No optimizer, episode launch or hardware I/O."""
from common import *
from dataclasses import dataclass
S=P['gates']['strict']
assert P['A2']['inputs']==12 and P['A2']['outputs']==2
CAP=float(S['request_and_force_N'][1])
RANGE=(-1.134,.349)
DT_COMMAND=1./HZ
CHANNELS=(
    ('ankle angle','rad','ankle position at sample','divide by 1.134','[-1.134, 0.349]',0),
    ('ankle angular speed','rad/s','ankle velocity at sample','tanh(v/10)','finite',0),
    ('foot contact load','BW','heel and forefoot sensors divided by system weight','v/(1+v)','nonnegative',0),
    ('contraction','fraction of stroke limit','accepted stroke at sample','identity','[0,1]',0),
    ('line tension','fraction of 100 N','last accepted physics step','identity','[0,1]',1),
    ('previous request','fraction of 100 N','last held command','identity','[0,1]',1))
@dataclass(frozen=True)
class Envelope:
    up: float
    down: float
    def __post_init__(self):
        if not (0<self.up<=CAP and 0<self.down<=CAP):raise ValueError('rate')
def rates(e):
    if e.suit is None:raise ValueError('missing suit')
    if e.nsub!=24 or e.m.opt.timestep!=DT:raise ValueError('different clock')
    if [s.side for s in e.suit.mounts]!=['R','L'] or any(s.cuff_rigid for s in e.suit.mounts):
        raise ValueError('wrong model')
    # A command ramp derived from nominal elastic stiffness and the slower reel.
    # It does not bound force changes caused by moving anchors.
    up=min(s.pull_speed_mm_s*s.kb for s in e.suit.mounts)*DT_COMMAND
    down=min(s.release_speed_mm_s*s.kb for s in e.suit.mounts)*DT_COMMAND
    return Envelope(up,down)
def valid(x):
    eps=S['overlimit_tol']
    return bool(x.shape==(12,) and np.isfinite(x).all() and np.all(x[:2]>=RANGE[0]-eps)
        and np.all(x[:2]<=RANGE[1]+eps) and np.all(x[4:]>=-eps) and np.all(x[6:]<=1+eps))
def normalize(sample):
    x=np.asarray(sample,float)
    if not valid(x):raise ValueError('invalid sample')
    y=x.copy()
    y[:2]/=abs(RANGE[0])
    y[2:4]=np.tanh(x[2:4]/10.)
    f=np.maximum(0.,x[4:6]);y[4:6]=f/(1+f)
    y[6:]=np.clip(y[6:],0.,1.)
    return y.astype(np.float32)
def protect(raw_N,sample,envelope):
    x=np.asarray(sample,float);u=np.asarray(raw_N,dtype=float)
    if x.shape!=(12,) or u.shape!=(2,):raise ValueError('shape')
    prev=x[10:]*CAP
    # A corrupt previous command cannot be trusted for ramp reconstruction.
    corrupt=not np.isfinite(prev).all() or not np.all((prev>=0)&(prev<=CAP))
    fault=bool(corrupt or not valid(x) or not np.isfinite(u).all())
    if corrupt:prev=np.zeros(2)
    aim=np.zeros(2) if fault else np.clip(u,0.,CAP)
    after=np.clip(aim,np.maximum(0.,prev-envelope.down),np.minimum(CAP,prev+envelope.up))
    return dict(raw_N=[float(x) if np.isfinite(x) else None for x in u],command_N=after,
        fault=fault,invalid_history=corrupt,clamp=(u!=aim),slew=(aim!=after),
        affected=np.full(2,fault)|(u!=aim)|(aim!=after),request_at_cap=(after==CAP),
        measured_at_cap=x[8:10]>=1.-S['overlimit_tol'])
def frozen_inputs():
    """A development decision alone can never enable an assistance experiment."""
    decision=read(ROOT/'A1/decision.json')
    if not decision.get('eligible_for_release_audit'):raise RuntimeError('A1 not eligible')
    cert=read(ROOT/'A1.receipt.json')
    protocol=sha(HERE/'protocol.yaml')
    if not all(cert.get(x) is True for x in ('local_verified','remote_verified','development_pass','frozen_verified')):
        raise RuntimeError('A1 incomplete')
    if cert['protocol']!=protocol or decision['protocol']!=protocol or cert['decision']!=sha(ROOT/'A1/decision.json'):
        raise ValueError('outdated release')
    if not decision['paired_budget'] or not decision['identical_starts']:raise ValueError('unmatched')
    out={}
    for key,mode in [('bare','bare'),('sequential_passive','passive')]:
        item=decision['best'][key]
        if item['host']!='A' or item['mode']!=mode or not item['development_pass'] or item['hard'] or item['strict']<P['gates']['development'][0]:
            raise RuntimeError('human gate')
        label=item['job']
        base=ROOT/'A1/checkpoints/A'/label
        gate=ROOT/'A1/evaluation/A'/label/'gate.json'
        if sha(gate)!=item['gate_digest'] or sha(base/'latest.npz')!=item['weights'] or sha(base/'latest.pt')!=item['checkpoint']:
            raise ValueError('human changed')
        if cert['frozen'][key]['weights']!=item['weights'] or cert['frozen'][key]['normalization']!=P['environment']['normalizer']:
            raise ValueError('normalizer or weights changed')
        out[mode]=base/'latest.npz'
    return out
