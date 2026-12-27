"""C1. Separate the physical capacity curve from the information observed by the policy."""
import numpy as np

NEW=('revised','fixed','swapped','normal')
FATIGUE=('revised','fixed','swapped','oldctx','fatpass','fatnom')
ALL=('passive','normal','fatpass','fatnom','oldctx','fixed','swapped','revised')
SCALE=.05
BASE=53248
STAGE=32768

def draw(rng):
    # Keep exact and normal schedules in the training distribution, vary each
    # hemisphere independently on the remaining episodes. Test is always exact.
    p=rng.random()
    if p<.15:return (0.,0.)
    if p<.48:return (.02,.05)
    if p<.61:return (.05,.02)
    return tuple(rng.uniform(0.,.05,size=2))

def profile(t,seconds,drop):
    # Piecewise-linear contraction of the original 90 s schedule.
    u=np.interp(t*90./seconds,[0.,20.,50.,60.,90.],[0.,0.,1.,1.,.35])
    return tuple(1-u*x for x in drop)

def encode(mode,rho):
    assert mode in NEW
    cue=(1.,1.) if mode=='fixed' else (rho[::-1] if mode=='swapped' else rho)
    return (np.asarray(cue,dtype=np.float64)-1)/SCALE

def observe(w,mode,rho):
    raw=w.device()
    assert raw.shape==(4,)
    return np.concatenate((raw,encode(mode,rho).astype(np.float32)))

def migrate(actor,critic):
    # Old columns multiply (rho - 1) / 0.3. Change units without changing either function.
    import torch as T
    with T.no_grad():
        for net in (actor,critic):
            x=T.randn(100,6);x[:,4:]*=.12
            y=net(x)
            net[0].weight[:,4:]*=SCALE/.3
            x[:,4:]*=.3/SCALE
            T.testing.assert_close(net(x),y,rtol=1e-5,atol=2e-6)

def check(mode,t):
    z=t['exo_in']
    if mode in NEW:
        want=encode(mode,t['capacity'].T).T if mode!='fixed' else np.zeros_like(z[:,4:])
        np.testing.assert_allclose(z[:,4:],want,atol=2e-6,rtol=1e-6)
    if mode=='oldctx':
        np.testing.assert_allclose(1+.3*z[:,4:],t['capacity'],atol=1.e-6)
    if mode in FATIGUE:
        from walker import capacity
        np.testing.assert_allclose(t['capacity'],[capacity(k/50,90) for k in range(len(z))],rtol=0,atol=1e-10)

