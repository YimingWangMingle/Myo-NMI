"""Ablate estimation of full-stride feedback without changing the training or development screens."""
from host_gate import require_worker
require_worker()
import paired_study as base
from paired_study import *
import curve_direction as direction
import contextlib
METHODS=dict(shared=dict(gain=1.85,flexion=2.9,progress=2.),
             flexion=dict(gain=1.85,flexion=5.7,progress=2.),
             coherent=dict(gain=3.7,flexion=2.9,progress=2.),
             measured=dict(gain=1.85,flexion=2.9,progress=5.))
def settings(path,v,j,seed):
    c=base.settings(path,v,0,seed)
    key=list(METHODS)[j%len(METHODS)]
    c.update(band=key,curves=METHODS[key].copy(),bins=list(direction.BOUNDS),method='estimate signed errors throughout the stride on matched complete training walks',
        curve_family=sha('src/curve_study.py'),curve_service=sha('src/curve_run.py'),curve_direction=sha('src/curve_direction.py'))
    return c
def validate(c,*,archived=False):
    base.validate(c,archived=archived)
    assert c['variant']=='share' and c['band'] in METHODS and c['curves']==METHODS[c['band']]
    assert c['bins']==list(direction.BOUNDS)
    for key,name in [('curve_family','curve_study'),('curve_service','curve_run'),('curve_direction','curve_direction')]:
        assert c[key]==sha('src/'+name+'.py')
def nominations(rows):return base.nominations(rows)
@contextlib.contextmanager
def use_curve():
    # Each worker owns exactly one optimizer. Scope the selected inner solver
    # to its single unmodified outer search and restore it even after interruption.
    before=base.inner
    assert before is direction.local.inner
    try:
        base.inner=direction.inner
        yield
    finally:base.inner=before
def optimization(folder,path,c):
    require_worker()
    validate(c);check()
    with use_curve():
        return base.optimization(folder,path,c)
def install_curve():
    prior.optimization=optimization
    prior.install_deep()
