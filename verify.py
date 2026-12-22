"""Independent closed-loop replay from the archived moving start and actor files."""
from pathlib import Path
import argparse
import json
import numpy as np
from evaluate import digest
from walker import Walker, actor, forward, capacity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('delivery',type=Path)
    opt = p.parse_args()
    base = opt.delivery
    source = base/'evaluation'
    m = json.loads((source/'metrics.json').read_text())
    assert m['pass'] and m['n_intervals']==4500
    assert m['trace_sha256']==digest(source/'trace.npz')
    assert m['csv_sha256']==digest(source/'rollout.csv')
    w = Walker()
    for key,path in [('human','models/human.npz'),('exo','models/context.npz'),('bank','starts/dev.npz')]:
        assert digest(base/path)==m['source'][key]
    w.human = actor(base/'models/human.npz')
    exo = actor(base/'models/context.npz')
    i = m['source']['index']
    with np.load(base/'starts/dev.npz',allow_pickle=False) as z:
        w.target = float(z['input_speed'])
        w.reset(state=z['state'][i],history=z['history'][i])
    with np.load(source/'trace.npz',allow_pickle=False) as z:
        states,sub,commands,obs,raw = (z[s] for s in ('state','physics','ctrl','exo_in','exo_out'))
    assert len(states)==4501 and len(sub)==108000 and len(commands)==4500
    np.testing.assert_array_equal(w.save(),states[0])
    physics = np.empty((24,42))
    maxerr = np.zeros(5)
    for k in range(4500):
        rho = capacity(k/50,90)
        w.scale.set(rho)
        x = w.device(rho)
        a = forward(exo,x)
        if w.step(exo=a,trace=physics):
            raise RuntimeError(f'replay fell at {w.elapsed:.6f} s')
        errs = [np.max(abs(x-obs[k])), np.max(abs(a-raw[k])), np.max(abs(commands[k]-w.d.ctrl)),
                np.max(abs(w.save()-states[k+1])), np.max(abs(physics-sub[k*24:(k+1)*24]))]
        maxerr = np.maximum(maxerr,errs)
        if not np.all(maxerr<1e-7):
            raise ArithmeticError(f'replay mismatch at {k}: {maxerr}')
    report = dict(max_abs_error=dict(zip(['exo_in','exo_out','ctrl','state','substep'],maxerr.tolist())),
                  reset_count=w.reset_count,intervals=w.k,seconds=w.elapsed,distance_m=w.distance())
    (source/'replay.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
