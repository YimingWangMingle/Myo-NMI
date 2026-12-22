"""Record one unbroken closed-loop trajectory. Never reset after a fall."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from walker import Walker, actor, forward, capacity, HZ, TARGET
from pilot import COLUMNS, audit


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def simulate(opt):
    out = opt.out
    sig = dict(human=digest(opt.human),exo=digest(opt.exo),bank=digest(opt.bank),
               index=opt.index,horizon=opt.seconds)
    results = out/'metrics.json'
    if results.exists():
        previous = json.loads(results.read_text())
        if previous['source']!=sig:
            raise ValueError('destination belongs to a different evaluation')
        return previous
    out.mkdir(parents=True,exist_ok=False)
    w = Walker()
    w.human = actor(opt.human)
    policy = actor(opt.exo)
    assert policy[0].shape[1]==6 and policy[-1].shape==(2,)
    with np.load(opt.bank,allow_pickle=False) as z:
        assert z['human_sha']==sig['human']
        i = opt.index
        w.target = float(z['input_speed'])
        w.reset(state=z['state'][i],history=z['history'][i])
        np.testing.assert_allclose(w.obs(),z['obs'][i],rtol=1e-6,atol=1.e-6)
        split = str(z['split'][i])
        assert split in ('dev','heldout')
        origin = dict(split=split,frame=int(z['source'][i]),tick=int(z['tick'][i]),
                      phase=float(z['fraction'][i]),input_speed=w.target)
    ep = f'{split}-{i}-{opt.seconds}'
    n = HZ*opt.seconds
    trajectory = np.empty((n+1,w.nstate))
    sub = np.zeros((n,24,42))
    actuators = np.empty((n,28))
    info = np.empty((n,11))
    shield = np.empty(n,np.uint8)
    human_in,human_out = np.empty((n,65),np.float32),np.empty((n,26),np.float32)
    actor_in,raw = np.empty((n,6),np.float32),np.empty((n,2),np.float32)
    rows = []
    trajectory[0] = w.save()
    with (out/'rollout.csv').open('x',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=COLUMNS)
        writer.writeheader()
        for k in range(n):
            t = w.d.time-w.t0
            x0 = w.d.qpos[w.x]
            rho = capacity(k/HZ,90 if opt.seconds==90 else 30)
            w.scale.set(rho)
            actual = np.array(w.scale.ratios())
            np.testing.assert_allclose(actual[:,0],actual[:,1],atol=1e-10)
            actor_in[k] = w.device(rho)
            observed = 1+.3*actor_in[k,4:].astype(float)
            raw[k] = forward(policy,actor_in[k])
            human_in[k] = w.obs()
            human_out[k] = forward(w.human,human_in[k])
            fall = w.step(raw=human_out[k],exo=raw[k],trace=sub[k])
            trajectory[k+1] = w.save()
            actuators[k] = w.d.ctrl
            info[k] = w.out
            shield[k] = w.reason
            row = dict(zip(COLUMNS,(k,t,w.elapsed,ep,w.reset_count,w.n,int(fall),
                x0,w.d.qpos[w.x],*actual[:,0],*observed,*w.hist,*w.out[3:5],
                max(w.out[1:3]),*w.feet(),w.out[8]),strict=True))
            writer.writerow(row)
            rows.append(row)
            if fall:
                break
    count = len(rows)
    ns = (count-1)*24+w.n
    trace = sub[:count].reshape(-1,42)[:ns]
    np.testing.assert_allclose(trace[:,0]-w.t0,np.arange(ns)/1200,atol=1e-7,rtol=0)
    reasons = shield[:count]
    np.savez_compressed(out/'trace.npz',state=trajectory[:count+1],physics=trace,
        ctrl=actuators[:count],human_in=human_in[:count],human_out=human_out[:count],
        exo_in=actor_in[:count],exo_out=raw[:count],interval=info[:count],protection=reasons)
    v = info[:count]
    feet = np.array([(r['foot_r'],r['foot_l']) for r in rows])
    contact = np.where(np.diff(feet,axis=0)>0)[1]
    alternations = int(np.count_nonzero(np.diff(contact)))
    speed = float(w.distance()/w.elapsed)
    if opt.seconds in (30,90):
        report = audit(rows,seconds=opt.seconds)
    else:
        report = dict(seconds=w.elapsed,speed_m_s=speed,distance_m=w.distance(),
                      n_intervals=count,max_motor_Nm=float(abs(v[:,3:5]).max()),
                      max_gap_mm=float(v[:,1:3].max()))
    report.update(source=sig,origin=origin,fall=bool(w.fall),reset_count=w.reset_count,
        completed=bool(not w.fall and ns==24*n),physics_steps=ns,
        min_pelvis_m=float(v[:,0].min()),max_hinge_excess_rad=float(v[:,5].max()),
        max_abs_slide_m_RL=v[:,6:8].max(0).tolist(),
        peak_gap_mm_RL=v[:,1:3].max(0).tolist(),gap_exceed_s=float(np.sum(trace[:,2:4].max(1)>50)/1200),
        mean_activation_sq_sum=float(trace[:,14].mean()),
        motor_positive_J=float(v[:,9].sum()),motor_negative_J=float(v[:,10].sum()),
        rms_motor_Nm_RL=np.sqrt((trace[:,4:6]**2).mean(0)).tolist(),
        min_capacity_LR=np.min([[r['rho_l'],r['rho_r']] for r in rows],0).tolist(),
        alternate_contacts=alternations,foot_strikes_RL=np.bincount(contact,minlength=2).tolist(),
        interventions={name:int(np.count_nonzero(reasons&mask))
                       for name,mask in [('clip',1),('ramp',2),('limit',4),('slew',8)]},
        trace_sha256=digest(out/'trace.npz'),csv_sha256=digest(out/'rollout.csv'))
    report['pass'] = bool(report['completed'] and report.get('csv_screen_pass',True)
        and .81<=speed<=.99 and report['max_gap_mm']<=50 and report['max_hinge_excess_rad']==0.
        and alternations>=4 and report['max_motor_Nm']>1e-5
        and report['max_motor_Nm']<=4.00001 and w.reset_count==1)
    results.write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('human',type=Path)
    p.add_argument('exo',type=Path)
    p.add_argument('bank',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--seconds',type=int,choices=[5,30,90],required=True)
    result = simulate(p.parse_args())
    print({k:result[k] for k in ('seconds','speed_m_s','max_gap_mm','max_motor_Nm','fall','pass')})
    if not result['pass']:
        raise SystemExit(2)

if __name__=='__main__':
    main()
