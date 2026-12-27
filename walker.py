"""Simulation-only M4r reconstruction. One private MjModel per worker."""
from pathlib import Path
import ctypes as ct
import os
import sys
import numpy as np
import mujoco as mj

KIT = Path(os.environ['M4R_LITE']).resolve()
sys.path.insert(0, str(KIT / 'tools'))
from hippo_probe import build, HIPPO, strap_eqs, MOTORS
from human import Stage2
from starts import load_ref, init, align_aux
from paired_probe import setup
from pilot import ActiveForceScale, capacity

HZ = 50
DT = 1/HZ
TARGET = .90
STATE = mj.mjtState.mjSTATE_INTEGRATION
_interval = ct.CDLL(str(Path(__file__).with_name('interval.so'))).interval
_interval.argtypes = [ct.c_void_p]*5
_interval.restype = ct.c_int
_full = ct.CDLL(str(Path(__file__).with_name('interval.so'))).interval_full
_full.argtypes = _interval.argtypes
_full.restype = ct.c_int


def forward(weights, obs):
    x = np.asarray(obs, np.float32)
    for w,b in zip(weights[::2], weights[1::2]):
        x = np.tanh(x @ w.T + b)
    return x


def actor(path):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[f'p{i}'] for i in range(6))


class Walker:
    def __init__(self):
        m,d = build()
        setup(m)
        self.m,self.d = m,d
        self.h = Stage2().bind(m)
        self.human = self.h.params
        self.scale = ActiveForceScale(m)
        self.ref = load_ref()
        self.length = len(self.ref['dq_pelvis_tx'])
        self.x,self.y = [m.joint('pelvis_t'+s).qposadr[0] for s in 'xy']
        self.dx = m.joint('pelvis_tx').dofadr[0]
        hinges = [m.joint(HIPPO+s) for s in 'rl']
        self.hp = np.array([j.qposadr[0] for j in hinges])
        self.hv = np.array([j.dofadr[0] for j in hinges])
        self.rom = np.stack([j.range for j in hinges])
        self.motors = np.array([m.actuator(n).id for n in MOTORS])
        straps = {m.body(m.eq_obj2id[i]).name[-1]:i for i in strap_eqs(m)}
        slides = [m.joint('Hippo_L1_hippo_strap_slide_'+s) for s in 'rl']
        self.sp = np.array([j.qposadr[0] for j in slides])
        self.ids = np.array([self.y,straps['r'],straps['l'],*self.motors,
                             *[j.id for j in hinges],*[j.id for j in slides]], np.int32)
        self.out = np.empty(11)
        self.call = (m._address,d._address,self.ids.ctypes.data,self.out.ctypes.data)
        self.nstate = mj.mj_stateSize(m,STATE)
        self.hist = np.zeros(2)
        self.reset_count = 0
        self.target = 1.25

    def save(self):
        state = np.empty(self.nstate)
        mj.mj_getState(self.m,self.d,state,STATE)
        return state

    def reset(self, frame=0, speed=1.25, aligned=False, state=None, history=None):
        self.scale.reset()
        self.hist[:] = 0 if history is None else history
        self.k = 0
        self.reset_count += 1
        if state is None:
            init(self.m,self.d,self.h,self.ref,frame,speed)
            if aligned:
                align_aux(self.m,self.d)
        else:
            mj.mj_resetData(self.m,self.d)
            mj.mj_setState(self.m,self.d,state,STATE)
            mj.mj_forward(self.m,self.d)
        self.t0 = self.d.time
        self.x0 = self.d.qpos[self.x]
        self.path_reset()

    def path_reset(self):
        self.line_y = self.path_prev = self.d.body('pelvis').xpos[1]
        self.path_vy = 0.
        self.path_width = 65
        self.course = [tuple(self.d.body('pelvis').xpos[:2])]

    def obs(self):
        from p0r_conf import dimension
        return dimension(self, self.path_width)

    def device(self, rho=()):
        d = self.d
        return np.array([*d.qpos[self.hp],*(d.qvel[self.hv]/6),
                         *((v-1)/.3 for v in rho)],np.float32)

    def shield(self, a):
        q = self.d.qpos[self.hp]
        u = np.clip(a,-1.,1.)*4.
        reason = int(np.any(abs(a)>1))
        if self.k<HZ:
            u *= self.k/HZ
            reason |= 2
        # Stop outward demand near a hinge limit, while still respecting slew.
        stop = ((q<=self.rom[:,0]+.04)&(u<0))|((q>=self.rom[:,1]-.04)&(u>0))
        if stop.any():
            u[stop] = 0.
            reason |= 4
        if np.max(abs(u-self.hist))>.64:
            reason |= 8
        cmd = np.clip(u,self.hist-.64,self.hist+.64)
        return cmd,reason

    def step(self, raw=None, exo=None, trace=None):
        d = self.d
        if raw is None:
            raw = forward(self.human,self.obs())
        d.ctrl[:26] = .5+.5*np.clip(raw,-1.,1.)
        if exo is not None:
            cmd,self.reason = self.shield(exo)
            self.hist[:] = cmd
        else:
            self.reason = 0
            self.hist[:] = 0
        d.ctrl[self.motors] = self.hist/4.
        if trace is not None and (trace.dtype!=np.float64 or not trace.flags.c_contiguous
                                  or trace.shape not in ((24,42),(24,68))):
            raise ValueError('bad interval buffer')
        step_fn = _full if trace is not None and trace.shape[1]==68 else _interval
        self.n = step_fn(*self.call,None if trace is None else trace.ctypes.data)
        self.k += 1
        y = d.body('pelvis').xpos[1]
        self.path_vy = .96*self.path_vy + .04*(y-self.path_prev)/DT
        self.path_prev = y
        if self.path_width==69:
            self.course.append((float(d.body('pelvis').xpos[0]),float(y)))
            if len(self.course)>51: self.course.pop(0)
        self.elapsed = d.time-self.t0
        self.fall = self.out[0]<.70
        if (not np.isfinite(self.out).all() or abs(self.elapsed-((self.k-1)*24+self.n)/1200)>1.e-7
                or max(abs(self.out[3]),abs(self.out[4]))>4.00001):
            raise ArithmeticError('simulation clock, state or torque violation')
        return self.fall

    def feet(self):
        r,l,rt,lt = self.d.sensordata[self.h.si]
        return (int(r+rt>20),int(l+lt>20))

    def distance(self):
        return self.d.qpos[self.x]-self.x0
