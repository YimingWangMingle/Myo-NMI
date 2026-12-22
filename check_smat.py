"""Run inside the pinned SMAT environment, from its rl_train directory."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from rl_train.utils.data_types import DictionableDataclass
from rl_train.train.train_configs.config_imitation import ImitationTrainSessionConfig
from rl_train.utils.train_log_handler import TrainLogHandler
from rl_train.analyzer.gait_evaluate import ImitationGaitEvaluator
from rl_train.envs.environment_handler import EnvironmentHandler
from rl_train.envs.myoassist_leg_base import MyoAssistLegBase
sys.path.insert(0,str(Path(os.environ['M4R_LITE'])/'tools'))
from human import Stage2


def check(folder):
    cfg = DictionableDataclass.create(ImitationTrainSessionConfig,
        json.loads((folder/'session_config.json').read_text()))
    ev = ImitationGaitEvaluator(TrainLogHandler(str(folder)),cfg)
    ev.load_reference_data()
    ev.initialize_env()
    model = EnvironmentHandler.get_stable_baselines3_model(cfg,ev.env,trained_model_path=str(folder/'model'))
    env = ev.env.unwrapped
    opt = cfg.evaluate_param_list[0]
    env.set_target_velocity_mode_manually(MyoAssistLegBase.VelocityMode[opt['velocity_mode']],0,
        1.25,1.25,1.25,target_velocity_period=opt['target_velocity_period'])
    env._flag_random_ref_index = False
    obs,_ = ev.env.reset()
    m,d = env.sim.model,env.sim.data
    m,d = getattr(m,'ptr',m),getattr(d,'ptr',d)
    h = Stage2().bind(m)
    print('SMAT model',m.opt.timestep,h.mg,m.geom('terrain').pos,env._target_velocity)
    # Compare policy outputs on the same observation, plus single-interval
    # integration from native states. Avoid compounding float32 policy drift.
    stats = []
    for i in range(300):
        x = np.concatenate([obs[a:b] for a,b in [(0,16),(18,36),(38,64),(64,69)]])
        y = h.observe(d,env._target_velocity)
        a,_ = model.predict(obs,deterministic=True)
        u = h.raw_action(x)
        sim = mj.MjData(m)
        flag = mj.mjtState.mjSTATE_INTEGRATION
        s = np.empty(mj.mj_stateSize(m,flag))
        mj.mj_getState(m,d,s,flag)
        mj.mj_setState(m,sim,s,flag)
        obs,_,done,trunc,_ = ev.env.step(a.copy())
        sim.ctrl[:] = d.ctrl
        mj.mj_step(m,sim,nstep=24)
        errors = [np.max(np.abs(x-y)),np.max(abs(u-a[:26])),
                  np.max(abs(d.ctrl[:26]-(.5+.5*a[:26]))),
                  np.max(abs(d.qpos-sim.qpos)),np.max(abs(d.qvel-sim.qvel)),
                  np.max(abs(d.act-sim.act)),abs(d.time-sim.time)]
        stats.append(errors)
        if done or trunc:
            break
    keys = 'obs actor excitation qpos qvel act time'.split()
    result = dict(zip(keys,np.max(stats,axis=0).tolist()))
    result.update(steps=len(stats),seconds=float(d.time),done=bool(done))
    print(json.dumps(result))
    assert max(result[k] for k in keys)<1e-5
    ev.env.close()


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
