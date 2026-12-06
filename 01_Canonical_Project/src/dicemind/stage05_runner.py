"""Stage 05 environment QA and SB3 smoke training; no final performance claims."""
from pathlib import Path
import json, platform
import numpy as np
import pandas as pd
import torch, gymnasium, stable_baselines3
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb_check
from .core import load_config
from .advanced import MODES
from .advanced_env import AdvancedDiceEnv
from .advanced_qa import validate
from .deep import make_model

def run(work,out):
    work=Path(work);out=Path(out);torch.set_num_threads(1)
    cfg,boards=load_config(work/'configs/project_config.json')
    qa,pools,records=validate(cfg,boards)
    def check(name,ok):
        qa.append(dict(test=name,passed=bool(ok)))
        if not ok: raise AssertionError(name)
    (out/'dynamic_boards.json').write_text(json.dumps(records,separators=(',',':')))
    rows=[];smoke=[]
    for n,b in boards.items():
        for mode in MODES:
            def factory(): return AdvancedDiceEnv(b,cfg['rewards'],cfg['max_steps_factor']*n,mode,pools[n]['train'] if mode=='dynamic' else None)
            env=factory();gym_check(env,skip_render_check=True);check(f'{n}/{mode} Gymnasium checker',True);sb_check(env,warn=True);check(f'{n}/{mode} SB3 checker',True)
            obs,info=env.reset(seed=7);check(f'{n}/{mode} observation space',env.observation_space.contains(obs))
            rows.append(dict(board=n,mode=mode,obs_size=env.observation_space.shape[0],actions=env.action_space.n,max_steps=cfg['max_steps_factor']*n));env.close()
            for algo in ('DQN','PPO','A2C'):
                env=factory();model=make_model(algo,env,7,cfg['gamma']);model.learn(total_timesteps=1024)
                check(f'{n}/{mode}/{algo} exact smoke budget',model.num_timesteps==1024)
                test=factory();obs,_=test.reset(seed=777);total=0.;moves=0
                while True:
                    action,_=model.predict(obs,deterministic=True);action=int(action)
                    assert test.action_space.contains(action)
                    obs,r,term,trunc,info=test.step(action);assert test.observation_space.contains(obs)
                    total+=r;moves+=1
                    if term or trunc: break
                check(f'{n}/{mode}/{algo} rollout',moves<=cfg['max_steps_factor']*n and (not term or info['success'] or info['loss']) and np.isfinite(total))
                smoke.append(dict(board=n,mode=mode,algorithm=algo,interactions=1024,success=int(info['success']),loss=int(info['loss']),timeout=int(trunc),moves=moves,reward=total))
                model.get_env().close();test.close();del model
                print('SMOKE',n,mode,algo,flush=True)
    pd.DataFrame(rows).to_csv(out/'environment_contracts.csv',index=False)
    pd.DataFrame(smoke).to_csv(out/'smoke_runs.csv',index=False)
    pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False)
    pd.DataFrame(records).groupby(['board','split']).bfs_moves.agg(['count','min','mean','max']).reset_index().to_csv(out/'dynamic_board_summary.csv',index=False)
    summary=dict(PASS=len(qa),FAIL=0,SKIP=0,gate='PASS',boards=len(records),smoke_runs=len(smoke),smoke_interactions=sum(r['interactions'] for r in smoke),official_checks=24,versions=dict(python=platform.python_version(),numpy=np.__version__,gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__,torch=torch.__version__))
    assert len(rows)==12 and len(smoke)==36 and len(records)==1050
    (out/'qa_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
