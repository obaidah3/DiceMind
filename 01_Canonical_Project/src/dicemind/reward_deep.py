"""Deep reward experiment, identical Stage 04 SB3 DQN settings."""
import time
import numpy as np
import gymnasium as gym
from .deep import HP, CLASSES, TrainingLog, Checkpoints, make_model, evaluate_model, policy_actions, convergence
from .reward import RewardAdapter

class RewardWrapper(gym.Wrapper):
    def __init__(self,env,n,gamma,scheme):
        super().__init__(env);self.adapter=RewardAdapter(env,n,gamma,scheme)
    def reset(self,**kwargs):return self.adapter.reset(**kwargs)
    def step(self,a):return self.adapter.step(a)

def train_dqn(factory,eval_factory,n,algo,seed,budget,interval,gamma,oracle,eval_seed,model_path=None):
    unit=HP[algo].get('n_steps',HP[algo].get('train_freq'))
    assert budget%unit==0 and interval%unit==0 and budget%interval==0
    log=TrainingLog(factory(),gamma); model=make_model(algo,log,seed,gamma)
    cb=Checkpoints(eval_factory,n,gamma,eval_seed,interval,log)
    start=time.perf_counter(); model.learn(total_timesteps=budget,callback=cb,log_interval=None); cb.record(model.num_timesteps)
    wall=time.perf_counter()-start-cb.eval_seconds
    final=evaluate_model(model,eval_factory,n,gamma,eval_seed+1,True); path=final.pop('trace'); conv=convergence(cb.rows,oracle)
    partial=budget-sum(e['moves'] for e in log.episodes)
    assert model.num_timesteps==log.t==budget and partial==log.m
    final.update(interactions=budget,completed_episodes=len(log.episodes),partial_episode_moves=partial,training_seconds=wall,converged=int(conv is not None),convergence_interactions=conv['interactions'] if conv else None,convergence_episodes=conv['completed_episodes'] if conv else None,return_gap=oracle-final['discounted_return'])
    actions=policy_actions(model,n)
    if model_path is not None:
        model.save(str(model_path)); restored=CLASSES[algo].load(str(model_path),device='cpu')
        assert np.array_equal(policy_actions(restored,n),actions)
        assert evaluate_model(restored,eval_factory,n,gamma,eval_seed+1,True)['trace']==path
        del restored
    model.get_env().close()
    return log.episodes,cb.rows,final,path,actions.tolist()
