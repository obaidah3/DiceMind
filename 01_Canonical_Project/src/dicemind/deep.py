"""Stage 04: fixed-budget SB3 agents and post-update checkpoints."""
import time
import numpy as np
import gymnasium as gym
import torch
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback
from .classical import evaluate

CLASSES = {'DQN': DQN, 'PPO': PPO, 'A2C': A2C}
HP = {
 'DQN': dict(learning_rate=0.001, buffer_size=50000, learning_starts=512, batch_size=64, train_freq=4, gradient_steps=1, target_update_interval=512, exploration_initial_eps=1.0, exploration_final_eps=0.05, exploration_fraction=0.8),
 'PPO': dict(learning_rate=0.0003, n_steps=256, batch_size=64, n_epochs=10, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01),
 'A2C': dict(learning_rate=0.0007, n_steps=32, gae_lambda=0.95, ent_coef=0.01),
}

def make_model(algo, env, seed, gamma):
    return CLASSES[algo]('MlpPolicy', env, seed=int(seed), gamma=gamma, device='cpu', verbose=0, policy_kwargs={'net_arch':[64,64], 'activation_fn':torch.nn.ReLU}, **HP[algo])

class TrainingLog(gym.Wrapper):
    def __init__(self, env, gamma):
        super().__init__(env); self.gamma=gamma; self.t=0; self.episodes=[]; self.m=0; self.r=0.; self.dr=0.
    def reset(self, **kwargs):
        self.m=0; self.r=0.; self.dr=0.; return self.env.reset(**kwargs)
    def step(self, action):
        obs,r,term,trunc,info=self.env.step(action)
        self.t+=1; self.r+=float(r); self.dr+=self.gamma**self.m*float(r); self.m+=1
        if term or trunc:
            self.episodes.append(dict(episode=len(self.episodes)+1, interactions=self.t, moves=self.m, reward=self.r, discounted_return=self.dr, success=int(term), timeout=int(trunc)))
        return obs,r,term,trunc,info

def policy_actions(model,n):
    actions,_=model.predict(np.eye(n,dtype=np.float32),deterministic=True)
    actions=np.asarray(actions,dtype=np.int64).reshape(-1)
    assert actions.shape==(n,) and np.all((actions>=0)&(actions<6))
    return actions

def evaluate_model(model, factory, n, gamma, seed, trace=False):
    actions=policy_actions(model,n)
    return evaluate(factory,lambda s,m,rng:actions[s-1],gamma,seed,trace)

def convergence(cp, oracle):
    tol=max(1.,.02*abs(oracle))
    for i in range(1,len(cp)-2):
        g=cp[i:i+3]
        if all(c['success'] and abs(c['discounted_return']-oracle)<=tol+1e-9 for c in g) and max(c['moves'] for c in g)-min(c['moves'] for c in g)<=1:
            return g[-1]
    return None

class Checkpoints(BaseCallback):
    def __init__(self, factory,n,gamma,seed,interval,log):
        super().__init__(); self.factory=factory; self.n=n; self.gamma=gamma; self.seed=seed; self.interval=interval; self.log=log; self.rows=[]; self.eval_seconds=0.
    def record(self,t):
        if self.rows and self.rows[-1]['interactions']==t: return
        start=time.perf_counter()
        r=evaluate_model(self.model,self.factory,self.n,self.gamma,self.seed)
        self.eval_seconds+=time.perf_counter()-start
        self.rows.append(dict(interactions=int(t),completed_episodes=len(self.log.episodes),**r))
    def _on_training_start(self): self.record(0)
    def _on_rollout_start(self):
        # At the next rollout start the previous gradient update has completed.
        if self.num_timesteps % self.interval==0: self.record(self.num_timesteps)
    def _on_step(self): return True
    # Do not evaluate in _on_step at a boundary: that precedes the update.

def train(factory,n,algo,seed,budget,interval,gamma,oracle,eval_seed,model_path=None):
    unit=HP[algo].get('n_steps',HP[algo].get('train_freq'))
    assert budget%unit==0 and interval%unit==0 and budget%interval==0
    log=TrainingLog(factory(),gamma); model=make_model(algo,log,seed,gamma)
    cb=Checkpoints(factory,n,gamma,eval_seed,interval,log)
    start=time.perf_counter(); model.learn(total_timesteps=budget,callback=cb,log_interval=None); cb.record(model.num_timesteps)
    wall=time.perf_counter()-start-cb.eval_seconds
    final=evaluate_model(model,factory,n,gamma,eval_seed+1,True); path=final.pop('trace'); conv=convergence(cb.rows,oracle)
    partial=budget-sum(e['moves'] for e in log.episodes)
    assert model.num_timesteps==log.t==budget and partial==log.m
    final.update(interactions=budget,completed_episodes=len(log.episodes),partial_episode_moves=partial,training_seconds=wall,converged=int(conv is not None),convergence_interactions=conv['interactions'] if conv else None,convergence_episodes=conv['completed_episodes'] if conv else None,return_gap=oracle-final['discounted_return'])
    actions=policy_actions(model,n)
    if model_path is not None:
        model.save(str(model_path)); restored=CLASSES[algo].load(str(model_path),device='cpu')
        assert np.array_equal(policy_actions(restored,n),actions)
        assert evaluate_model(restored,factory,n,gamma,eval_seed+1,True)['trace']==path
        del restored
    model.get_env().close()
    return log.episodes,cb.rows,final,path,actions.tolist()
