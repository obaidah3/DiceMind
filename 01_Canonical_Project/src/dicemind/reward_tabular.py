"""Tabular reward experiment, identical Stage 03 update schedule."""
import time
import numpy as np
from .classical import HP, choose, greedy, update, evaluate

def train_q(factory,eval_factory,n,algo,seed,budget,interval,gamma,oracle,eval_seed):
    rng=np.random.default_rng(seed);q=np.zeros((n,6));env=factory();_,info=env.reset();s=info['position']
    eps=lambda t:max(HP['epsilon_end'],1-.95*t/(budget*HP['decay_fraction']))
    a=choose(q,s,eps(0),rng);episodes=[];cp=[];m=0;er=ed=0.;start=time.perf_counter();eval_time=0.
    def checkpoint(t):
        nonlocal eval_time
        now=time.perf_counter();r=evaluate(eval_factory,lambda s,m,rng:greedy(q,s),gamma,eval_seed);eval_time+=time.perf_counter()-now
        cp.append(dict(interactions=t,completed_episodes=len(episodes),epsilon=eps(t),**r))
    checkpoint(0)
    for t in range(1,budget+1):
        _,r,term,trunc,info=env.step(a);ns=info['position'];na=choose(q,ns,eps(t),rng) if algo=='SARSA' and not term else None
        # Time-limit truncation bootstraps; actual goal termination does not.
        update(q,s,a,r,ns,term,gamma,HP['alpha'],algo,na);er+=r;ed+=gamma**m*r;m+=1
        if term or trunc:
            episodes.append(dict(episode=len(episodes)+1,interactions=t,moves=m,reward=er,discounted_return=ed,success=int(term),timeout=int(trunc)))
            _,info=env.reset();s=info['position'];a=choose(q,s,eps(t),rng);m=0;er=ed=0.
        else:s=ns;a=na if algo=='SARSA' else choose(q,s,eps(t),rng)
        if t%interval==0 or t==budget:checkpoint(t)
    wall=time.perf_counter()-start-eval_time
    if hasattr(env,'close'):env.close()
    final=evaluate(eval_factory,lambda s,m,rng:greedy(q,s),gamma,eval_seed+1,True);path=final.pop('trace');tol=max(1.,.02*abs(oracle));conv=None
    for i in range(1,len(cp)-2):
        g=cp[i:i+3]
        if all(c['success'] and abs(c['discounted_return']-oracle)<=tol+1e-9 for c in g) and max(c['moves'] for c in g)-min(c['moves'] for c in g)<=1:conv=g[-1];break
    final.update(interactions=budget,completed_episodes=len(episodes),partial_episode_moves=m,training_seconds=wall,converged=int(conv is not None),convergence_interactions=conv['interactions'] if conv else None,convergence_episodes=conv['completed_episodes'] if conv else None,return_gap=oracle-final['discounted_return'])
    return q,episodes,cp,final,path
