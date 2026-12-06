
"""Tabular TD control, planning and independent evaluation."""
from collections import deque
import time
import numpy as np
from .core import Rules
HP=dict(alpha=.15,epsilon_start=1.,epsilon_end=.05,decay_fraction=.8)

def greedy(q,s): return int(np.argmax(q[s-1]))
def choose(q,s,e,rng):
    if rng.random()<e:return int(rng.integers(6))
    row=q[s-1];return int(rng.choice(np.flatnonzero(row==row.max())))
def update(q,s,a,r,ns,terminated,gamma,alpha,algo,na=None):
    target=r if terminated else r+gamma*(q[ns-1].max() if algo=='Q-Learning' else q[ns-1,na])
    q[s-1,a]+=alpha*(target-q[s-1,a]);return float(target)
def planners(board,rewards,gamma,h):
    rules=Rules(board,rewards); n=board.n
    ts=[[rules.transition(s,a) for a in range(6)] for s in range(1,n)]
    nxt=np.array([[t.position for t in row] for row in ts]); rew=np.array([[t.reward for t in row] for row in ts])
    pred=[[] for _ in range(n+1)]
    for s in range(1,n):
        for t in nxt[s-1]:pred[t].append(s)
    dist=np.full(n+1,np.inf);dist[n]=0;queue=deque([n])
    while queue:
        t=queue.popleft()
        for s in pred[t]:
            if not np.isfinite(dist[s]):dist[s]=dist[t]+1;queue.append(s)
    bfs=np.argmin(dist[nxt],axis=1)
    heuristic=np.array([max(range(6),key=lambda a:(rew[s,a],nxt[s,a],-a)) for s in range(n-1)])
    v=np.zeros(n)
    for _ in range(10000):
        q=rew+gamma*v[nxt-1]; nv=np.r_[q.max(axis=1),0.]
        if np.max(abs(nv-v))<1e-11:v=nv;break
        v=nv
    else:raise RuntimeError('VI did not converge')
    vi=np.argmax(rew+gamma*v[nxt-1],axis=1); f=np.zeros(n); fp=np.zeros((h+1,n-1),int)
    for k in range(1,h+1):
        q=rew+gamma*f[nxt-1];f=np.r_[q.max(axis=1),0.];fp[k]=q.argmax(axis=1)
    return dict(bfs=bfs,heuristic=heuristic,vi=vi,finite=fp,bfs_moves=int(dist[1]),vi_return=float(v[0]),finite_return=float(f[0]))
def evaluate(factory,policy,gamma,seed,trace=False):
    env=factory();_,info=env.reset();rng=np.random.default_rng(seed);s=info['position'];r_sum=dr=0.;m=0;events=dict(snake=0,ladder=0,invalid=0);path=[]
    while True:
        a=int(policy(s,m,rng));_,r,term,trunc,info=env.step(a);r_sum+=r;dr+=gamma**m*r;m+=1;event=info['event'];events[event]=events.get(event,0)+1
        if trace:path.append(dict(move=m,position=s,die=a+1,next_position=info['position'],reward=r,event=event))
        s=info['position']
        if term or trunc:break
    if hasattr(env,'close'):env.close()
    result=dict(success=int(term),moves=m,reward=r_sum,discounted_return=dr,timeout=int(trunc),snake_visits=events['snake'],ladder_visits=events['ladder'],invalid_moves=events['invalid'])
    if trace:result['trace']=path
    return result

def train(factory,n,algo,seed,budget,interval,gamma,oracle,eval_seed):
    rng=np.random.default_rng(seed);q=np.zeros((n,6));env=factory();_,info=env.reset();s=info['position']
    eps=lambda t:max(HP['epsilon_end'],1-.95*t/(budget*HP['decay_fraction']))
    a=choose(q,s,eps(0),rng);episodes=[];cp=[];m=0;er=ed=0.;start=time.perf_counter();eval_time=0.
    def checkpoint(t):
        nonlocal eval_time
        now=time.perf_counter();r=evaluate(factory,lambda s,m,rng:greedy(q,s),gamma,eval_seed);eval_time+=time.perf_counter()-now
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
    final=evaluate(factory,lambda s,m,rng:greedy(q,s),gamma,eval_seed+1,True);path=final.pop('trace');tol=max(1.,.02*abs(oracle));conv=None
    for i in range(1,len(cp)-2):
        g=cp[i:i+3]
        if all(c['success'] and abs(c['discounted_return']-oracle)<=tol+1e-9 for c in g) and max(c['moves'] for c in g)-min(c['moves'] for c in g)<=1:conv=g[-1];break
    final.update(interactions=budget,completed_episodes=len(episodes),partial_episode_moves=m,training_seconds=wall,converged=int(conv is not None),convergence_interactions=conv['interactions'] if conv else None,convergence_episodes=conv['completed_episodes'] if conv else None,return_gap=oracle-final['discounted_return'])
    return q,episodes,cp,final,path
