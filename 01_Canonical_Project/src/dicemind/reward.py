"""Stage 06 reward schemes; the approved rules engine is unchanged."""
import numpy as np
from .core import Rules
SCHEMES=('original','minimum_moves','potential')
SCALE=20.0

def phi(s,n): return -SCALE*(n-s)/(n-1)

def reward_value(s,ns,r,n,gamma,scheme):
    if scheme=='original': return float(r)
    if scheme=='minimum_moves': return -1.0
    if scheme=='potential': return float(r)+gamma*phi(ns,n)-phi(s,n)
    raise ValueError(scheme)

class RewardAdapter:
    def __init__(self,env,n,gamma,scheme):
        self.env=env; self.n=n; self.gamma=gamma; self.scheme=scheme
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);self.s=info['position'];return obs,info
    def step(self,a):
        obs,r,term,trunc,info=self.env.step(a);ns=info['position'];v=reward_value(self.s,ns,r,self.n,self.gamma,self.scheme);self.s=ns
        return obs,v,term,trunc,dict(info,original_reward=r)
    def close(self):self.env.close()

def reward_qa(cfg,boards):
    rows=[]
    def check(name,ok):
        rows.append(dict(test=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    g=cfg['gamma']
    for n,b in boards.items():
        rules=Rules(b,cfg['rewards']);ts=[[rules.transition(s,a) for a in range(6)] for s in range(1,n)]
        nxt=np.array([[t.position-1 for t in row] for row in ts]);r=np.array([[t.reward for t in row] for row in ts]);p=np.array([phi(s,n) for s in range(1,n+1)])
        shaped=r+g*p[nxt]-p[:-1,None]
        for s,row in enumerate(ts,1):
            for a,t in enumerate(row):
                check(f'{n}/{s}/{a} reward schemes',reward_value(s,t.position,t.reward,n,g,'original')==t.reward and reward_value(s,t.position,t.reward,n,g,'minimum_moves')==-1 and np.isclose(reward_value(s,t.position,t.reward,n,g,'potential'),shaped[s-1,a]))
        def vi(rew):
            v=np.zeros(n)
            for _ in range(10000):
                q=rew+g*v[nxt];nv=np.r_[q.max(axis=1),0.]
                if np.max(abs(nv-v))<1e-11:return nv,rew+g*nv[nxt]
                v=nv
            raise RuntimeError('VI did not converge')
        v,q=vi(r);sv,sq=vi(shaped);mv,mq=vi(np.full_like(r,-1.))
        check(f'{n} PBRS value shift',np.allclose(sv,v-p,atol=1e-8,rtol=0))
        check(f'{n} PBRS optimal action sets',np.array_equal(np.isclose(q,q.max(axis=1,keepdims=True),atol=1e-8,rtol=0),np.isclose(sq,sq.max(axis=1,keepdims=True),atol=1e-8,rtol=0)))
        # Verify discounted telescoping on both completed and capped prefixes.
        for seed in range(12):
            rng=np.random.default_rng(seed);s=1;raw=sh=0.;k=0
            for k in range(1,2*n+1):
                t=rules.transition(s,int(rng.integers(6)));raw+=g**(k-1)*t.reward;sh+=g**(k-1)*reward_value(s,t.position,t.reward,n,g,'potential');s=t.position
                if t.terminated:break
            check(f'{n} telescoping {seed}',np.isclose(sh-raw,-phi(1,n)+g**k*phi(s,n),atol=1e-8))
    return rows
