"""Advanced rules independent of Gymnasium. Stage 02 core remains unchanged."""
import numpy as np
from .core import Board, Rules
from collections import deque

MODES = ('stochastic','shield','dynamic','competitive')

def fingerprint(board):
    return (board.n, tuple(sorted(board.snakes.items())), tuple(sorted(board.ladders.items())))

def distances(board, rewards):
    rules=Rules(board,rewards); reverse={i:[] for i in range(1,board.n+1)}
    for s in range(1,board.n):
        for a in range(6): reverse[rules.transition(s,a).position].append(s)
    d={board.n:0}; q=deque([board.n])
    while q:
        s=q.popleft()
        for p in reverse[s]:
            if p not in d: d[p]=d[s]+1; q.append(p)
    return d

def generate_splits(base,rewards,counts,seed):
    rng=np.random.default_rng(seed); seen={fingerprint(base)}; out={}
    for split in ('train','validation','test'):
        items=[]; attempts=0
        while len(items)<counts[split]:
            attempts+=1
            if attempts>100000: raise RuntimeError('Generator exhausted')
            n=base.n; ns=len(base.snakes); nl=len(base.ladders)
            origins=rng.choice(np.arange(2,n),ns+nl,replace=False)
            snakes={int(s):int(rng.integers(1,s)) for s in origins[:ns]}
            ladders={int(s):int(rng.integers(s+1,n+1)) for s in origins[ns:]}
            b=Board(n,snakes,ladders); key=fingerprint(b)
            if key in seen: continue
            d=distances(b,rewards)
            if len(d)!=n or d[1]>2*n: continue
            seen.add(key); items.append(b)
        out[split]=items
    return out

def encode_board(b):
    delta=np.zeros(b.n,dtype=np.float32)
    for s,t in {**b.snakes,**b.ladders}.items(): delta[s-1]=(t-s)/b.n
    return delta

def onehot(s,n):
    x=np.zeros(n,dtype=np.float32); x[s-1]=1.; return x

class AdvancedEpisode:
    def __init__(self,board,rewards,max_steps,mode,pool=None):
        if mode not in MODES: raise ValueError(mode)
        if max_steps<1: raise ValueError('max_steps')
        self.base=board; self.rewards=dict(rewards); self.max_steps=max_steps; self.mode=mode
        self.pool=tuple(pool or ())
        if mode=='dynamic' and (not self.pool or any(b.n!=board.n for b in self.pool)): raise ValueError('invalid pool')
        self.action_count={'stochastic':2,'shield':12,'dynamic':6,'competitive':6}[mode]
        self.obs_size={'stochastic':board.n+8,'shield':board.n+2,'dynamic':2*board.n+1,'competitive':2*board.n+1}[mode]
        self.done=True
    def reset(self,rng):
        self.rng=rng; self.board=self.base if self.mode!='dynamic' else self.pool[int(rng.integers(len(self.pool)))]; self.rules=Rules(self.board,self.rewards)
        self.position=1; self.opponent=1; self.remaining=1; self.moves=0; self.done=False
        self.die=int(rng.integers(1,7)) if self.mode=='stochastic' else None
        return self.obs(),self.info('reset')
    def obs(self):
        n=self.board.n; x=onehot(self.position,n); time=np.array([max(0,1-self.moves/self.max_steps)],np.float32)
        if self.mode=='stochastic': extra=np.concatenate([onehot(self.die,6),[self.remaining]])
        elif self.mode=='shield': extra=np.array([self.remaining])
        elif self.mode=='dynamic': extra=encode_board(self.board)
        else: extra=onehot(self.opponent,n)
        return np.concatenate([x,extra,time]).astype(np.float32)
    def info(self,event,**kwargs):
        return dict(position=self.position,opponent=self.opponent,moves=self.moves,resource=self.remaining,observed_die=self.die,event=event,**kwargs)
    def step(self,a):
        if self.done: raise RuntimeError('Reset required')
        if isinstance(a,(bool,np.bool_)) or not isinstance(a,(int,np.integer)) or not 0<=a<self.action_count: raise ValueError('invalid action index')
        a=int(a); old=self.position; self.moves+=1; die=None; opponent_die=None; target=None
        reward=float(self.rewards['invalid']); event='invalid_resource'; won=False; lost=False
        if self.mode=='stochastic':
            if a==0 or self.remaining:
                die=self.die
                if a==1: self.remaining=0; die=int(self.rng.integers(1,7))
        elif self.mode=='shield':
            if a<6 or self.remaining:
                die=a%6+1
                if a>=6:self.remaining=0
        else: die=a+1
        if die is not None:
            t=self.rules.transition(old,die-1); target=t.target; self.position=t.position; reward=t.reward; event=t.event
            if self.mode=='shield' and a>=6 and t.event=='snake': self.position=t.target; reward=float(self.rewards['normal']); event='shielded'
            won=self.position==self.board.n
        if self.mode=='competitive' and not won:
            # Fixed deterministic greedy opponent. Tie-break on progress then smaller die.
            ts=[self.rules.transition(self.opponent,i) for i in range(6)]
            t=max(ts,key=lambda x:(x.reward,x.position,-x.die)); self.opponent=t.position; opponent_die=t.die
            lost=t.terminated
            if lost: reward=-100.; event='opponent_win'
        term=won or lost; trunc=self.moves>=self.max_steps and not term; self.done=term or trunc
        if self.mode=='stochastic' and not self.done: self.die=int(self.rng.integers(1,7))
        return self.obs(),reward,term,trunc,self.info(event,success=won,loss=lost,die=die,target=target,opponent_die=opponent_die)
