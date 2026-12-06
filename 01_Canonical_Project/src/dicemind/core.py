"""Deterministic Smart Dice rules. No Gymnasium dependency in the rules engine."""
from dataclasses import dataclass
from types import MappingProxyType
from numbers import Integral
import json
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class Board:
    n: int
    snakes: object
    ladders: object
    def __post_init__(self):
        if not isinstance(self.n, Integral) or self.n < 2:
            raise ValueError('Invalid board size')
        for name, direction in [('snakes', -1), ('ladders', 1)]:
            jumps = dict(getattr(self, name))
            for a,b in jumps.items():
                if not (isinstance(a, Integral) and isinstance(b, Integral) and 1 < a < self.n and 1 <= b <= self.n and direction*(b-a)>0):
                    raise ValueError(f'Invalid {name} transition: {a}->{b}')
            object.__setattr__(self, name, MappingProxyType(jumps))
        if set(self.snakes) & set(self.ladders):
            raise ValueError('Duplicate jump origins')
    @property
    def id(self):
        return f'core-{self.n}'

def load_config(path):
    cfg=json.loads(Path(path).read_text())
    boards={int(n):Board(int(n), **{k:{int(a):int(b) for a,b in v.items()} for k,v in data.items()}) for n,data in cfg['boards'].items()}
    return cfg,boards

@dataclass(frozen=True)
class Transition:
    position: int
    reward: float
    event: str
    die: int
    target: int
    terminated: bool

class Rules:
    def __init__(self, board, rewards):
        self.board=board
        self.rewards=MappingProxyType(dict(rewards))
    def transition(self, position, action):
        if not isinstance(position, Integral) or not 1 <= position < self.board.n:
            raise ValueError('Position must be nonterminal')
        if isinstance(action,(bool,np.bool_)) or not isinstance(action,Integral) or not 0 <= action < 6:
            raise ValueError('Action index must be an integer 0..5')
        die=int(action)+1
        target=int(position)+die
        if target>self.board.n:
            new,event=position,'invalid'
        elif target in self.board.snakes:
            new,event=self.board.snakes[target],'snake'
        elif target in self.board.ladders:
            new,event=self.board.ladders[target],'ladder'
        else:
            new,event=target,'normal'
        done=new==self.board.n
        if done: event='goal'
        return Transition(int(new),float(self.rewards[event]),event,die,target,done)

class Episode:
    def __init__(self, rules, max_steps):
        if not isinstance(max_steps,Integral) or max_steps<1: raise ValueError('Invalid time limit')
        self.rules=rules
        self.max_steps=int(max_steps)
        self.reset()
    def observation(self):
        obs=np.zeros(self.rules.board.n,dtype=np.float32)
        obs[self.position-1]=1
        return obs
    def info(self, event='reset', die=None, target=None):
        return dict(position=self.position,event=event,die=die,target=target,moves=self.moves,success=self.terminated,board_id=self.rules.board.id)
    def reset(self):
        self.position=1; self.moves=0; self.terminated=False; self.truncated=False
        return self.observation(),self.info()
    def step(self,action):
        if self.terminated or self.truncated: raise RuntimeError('Reset required after episode ends')
        t=self.rules.transition(self.position,action)
        self.position=t.position; self.moves+=1; self.terminated=t.terminated
        self.truncated=self.moves>=self.max_steps and not self.terminated
        return self.observation(),t.reward,self.terminated,self.truncated,self.info(t.event,t.die,t.target)
