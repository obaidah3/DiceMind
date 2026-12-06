"""Gymnasium adapter. Action index 0..5 represents dice value 1..6."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .core import Rules, Episode
from .render import render_board

class SmartDiceEnv(gym.Env):
    metadata={'render_modes':['ansi','rgb_array'],'render_fps':4}
    def __init__(self, board, rewards, max_steps=None, render_mode=None):
        super().__init__()
        if render_mode not in (None,*self.metadata['render_modes']): raise ValueError('Unknown render mode')
        self.render_mode=render_mode
        self.board=board
        self.episode=Episode(Rules(board,rewards),2*board.n if max_steps is None else max_steps)
        self.action_space=spaces.Discrete(6)
        self.observation_space=spaces.Box(0,1,shape=(board.n,),dtype=np.float32)
        self._has_reset=False
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._has_reset=True
        return self.episode.reset()
    def step(self,action):
        if not self._has_reset: raise RuntimeError('Call reset first')
        return self.episode.step(action)
    def render(self):
        if self.render_mode=='ansi':
            return f'{self.board.id}: position={self.episode.position}, moves={self.episode.moves}'
        if self.render_mode=='rgb_array':
            return render_board(self.board,self.episode.position)
    def close(self): pass
