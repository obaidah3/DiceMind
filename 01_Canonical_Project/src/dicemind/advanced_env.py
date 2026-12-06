import gymnasium as gym
import numpy as np
from .advanced import AdvancedEpisode

class AdvancedDiceEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,board,rewards,max_steps,mode,pool=None):
        super().__init__(); self.engine=AdvancedEpisode(board,rewards,max_steps,mode,pool)
        self.action_space=gym.spaces.Discrete(self.engine.action_count)
        self.observation_space=gym.spaces.Box(low=-1. if mode=='dynamic' else 0.,high=1.,shape=(self.engine.obs_size,),dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); return self.engine.reset(self.np_random)
    def step(self,action): return self.engine.step(action)
