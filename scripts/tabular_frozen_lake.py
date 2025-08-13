import yaml
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
import gymnasium as gym
import collections
from torch.utils.tensorboard import SummaryWriter
from src.utils.reproducibility import load_config

env_name = "FrozenLake-v1"
gamma = load_config(Path(__file__).parent.parent / 'experiments/configs/frozen_lake.yaml')['algorithm']['gamma']
alpha = load_config(Path(__file__).parent.parent / 'experiments/configs/frozen_lake.yaml')['algorithm']['alpha']

class Agent:
    def __init__self(self):
        self.env = gym.make(env_name)
        self.state = self.env.reset()
        self.values = collections.defaultdict(float)
        
        def sample_env(self):
            # sample an action
            action = self.env.action_space.sample()
            # take note of the current state
            old_state = self.state
            # execute the sampled action
            new_state, reward, done, _, _ = self.env.step(action)
            # update the state of the agent
            self.state = self.env.reset() if done else new_state
            return old_state, action, reward, new_state
        
        def best_value_and_action(self, state):
            best_value, best_action = None, None
            # iterate over all action to find the best Q(state,action) for the given state
            for action in range(self.env.action_space.n):
                action_value = self.values[(state, action)] # this is the Q-value table
                if best_value is None or action_value > best_value:
                    best_value = action_value
                    best_action = action
            return best_value, best_action
        
        def value_update(self, state, action, reward, next_state):
            best_value, _ = self.best_value_action(next_state)
            new_value = reward + gamma * best_value
            old_value = self.values[(state, action)]
            # perform the Bellman update
            self.values[(state, action)] = old_value * (1-alpha) + alpha * (new_value) 