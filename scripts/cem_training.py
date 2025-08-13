
import yaml
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch import FloatTensor, LongTensor
from src.utils.reproducibility import load_config
from collections import namedtuple

config = load_config(Path(__file__).parent.parent / 'experiments/configs/cem_cartpole.yaml')

print(config['model'])

class Net(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_actions):
        super(Net, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )

    def forward(self, x):
        return self.net(x)
    
Episode = namedtuple('Episode', field_names=['reward', 'steps'])
EpisodeStep = namedtuple('EpisodeStep', field_names=['observation', 'action'])

## Given an environment, a NN as the policy function, and the batch size
## the following function creates a batch of episodes
# Each batch contains a list of episodes
# Each episode contains steps taken and reward receieved
# So we query this function to give us a batch of episdoes, and it complies

def iterate_batches(env, net, batch_size):
    batch = []
    episode_reward = 0.0
    episode_steps = []
    obs, _ = env.reset()
    sm = nn.Softmax(dim=1)
    while True:
        obs_v = FloatTensor([obs])
        act_probs_v = sm(net(obs_v))
        act_probs = act_probs_v.data.numpy()[0]
        action = np.random.choice(len(act_probs), p=act_probs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        is_done = terminated or truncated
        episode_reward += reward
        episode_steps.append(EpisodeStep(observation=obs, action=action))
        if is_done:
            batch.append(Episode(reward=episode_reward, steps=episode_steps))
            episode_reward = 0.0
            episode_steps = []
            next_obs, _ = env.reset()
            if len(batch) == batch_size:
                yield batch
                batch = []
        obs = next_obs
        
# Given a batch and a percentile, this function finds which episodes have rewards over 
# the given percentile. The percentile is calculated WITHIN the batch. Not across all the batches
        
def filter_batch(batch, percentile):
    # Get the rewards for all the episodes in the batch
    rewards = list(map(lambda s: s.reward, batch))
    # Get the reward threshold
    reward_bound = np.percentile(rewards, percentile)
    reward_mean = float(np.mean(rewards))

    train_obs = []
    train_act = []
    for example in batch:
        if example.reward < reward_bound:
            continue
        train_obs.extend(map(lambda step: step.observation, example.steps))
        train_act.extend(map(lambda step: step.action, example.steps))

    train_obs_v = FloatTensor(train_obs)
    train_act_v = LongTensor(train_act)
    return train_obs_v, train_act_v, reward_bound, reward_mean

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    # env = gym.wrappers.Monitor(env, directory="mon", force=True)
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n
    
    # NN architecture parameters
    HIDDEN_SIZE = config['model']['hidden_sizes'][0]

    net = Net(obs_size, HIDDEN_SIZE, n_actions)
    objective = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params=net.parameters(), lr=0.01)
    writer = SummaryWriter(comment="-cartpole")
    
    BATCH_SIZE = config['training']['batch_size']
    PERCENTILE = config['algorithm']['percentile']

    for iter_no, batch in enumerate(iterate_batches(env, net, BATCH_SIZE)):
        
        # filter the batch given the percentile
        obs_v, acts_v, reward_b, reward_m = filter_batch(batch, PERCENTILE)
        
        # Why zero_grad? For each batch we don't want the gradients to accumulate
        optimizer.zero_grad()
        action_scores_v = net(obs_v)
        loss_v = objective(action_scores_v, acts_v)
        loss_v.backward()
        optimizer.step()
        print("%d: loss=%.3f, reward_mean=%.1f, reward_bound=%.1f" % (
            iter_no, loss_v.item(), reward_m, reward_b))
        writer.add_scalar("loss", loss_v.item(), iter_no)
        writer.add_scalar("reward_bound", reward_b, iter_no)
        writer.add_scalar("reward_mean", reward_m, iter_no)
        if reward_m > 199:
            print("Solved!")
            break
    writer.close()
