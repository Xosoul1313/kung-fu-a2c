"""Score the trained Kung Fu Master A2C agent (v2) without retraining.

Usage:
    pip install "gymnasium[atari]>=1.1" ale-py torch numpy
    python evaluate.py              # 20 full games, moves sampled from the policy (as in the notebook)
    python evaluate.py --greedy     # always pick the most likely move
    python evaluate.py --random     # random agent, for a baseline
    python evaluate.py --random --v1-game   # random agent in v1's game setup (a new move every frame)

The network and game setup match the v2 notebook exactly. Moves are sampled at random from the
policy, so a rerun gives slightly different scores from the notebook's final test.
"""
import argparse
import os

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)


class Network(nn.Module):
    def __init__(self, action_size):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2a = nn.Linear(512, action_size)
        self.fc2s = nn.Linear(512, 1)

    def forward(self, state):
        x = state.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        return self.fc2a(x), self.fc2s(x).squeeze(-1)


def make_env(v1_game=False):
    if v1_game:  # the v1 notebook's game: no frame skip, a new move every frame
        return gym.make('KungFuMasterNoFrameskip-v0')
    env = gym.make('ALE/KungFuMaster-v5', frameskip=1)
    env = AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84,
                             terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    return FrameStackObservation(env, 4)


def main():
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument('--weights', default=os.path.join(here, 'best_model.pth'))
    parser.add_argument('--games', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20_000)
    parser.add_argument('--greedy', action='store_true', help='always pick the most likely move')
    parser.add_argument('--random', action='store_true', help='play random moves instead')
    parser.add_argument('--v1-game', action='store_true', help="with --random: use v1's game setup")
    args = parser.parse_args()
    if args.v1_game and not args.random:
        parser.error('--v1-game only works with --random (the trained model expects v2\'s game setup)')

    torch.manual_seed(args.seed)
    env = make_env(args.v1_game)
    n_actions = env.action_space.n
    net = None
    if not args.random:
        ckpt = torch.load(args.weights, map_location='cpu', weights_only=True)
        net = Network(n_actions)
        net.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        net.eval()

    scores = []
    for g in range(args.games):
        env.action_space.seed(args.seed + g)
        state, _ = env.reset(seed=args.seed + g)
        score, done = 0.0, False
        while not done:
            if args.random:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    logits, _ = net(torch.from_numpy(np.asarray(state)).unsqueeze(0))
                action = int(logits.argmax(1).item()) if args.greedy else int(Categorical(logits=logits).sample().item())
            state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        scores.append(score)
        print(f'Game {g + 1:>2}: {score:7.0f}', flush=True)
    env.close()

    if args.random:
        who = 'Random agent, v1 game' if args.v1_game else 'Random agent'
    else:
        who = 'Agent (most likely move)' if args.greedy else 'Agent (sampled moves)'
    print(f'{who}: mean {np.mean(scores):.1f} +/- {np.std(scores):.1f} over {len(scores)} games '
          f'(min {min(scores):.0f}, max {max(scores):.0f})')


if __name__ == '__main__':
    main()
