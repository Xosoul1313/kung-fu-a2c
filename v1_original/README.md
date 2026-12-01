# Actor-Critic (A3C-style) for Kung Fu Master

> **This is v1, the original version, kept unchanged for comparison.** The fixed version (v2), which averages 26,000 points over 20 test games, and a comparison of the two are in the [main README](../README.md). [FIXES.md](../FIXES.md) explains every change.

An advantage actor-critic agent, written in PyTorch, that learns to play the Atari game Kung Fu Master from stacked grayscale frames, using 10 game environments in parallel. The training loop runs end to end, but this short run (3,000 updates) didn't produce a measurable improvement, and a bug in the value head is the first thing to fix. Both are explained below.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/kung-fu-a3c/blob/main/v1_original/a3c_kung_fu.ipynb)

![Agent playing Kung Fu Master, first 30 seconds at 2x speed](agent_demo.gif)

*The first 30 seconds of the notebook's demo episode at 2x speed. That episode ended with 500 points.*

## Results

| Setting | Value |
|---|---|
| Environment | `KungFuMasterNoFrameskip-v0` (14 discrete actions) |
| Input | last 4 grayscale frames, each 42 × 42 |
| Parallel environments | 10 |
| Training updates | 3,000 (30,010 game frames, about 8 minutes of gameplay in total) |
| Training time | 7 min 17 s on a Colab A100, including evaluations |
| Network size | 87,279 parameters |

Every 1,000 updates the agent played 10 evaluation episodes:

| After update | Average score (10 episodes) |
|---|---|
| 1 (untrained) | 900 |
| 1,000 | 680 |
| 2,000 | 720 |
| 3,000 | 960 |

The scores swing between 680 and 960 with no trend, so the final 960 can't be told apart from the untrained 900. The agent samples its moves at random from its policy, and 10 episodes is a small sample, so the scores are noisy. Two things explain the lack of learning:

1. **The run is very short.** 30,010 frames is roughly 8 minutes of play. Published Atari actor-critic agents train on tens of millions of frames.
2. **The value head only uses the first environment.** `Network.forward` returns `self.fc2s(x)[0]`, which picks the first row of the batch, so the critic outputs one value (for environment 0) instead of one per environment. Every environment's advantage is then measured against environment 0's value, and the critic learns the batch average. PyTorch flags this in the training output: *"Using a target size (torch.Size([1])) that is different to the input size (torch.Size([10]))"*. The fix is `self.fc2s(x).squeeze(-1)`.

## How it works

- **Preprocessing:** each 210 × 160 RGB frame is converted to grayscale, resized to 42 × 42, scaled to [0, 1], and stacked with the previous 3 frames so the network can see motion.
- **Network:** three convolutional layers (32 filters, 3 × 3, stride 2) shrink the 4 × 42 × 42 input to 32 × 4 × 4 = 512 features, followed by a 128-unit fully connected layer. This shared body feeds two heads:
  - **Actor:** 14 action scores, turned into probabilities with softmax.
  - **Critic:** one number, the estimated value of the current state.
- **Advantage:** the target value is `reward + 0.99 × V(next state)`, and the advantage is the target minus `V(state)`. Actions with a positive advantage become more likely.
- **Loss:** policy loss (−log-probability × advantage), minus an entropy bonus (weight 0.001) that keeps the agent exploring, plus the critic's mean-squared error. Rewards are scaled by 0.01.
- **Parallel environments:** 10 copies of the game run in lockstep. Each step, the agent picks an action in all 10, and one gradient update is made on the batch.

| Hyperparameter | Value |
|---|---|
| Learning rate (Adam) | 1e-4 |
| Discount factor (gamma) | 0.99 |
| Entropy weight | 0.001 |
| Reward scale | 0.01 |
| Parallel environments | 10 |
| Training updates | 3,000 |

**A note on the name:** the original A3C algorithm runs several workers *asynchronously*, each in its own process and updating a shared network. This notebook steps all 10 environments together in one process and makes one synchronous update per step, which makes it the synchronous variant usually called A2C. It also uses one-step targets, where A3C normally uses n-step returns.

## Run it

Use the Colab badge above. A GPU helps but isn't required, since the network is small. To run it locally:

```bash
pip install gymnasium ale-py torch opencv-python numpy imageio imageio-ffmpeg tqdm
jupyter notebook a3c_kung_fu.ipynb
```

`ale-py` 0.9 and later include the Atari game files. The `box2d` and `swig` install lines at the top of the notebook aren't needed for this game.

## Files

- `a3c_kung_fu.ipynb`: the full implementation (frame preprocessing, actor-critic network, agent, parallel environments, training loop, video of the agent)
- `agent_demo.gif`: the first 30 seconds of the notebook's demo video, sped up

## What I learned

- How an actor-critic network shares one convolutional body between a policy head and a value head, and how the advantage connects them.
- Why Atari agents stack several frames: a single frame doesn't show which way anything is moving.
- To read warnings carefully. PyTorch's size-mismatch warning pointed straight at the value-head bug.
- The difference between asynchronous A3C and synchronous A2C.

## Next steps

1. Fix the value head: `state_value = self.fc2s(x).squeeze(-1)`.
2. Train for far longer (millions of frames) and plot the training episode scores from all 10 environments.
3. Use n-step returns (for example 5 steps) instead of one-step targets.
4. Use frame skipping (for example `ALE/KungFuMaster-v5`, which repeats each action for 4 frames), so each decision covers more of the game.
5. Evaluate over more episodes, compare against a random agent, and report the spread as well as the average.
6. Implement true asynchronous workers with `torch.multiprocessing`, which the notebook already imports.

## Notes

- This is not 100% my own code I learned this from "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" By Hadelin De Ponteves and Kirill Eremenko located on Udemy.
- The `step()` results are unpacked as `state, reward, done, info, _`, but Gymnasium returns `(observation, reward, terminated, truncated, info)`, so the variable called `info` actually holds `truncated`. This doesn't affect training because only `terminated` is used.
