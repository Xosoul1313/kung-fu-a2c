# Actor-Critic (A2C) for Kung Fu Master

An advantage actor-critic agent in PyTorch that learns to play the Atari game Kung Fu Master from raw screen pixels. The current version, **v2**, averages **26,000 points** over 20 test games. A random player averages 305 in the same setup.

v2 fixes a bug in my first version (v1): its critic returned the value of only the first of its 10 games, so the other 9 learned from the wrong numbers. v1 also trained on just 30,010 game frames. It scored 960, about the same as a random player in its setup (720). v2 trains on 40 million frames and follows the settings from the A3C paper ([Mnih et al., 2016](https://arxiv.org/abs/1602.01783)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/kung-fu-a3c/blob/main/v2_fixed/a2c_kung_fu_v2.ipynb)

<p align="center">
  <img src="v2_fixed/agent.gif" width="320" alt="The v2 agent fighting in Kung Fu Master">
  <br>
  <em>v2, best saved model: the first 30 seconds of the recorded game (real-time speed)</em>
</p>

## Results (v2)

| Test | Average score | Lowest | Highest |
|---|---|---|---|
| **20 games, moves sampled from the policy** (the notebook's final test) | **26,000** ± 7,148 | 11,700 | 43,400 |
| 20 games, always the most likely move | 30,765 ± 7,411 | 17,600 | 46,200 |
| Random agent, same 20 games | 305 ± 186 | 0 | 800 |

The first row is the notebook's own final test of the best saved model ([`final_results.json`](v2_fixed/final_results.json)). The other two rows come from [`evaluate.py`](v2_fixed/evaluate.py), using the same saved model and the same 20 game seeds. Because moves are sampled, every rerun of the first test draws different moves: a rerun on a CPU averaged 24,145 ± 7,006.

- **Training:** 10 million agent steps (40 million game frames, 3,573 games), with 16 copies of the game running in parallel. Colab disconnected during the run, and training resumed from the last checkpoint. The final session ran at about 630 steps per second on a Colab A100 GPU, which works out to about 4.4 hours for the whole run.
- **Best model:** saved at step 7 million, where it had the highest test average during training (29,560 over 5 games). The final test uses 20 different games, and it came out lower. That is expected: picking the best of 10 small tests favors one that got lucky.
- **Training average:** the 100-game average rose from 1,681 over the first 100 games to a peak of 27,082 at 5.6 million steps, and ended at 22,440.
- **Recorded game:** the video stops after 200 seconds of play. The game was still going, at 25,600 points.

![v2 learning curve](v2_fixed/learning_curve.png)

Light blue: each training game. Blue: average of the last 100 games. Black: test average of 5 games, every 1 million steps.

For context, the A3C paper reports 28,819 for its feed-forward A3C agent on Kung Fu Master. That agent trained for four days on 16 CPU cores and was tested from starting positions taken from human play, so the two numbers aren't a direct comparison.

## v1 vs v2

<table>
  <tr>
    <th width="50%">v2 (fixed)</th>
    <th width="50%">v1 (original)</th>
  </tr>
  <tr>
    <td width="50%"><img src="v2_fixed/agent.gif" width="300" alt="v2 agent"></td>
    <td width="50%"><img src="v1_original/agent.gif" width="300" alt="v1 agent"></td>
  </tr>
  <tr>
    <td>Best saved model. The game reached 25,600 points when the recording stopped at 200 seconds.</td>
    <td>The demo game from the v1 notebook. It ended at 500 points after about 74 seconds.</td>
  </tr>
</table>

Both GIFs show the first 30 seconds at real speed. The v1 GIF is made from the video in the v1 notebook, which was saved at 30 frames per second while the game runs at 60, so that video itself plays at half speed.

| | v1 (original) | v2 (fixed) |
|---|---|---|
| Average score, full games | 960 (10 games, after its last update) | **26,000** (20 games, best saved model) |
| Random agent, same game setup | 720 | 305 |
| Did it learn? | No: 900 after the first update, then 680, 720 and 960 | Yes: 100-game training average rose from 1,681 to 27,082 |
| Value head | **One value for the whole batch (the bug)** | One value per game |
| Learning target | 1 step: reward + 0.99 × value of the next state | 5-step returns |
| Training | 3,001 updates, 30,010 game frames | 125,000 updates, 40 million game frames |
| Game version | `KungFuMasterNoFrameskip-v0`: a new move every frame | `ALE/KungFuMaster-v5`: each move held for 4 frames |
| What the network sees | Last 4 grayscale frames, 42 × 42 | Last 4 grayscale frames, 84 × 84 |
| Network size | 87,279 parameters | 1,691,823 parameters |
| Trained model kept | No | Yes: [`best_model.pth`](v2_fixed/best_model.pth) |

![v1 vs v2 average scores](v1_vs_v2_scores.png)

The random agents explain why v1's 960 is not a real result. In v1's setup the agent picks a new move every frame, and pressing random buttons 60 times a second already scores 720. v1's untrained agent scored 900 after its first update, and its tests during training moved between 680 and 960 with no trend. v2's setup holds each move for 4 frames, where random play scores 305 and v2 scores 85 times that.

The original v1 notebook, video and write-up are kept unchanged in [`v1_original/`](v1_original/).

## The fix

An actor-critic network has two heads on a shared body. The **actor** picks moves. The **critic** estimates how good each state is. The difference between what actually happened and what the critic expected, called the advantage, tells the actor which moves to make more often.

v1 played 10 games at once, so every forward pass held 10 states. But the critic head kept only the first one:

```python
# v1: [0] keeps the first row of the batch, so the critic returns one value instead of 10
state_value = self.fc2s(x)[0]
```

So in every update:

- All 10 games were judged against game 0's value, and their learning targets used game 0's next state. For 9 of the 10 games, the advantage said nothing about their own moves.
- The critic only learned one value per update, pulled toward the average of all 10 games' targets.

PyTorch warned about it in the training output: `Using a target size (torch.Size([1])) that is different to the input size (torch.Size([10]))`.

v2 keeps one value per game:

```python
# v2: one value per game, shape (batch,)
state_value = self.fc2s(x).squeeze(-1)
```

The bug wasn't v1's only problem. It trained for 30,010 frames, about 8 minutes of play, where standard A2C runs on Atari use 40 million, and it learned from 1-step targets with a very small entropy bonus. v2 moves to the standard A2C setup for Atari: 5-step returns across 16 games, the 2015 DQN network and input size, rewards clipped to ±1, an entropy bonus of 0.01, RMSprop with gradient clipping, and testing of a saved model. [FIXES.md](FIXES.md) lists every change and why it was made.

## Research behind the changes

The main source is the paper that introduced A3C: Mnih et al., 2016, ["Asynchronous Methods for Deep Reinforcement Learning"](https://arxiv.org/abs/1602.01783) (ICML 2016). v2 uses its Atari settings wherever the paper gives them.

| Change in v2 | Source |
|---|---|
| 5-step returns: update every 5 moves, from the rewards actually received | A3C paper: updates every 5 actions. It explains that n-step returns let one reward reach the values of the n states before it, which can spread rewards through the game much faster than 1-step targets. |
| Entropy bonus 0.01 (v1: 0.001) | A3C paper: 0.01 for all Atari games. The paper adds entropy to keep the agent exploring instead of settling early on a poor fixed strategy. |
| RMSprop (decay 0.99), discount 0.99, gradient clipping | A3C paper's optimizer and discount. The paper also tuned gradient-norm clipping. The values 7e-4 and 0.5 are the A2C defaults in [Stable Baselines](https://stable-baselines.readthedocs.io/en/master/modules/a2c.html). |
| 16 games in parallel | A3C paper: 16 actor-learner threads |
| Each move held for 4 frames; 84 × 84 grayscale input, 4 frames stacked | A3C paper: the input processing from the 2015 DQN paper, with an action repeat of 4 |
| One synchronous update for all 16 games (A2C) | [OpenAI Baselines](https://openai.com/index/openai-baselines-acktr-a2c): the synchronous version, A2C, performs as well as asynchronous A3C |
| The 2015 DQN network; rewards clipped to ±1; a lost life ends the learning target | [Mnih et al., 2015](https://www.nature.com/articles/nature14236). The A3C paper used the smaller 2013 version of this network. |
| Policy head starts with 100× smaller weights, so the first policy is close to uniform | [Andrychowicz et al., 2021](https://arxiv.org/abs/2006.05990): a recommendation from a study of over 250,000 trained agents, run on continuous-control tasks |
| 10 million steps (40 million frames) | The standard A2C run on an Atari game ([Stable Baselines](https://stable-baselines.readthedocs.io/en/master/modules/a2c.html)) |

## How v2 works

- **Game:** `ALE/KungFuMaster-v5` with 14 moves. Each move is held for 4 frames, each game starts with up to 30 random no-op frames, and the game repeats the previous move 25% of the time ("sticky actions", the standard Atari benchmark setting; v1's game version did this too).
- **Input:** the last 4 frames, grayscale, resized to 84 × 84, stored as bytes (0 to 255) and scaled to 0 to 1 inside the network.
- **Network:** three convolutional layers and a 512-unit layer, shared by two heads: the actor (14 move scores, turned into probabilities) and the critic (one value per game).
- **Learning:** 16 games run in parallel processes. Every 5 moves in all 16 games (80 steps), the agent computes 5-step returns, then makes one update: policy loss (−log-probability × advantage), minus 0.01 × entropy, plus 0.5 × the critic's squared error. Rewards are clipped to ±1, and losing a life ends the learning target but not the game.
- **Testing:** every 1 million steps the agent plays 5 full games (all lives), sampling its moves from the policy. The best and latest models are saved to Google Drive, so training can resume after a disconnect.

| Layer | Filters | Kernel | Stride | Output |
|---|---|---|---|---|
| conv1 | 32 | 8 × 8 | 4 | 32 × 20 × 20 |
| conv2 | 64 | 4 × 4 | 2 | 64 × 9 × 9 |
| conv3 | 64 | 3 × 3 | 1 | 64 × 7 × 7 |
| fc1 | | | | 512 |
| actor / critic | | | | 14 / 1 |

| Hyperparameter | Value |
|---|---|
| Total training | 10,000,000 agent steps (40 million frames) |
| Parallel games | 16 |
| Steps per game per update | 5 |
| Optimizer | RMSprop, learning rate 7e-4, decay 0.99, eps 1e-5 |
| Discount factor (gamma) | 0.99 |
| Entropy weight | 0.01 |
| Critic loss weight | 0.5 |
| Gradient clipping | norm 0.5 |
| Initialization | orthogonal; policy head scaled by 0.01 |

**A note on the name:** A3C runs several copies of the network in separate processes, each updating a shared network on its own schedule. This code updates one network in sync on a batch of games, which is A2C. The repository name and the notebooks' section titles say A3C because they follow the course.

## Run it

**Train in Colab:** use the badge above and pick a GPU runtime (Runtime > Change runtime type > GPU). The saved notebook has `RESUME = True` in the training cell, because my run was resumed after a disconnect, so **set it to `False` for a fresh run**. The notebook saves checkpoints and results to `MyDrive/kung-fu-a3c` on your Google Drive. If Colab disconnects, rerun the cells above the training cell, set `RESUME = True` and run it to continue from the last checkpoint.

**Score the trained model without training:**

```bash
pip install "gymnasium[atari]>=1.1" ale-py torch numpy
python v2_fixed/evaluate.py                     # 20 games, moves sampled from the policy
python v2_fixed/evaluate.py --greedy            # always the most likely move
python v2_fixed/evaluate.py --random            # random agent, for comparison
python v2_fixed/evaluate.py --random --v1-game  # random agent in v1's game setup
```

Each one runs on a CPU in a few minutes or less.

## Files

```
├── README.md                     this page
├── FIXES.md                      what was wrong in v1 and every change in v2
├── v1_vs_v2_scores.png           v1 and v2 scores next to random agents
├── v2_fixed/
│   ├── a2c_kung_fu_v2.ipynb      the notebook, with the training log and outputs
│   ├── best_model.pth            trained weights (step 7 million)
│   ├── evaluate.py               scores the trained model, or a random agent
│   ├── final_results.json        the 20-game test: every score, mean, std, min, max
│   ├── train_scores.csv          score of every training game
│   ├── eval_scores.csv           test average every 1 million steps
│   ├── learning_curve.png
│   ├── agent.gif                 the first 30 seconds of the recorded game
│   └── agent.mp4                 the recorded game (200 seconds)
└── v1_original/                  v1, unchanged
    ├── README.md                 the original write-up
    ├── a3c_kung_fu.ipynb
    ├── agent_demo.gif            the original repo's GIF
    ├── agent.mp4                 the video from the v1 notebook
    └── agent.gif                 the first 30 seconds as a real-speed GIF
```

The notebook's output shows only the last training session (from step 9 million), because the run was resumed there. The full log of every training game and test is in `train_scores.csv` and `eval_scores.csv`, and the learning curve is drawn from it.

## What I learned

- Read the warnings. PyTorch's size-mismatch warning pointed straight at the value-head bug.
- Always compare with a random agent in the same setup. v1's 960 looked like a score until a random player scored 720 in the same game.
- Test on games the model was never selected on. The best model's test during training was 29,560 over 5 games; on 20 new games it averaged 26,000.
- Save checkpoints for long runs. Colab disconnected partway through, and the run picked up from its last checkpoint instead of starting over.
- The difference between asynchronous A3C and synchronous A2C.

## Next steps

1. Add an LSTM layer. The A3C paper's LSTM agent scored 40,835 on Kung Fu Master, against 28,819 without one.
2. Train with PPO on the same setup and compare the learning curves.
3. Test over more games, so the spread of the average is smaller.

## References

- Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783). *ICML 2016*.
- Mnih, V., et al. (2015). [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236). *Nature*, 518, 529–533.
- Andrychowicz, M., et al. (2021). [What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study](https://arxiv.org/abs/2006.05990). *ICLR 2021*.
- OpenAI (2017). [OpenAI Baselines: ACKTR & A2C](https://openai.com/index/openai-baselines-acktr-a2c).

## Credits

- v1 follows the course "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" by Hadelin de Ponteves and Kirill Eremenko on Udemy.
- I used Claude (Anthropic's AI assistant) to help find the bug and write v2. I trained v2 in Colab, and every result on this page comes from that run and its saved model.
