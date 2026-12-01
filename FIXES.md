# What was wrong in v1, and how v2 fixes it

[`v1_original/a3c_kung_fu.ipynb`](v1_original/a3c_kung_fu.ipynb) is the original notebook from the course (v1). [`v2_fixed/a2c_kung_fu_v2.ipynb`](v2_fixed/a2c_kung_fu_v2.ipynb) is the fixed version (v2). v1 is kept unchanged so the two can be compared.

## Did the fix work?

| | v1 | v2 |
|---|---|---|
| Average score, full games | 960 (10 games) | 26,000 (20 games, best saved model) |
| Random agent in the same game setup | 720 | 305 |
| Training | 30,010 game frames | 40 million game frames |

v1 scored about the same as random moves. v2 scores 85 times as much as random moves in its setup. The [README](README.md) has the full results, both videos and the learning curve.

## A3C or A2C?

A3C runs several copies of the network in parallel processes, each updating a shared network on its own schedule. v1 never did that: it ran one network on a batch of 10 games and updated it in sync. That method is called A2C (advantage actor-critic), and OpenAI found it performs as well as A3C. v2 keeps the same structure, so the README calls it A2C. The repository and the notebooks' section titles keep the course's name.

## The main bug: the critic returned the value of only the first game

An actor-critic network has two heads. The actor head picks moves; the critic head estimates how good each state is. The difference between what happened and what the critic expected (the advantage) tells the actor which moves to do more of.

v1's critic head:

```python
state_value=self.fc2s(x)[0]
```

`self.fc2s(x)` has one row per game in the batch, shape `(10, 1)`. The `[0]` kept only the first row, shape `(1,)`. So in every update:

- All 10 games were judged against game 0's value, and their learning targets used game 0's next state. For 9 of the 10 games the advantage measured nothing about their own moves.
- The critic only ever learned a value for game 0's state, pulled toward a mix of all 10 games' targets.

PyTorch warned about it during training: `Using a target size (torch.Size([1])) that is different to the input size (torch.Size([10]))`.

**What it looked like:** the test average was 900 after the first update, then 680, 720 and 960 after 1,000, 2,000 and 3,000 updates. A random agent in the same game scores 720 on average. The agent did not improve.

**The fix** (v2, `Network.forward`): keep one value per game.

```python
state_value = self.fc2s(x).squeeze(-1)   # one value per game: shape (batch,)
```

## Far too little training

v1 ran 3,001 updates of one step in each of 10 games: 30,010 game frames in total, about 8 minutes of play. The standard A2C run on an Atari game is 40 million frames. v2 trains for 10 million agent steps, each holding a move for 4 frames: 40 million frames. Its 100-game training average passed 10,000 within the first 1 million steps.

## Other changes

v2 follows the Atari settings from the A3C paper ([Mnih et al., 2016](https://arxiv.org/abs/1602.01783)) where the paper gives them, and the standard A2C defaults for the rest.

| Area | v1 | v2 | Why |
|---|---|---|---|
| Learning target | 1-step: reward + 0.99 × value of the next state | 5-step returns from 16 games per update | The A3C paper's setting. One reward reaches the values of the 5 states before it, and each update uses 80 steps of play |
| Game version | `KungFuMasterNoFrameskip-v0` (deprecated); a new move every frame | `ALE/KungFuMaster-v5`; each move held for 4 frames; up to 30 no-ops at the start | The A3C paper repeats each action 4 times. Both versions use sticky actions (25%) |
| Input | 4 grayscale frames, 42×42, from a custom wrapper | 4 grayscale frames, 84×84, from Gymnasium's `AtariPreprocessing` and `FrameStackObservation` | The standard size from the 2015 DQN paper. The custom wrapper also converted RGB frames with OpenCV's BGR-to-gray setting, which swaps the red and blue weights |
| Network | 3 small conv layers, 128-unit dense layer, default initialization | The 2015 DQN network (3 conv layers, 512-unit dense layer), orthogonal initialization, policy head scaled by 0.01 | The policy starts close to uniform. Andrychowicz et al. (2021) recommend 100× smaller weights on the last policy layer |
| Rewards | Multiplied by 0.01 | Clipped to ±1 | The 2015 DQN setting, so one big reward can't swamp an update |
| Entropy bonus | 0.001 | 0.01 | The A3C paper's value. A larger bonus keeps the agent exploring instead of settling early |
| Optimizer | Adam, learning rate 1e-4, no gradient clipping | RMSprop (learning rate 7e-4, decay 0.99, eps 1e-5), gradients clipped at norm 0.5 | The A3C paper used RMSprop with decay 0.99 and gradient clipping; 7e-4 and 0.5 are the A2C defaults in Stable Baselines |
| Critic loss weight | 1.0 | 0.5 | Standard A2C setting |
| Parallel games | 10, stepped one after another in a Python loop | 16, each in its own process (`gymnasium.vector.AsyncVectorEnv`) | The A3C paper used 16 workers; separate processes are faster on machines with more CPU cores |
| End of a game | `env.step()`'s 4th return value (`truncated`) was unpacked as `info` and ignored, in training and testing | A game ends on `terminated` or `truncated`; a lost life also ends the learning target | A game cut off at the time limit would never have been restarted. Ending the target at a lost life is the 2015 DQN setting |
| Saving | The model was never saved | Tests every 1 million steps; saves the best and latest models to Google Drive; can resume after a disconnect | Results survive a Colab disconnect. The v2 run did resume after one |
| Reported score | Average of 10 test games at 4 points during training | Average of 20 full games by the best saved model, on games not used to pick it | A score that reflects what the trained agent does |

## Testing

Before the full run, v2 was run end to end for 4,000 steps on a CPU to check that every cell works. That checked the value head's output shape (one value per game), the checkpoints, score files, learning curve and video, and that training resumes correctly from a checkpoint.

After the full run:

- The saved checkpoints' score logs match `train_scores.csv` and `eval_scores.csv` exactly (3,573 training games, 10 tests).
- `evaluate.py` rebuilds the network and game setup from scratch and loads `best_model.pth`. Played with the most likely move, the model averaged 30,765 over the same 20 games as the final test. With sampled moves, a CPU rerun averaged 24,145, close to the notebook's 26,000, which is expected since each run samples different moves.
- Random agents played the same 20 game seeds in both setups: 305 in v2's game, 720 in v1's.

## How this was fixed

I used Claude (Anthropic's AI assistant) to help diagnose why v1 didn't learn and to write the v2 notebook. I ran the training in Colab, and the v1 notebook is kept unchanged so the before and after can be compared.
