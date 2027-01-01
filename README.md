# Actor-Critic RL from Scratch in NumPy

**Typically solves within 69 epochs.** This implementation combines PPO-style actor-critic updates with random weight mutation to train a steering policy for Gymnasium’s `racetrack-v1`.

[![The actor steers the yellow car around the track alongside blue traffic](https://raw.githubusercontent.com/MacMcMurphy/racetrack-rl/main/demo.gif)](https://github.com/MacMcMurphy/racetrack-rl/blob/main/demo.gif)

[Open the 10× demo](https://github.com/MacMcMurphy/racetrack-rl/blob/main/demo.gif) · The actor steers the yellow car. HighwayEnv controls speed and traffic.

[train.py](train.py) implements both networks, backpropagation, generalized advantage estimation (GAE), and Adam directly in Python and NumPy. No PyTorch, autograd, or RL framework. You can edit the weight arrays, change the network architecture, or replace the training algorithm in one file.

## Architecture

| Component | Shape | Function |
| --- | --- | --- |
| Observation | `4 × 12 × 12` | Vehicle-centered grid with 3 m cells and four channels (`presence`, `vx`, `vy`, `on_road`) |
| Actor (`driver`) | `576 → 8 → 1` | Maps the flattened grid to a continuous steering command |
| Critic (`predictor`) | `576 → 32 → 1` | Estimates the discounted return from the current observation during training |

Only the actor runs at inference. [trained_car.npz](trained_car.npz) contains its 4,616 weights, 9 biases, and training score.

## Quick start

Tested with Python 3.13 on macOS.

```bash
git clone https://github.com/MacMcMurphy/racetrack-rl.git
cd racetrack-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python play.py --drives 1                # Replay the included actor on seed 42
python play.py --new-starts --drives 3   # Evaluate three other starting conditions
python watch.py train.py "first run"     # Train from random weights
```

On Windows, create the environment with `py -3.13 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

[watch.py](watch.py) logs one evaluation per epoch, replays the best evaluation every 20 epochs, and writes checkpoints to `logs/`. Stop with Ctrl+C. Pass the path to a `*_best.npz` file to [play.py](play.py) to replay a trained actor.

## Training loop

Each default epoch uses 10 practice drives with the same initial conditions (`START = 42`). The score sums the environment reward plus `speed / 10` at each step. A solve means completing five simulated minutes, roughly eight laps, without crashing or leaving the road on that seed.

1. **Mutation search, 5 drives.** Sample five variants of the highest-scoring actor. Perturb approximately 10% of each weight and bias array with Gaussian noise. Keep the best variant if it improves the score.
2. **Actor-critic training, 4 drives.** Collect trajectories with Gaussian steering noise. Compute advantages using the critic and GAE (γ = 0.95, λ = 0.9). Optimize the actor with a clipped policy objective (ε = 0.2) and the critic with squared error. Both networks use Adam.
3. **Policy evaluation, 1 drive.** Run the updated actor without exploration noise. Save its weights if it beats the current best score.

The learner starts as a copy of the best actor after the first mutation round. It then keeps its own weights and optimizer state across epochs, even when a mutation sets a new record.

## Modify the policy

The checkpoint stores the input and output matrices as `w0` and `w1`. To isolate the effect of one connection, save the following as `change_weight.py` beside [play.py](play.py).

```python
import numpy as np

with np.load("trained_car.npz") as saved:
    car = dict(saved)

car["w1"][2, 0] *= -1
np.savez("experiment.npz", **car)
```

```bash
python change_weight.py
python play.py experiment.npz --drives 1
```

With seed 42, reversing the third hidden neuron’s output weight changed the result from **7.94 laps in five minutes** to **a collision after 1.09 laps (40.4 seconds)**. The original checkpoint stays intact.

## Modify training

| Experiment | Edit in [train.py](train.py) |
| --- | --- |
| Resize the actor | Change the last argument of `NeuralNetwork(input_dim, out_dim, 8)` in `main()`. |
| Adjust mutation frequency | Change the fraction passed to `nn.mutate(0.1)`. |
| Disable actor-critic training | Set `BACKPROP_DRIVES = 0` for five mutation drives per epoch. |
| Tune exploration and discounting | Adjust `WIGGLE` and `LOOK_AHEAD` in `learning_drive()` via the module constants. |
| Change the policy objective | Edit `NeuralNetwork.backwards()` and the minibatch loop in `BackpropLearner.learn()`. |
| Change the optimizer | Adjust `LEARNING_RATE` for the actor or replace Adam in `apply_gradients()`. |

## Benchmarks

[compare.py](compare.py) trains independent models with the same drive budget per run. Use [baseline.py](baseline.py) for mutation alone and [train.py](train.py) for the hybrid method.

```bash
python compare.py baseline.py "mutation only" --runs 16 --drives 200
python compare.py train.py "mutation + actor-critic" --runs 16 --drives 200
```

The original benchmark used 100 runs per method and 500 practice drives per run, equivalent to 50 default hybrid epochs. The control scrambled the gradient directions. The seven-lap metric measures distance independently of the five-minute solve criterion.

| Metric | Mutation only | Mutation + actor-critic | Scrambled gradients |
| --- | ---: | ---: | ---: |
| Median laps on seed 42 | 0.84 | **8.06** | 0.43 |
| Runs reaching one lap on seed 42 | 40/100 | **96/100** | 16/100 |
| Runs reaching seven laps on seed 42 | 8/100 | **79/100** | 1/100 |
| Drives reaching one lap on unseen starts | 3% | **28%** | 2% |

**Generalization is the main limitation.** The hybrid method reached one lap in 96% of runs on the training seed and 28% of drives on unseen starts. To test randomized training, vary the reset seed in both `run_session()` and `learning_drive()` and reserve seeds 1000–1004 for evaluation.

## Dependencies and license

[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) supplies the simulator through Gymnasium. NumPy handles the network math and Matplotlib plots training metrics. See [requirements.txt](requirements.txt) for pinned versions.

[MIT license](LICENSE)
