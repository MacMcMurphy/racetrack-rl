# Teaching a Car to Drive with a Neural Network Built from Scratch

**Typically solves within 69 epochs.** The yellow car learns to steer around the track in Gymnasium’s `racetrack-v1` using a neural network with just **8 hidden neurons**.

The neural network and training loop are written **from scratch in Python and NumPy**, without PyTorch, TensorFlow, or a reinforcement learning framework. The weights are ordinary NumPy arrays. You can edit one number and replay the same drive to see what changes.

Want to change how the car learns? [train.py](train.py) contains the whole training process, from the first random weights to backpropagation and the Adam optimizer.

![A neural network steers the yellow car around the track alongside a blue car](demo.gif)

*The network steers the yellow car. The simulator controls its speed and drives the blue car. Replay at 2× speed.*

Here, **solving the track** means driving for five simulated minutes (about eight laps) without crashing or leaving the road, starting from the same position and traffic setup used in training. One epoch with the default settings takes 10 practice drives.

## Watch the trained car

The repo includes a trained network in [trained_car.npz](trained_car.npz), so you can try it immediately. These commands use Python 3.13 on macOS or Linux.

```bash
git clone https://github.com/MacMcMurphy/racetrack-rl.git
cd racetrack-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python play.py --drives 1
```

On Windows, use `py -3.13 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

The terminal prints the distance, simulated time, and how the drive ended. Try `python play.py --new-starts --drives 3` to see how the same weights handle different starting conditions.

## Change one weight and watch what happens

Each of the eight hidden neurons has one weight connecting it to the steering output. What happens if you reverse the effect of just one neuron?

Save this as `change_weight.py` next to `play.py`. It makes a copy of the trained network and flips the sign of the third neuron’s steering weight.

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

Both drives use the same starting conditions. Here’s what happened in a test with the included model.

| Model | Distance | How the drive ended |
| --- | ---: | --- |
| Original weights | 7.94 laps | Finished all five minutes |
| One weight reversed | 1.09 laps | Hit the blue car after 40.4 seconds |

Try a different index from `0` to `7`, or set the weight to zero to remove that neuron’s contribution. You can repeat the experiment without retraining. The original file stays intact.

## Train your own car

```bash
python watch.py train.py "first run"
```

Training starts with random weights. The terminal shows the score and distance after each epoch. Every 20 epochs, a window replays the best drive from that group. Press Ctrl+C to stop.

[watch.py](watch.py) saves the code, logs, and best weights in `logs/`. To replay your model, run `python play.py` followed by the path to the file ending in `_best.npz`. Open `results.png` to compare scores across training runs.

## How the car learns

The car sees a 12 × 12 grid of the road around it. Each cell covers 3 × 3 meters and contains four values describing the road, vehicle presence, and velocity in two directions. The network turns those **576 inputs** into **one steering command**. It earns points for staying near the center of a lane and gets a bonus for speed.

Each epoch gives two approaches a chance to beat the best score so far.

1. **Random mutation.** Make five copies of the best network. Randomly change about 10% of the weights and biases in each copy, then drive it once. Keep the highest-scoring network.
2. **Learning from steering decisions.** A separate driver practices four times with small random changes to its steering. A second network, the *critic*, estimates how much reward to expect. The driver uses backpropagation to make steering choices that worked better than expected more likely. It then drives once without the random changes to see if it beat the record.

The critic only helps during training. The saved car needs just the steering network to drive.

## Experiment with the training code

All of these changes are in [train.py](train.py). Give each run a different name so you can compare the results.

| What you want to try | Where to make the change |
| --- | --- |
| Give the driver 16 hidden neurons | Change the `8` in `NeuralNetwork(input_dim, out_dim, 8)` to `16`. |
| Change how many weights mutate | Change `nn.mutate(0.1)` in `main()`. The argument sets the fraction of each array to change. |
| Train with mutation alone | Set `BACKPROP_DRIVES = 0`. This reduces each epoch to five practice drives. |
| Change how much the driver explores | Adjust `WIGGLE`, the amount of random steering added during practice. |
| Change how the network updates its weights | Start with `LEARNING_RATE`. The backpropagation math is in `gradients()` and the Adam optimizer is in `apply_gradients()`. |
| Try a different training method | Start in `BackpropLearner.learn()`. The driver’s PPO-style update is in `backwards()`. |

## Did the change help?

Two cars can start with different random weights and get different results. [compare.py](compare.py) trains each version repeatedly and gives each car the same number of practice drives.

```bash
python compare.py baseline.py "mutation only" --runs 16 --drives 200
python compare.py train.py "mutation and backprop" --runs 16 --drives 200
```

For a longer test, omit both flags. The defaults are 100 cars per version and 500 practice drives per car. The script saves a summary in `comparison.csv` and the code and individual results in `versions/`.

### Results from the original experiment

Each method had 100 training runs of 500 practice drives each. For the default method, that works out to 50 epochs. The control used the same training procedure with the gradient directions scrambled. The seven-lap benchmark below measures distance. The five-minute goal measures how long the car stays on the track.

| Result | Mutation only | Mutation + backpropagation | Scrambled gradients |
| --- | ---: | ---: | ---: |
| Median laps from the training start | 0.84 | **8.06** | 0.43 |
| Cars that completed at least one lap | 40/100 | **96/100** | 16/100 |
| Cars that completed at least seven laps | 8/100 | **79/100** | 1/100 |
| Drives from new starts that completed a lap | 3% | **28%** | 2% |

**Can the car learn to drive from anywhere?** Training always starts with the same road position and traffic (`START = 42`). The car often struggles when that setup changes. One experiment is to vary the training seed in both `run_session()` and `learning_drive()`, then test the result on starts you held out of training.

## Where to find things

| File | What it does |
| --- | --- |
| [train.py](train.py) | Defines the network, calculates steering, and updates weights during training. |
| [baseline.py](baseline.py) | Trains a driver using random mutations alone. |
| [play.py](play.py) | Loads saved weights and shows the car driving. |
| [watch.py](watch.py) | Runs a training session, replays drives, and saves weights, logs, and charts. |
| [compare.py](compare.py) | Tests training methods over multiple runs and starting conditions. |
| [trained_car.npz](trained_car.npz) | Contains the included driver’s weights, biases, and original score. |

## Simulator and license

[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) provides the track, traffic, and physics through Gymnasium. NumPy handles the math and Matplotlib draws the training charts.

[MIT license](LICENSE)
