# Critic-trained neural network solution for OpenAI Gym `racetrack-v1`

**Typically solves within 69 epochs.** An actor-critic network for the Gymnasium (formerly OpenAI Gym) `racetrack-v1` environment, written from scratch in NumPy. Backpropagation, Adam and the critic are all implemented by hand, with no PyTorch and no reinforcement learning library.

![The solved racetrack-v1 environment](demo.gif)

*The yellow car is the neural network. The blue one is traffic from the simulator.*

**Solved** means driving the full 5-minute episode, about 8 laps, without crashing or leaving the road, from the training start (`seed=42`). In a test of 100 trainings from random weights, 79 solved it within 50 epochs, and half had solved it by epoch 38. One epoch is 10 practice drives.

Other starting positions are still an open problem: [see the challenge](#the-challenge).

## Quick start

Made with Python 3.13 on a Mac.

```bash
git clone https://github.com/MacMcMurphy/racetrack-rl.git
cd racetrack-rl
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Watch the trained car:**

```bash
python play.py                   # from the start it practiced on
python play.py --new-starts      # from starts it has never seen
```

**Train your own from scratch:**

```bash
python watch.py train.py "my first try"
```

Each epoch prints a line with the car's reward and distance. Every 20 epochs, a window replays the best recent drive. Use `SHOW_EVERY=1 python watch.py train.py "my first try"` to see every epoch (on Mac and Linux). Press Ctrl+C to stop; everything is saved as it goes.

Then watch the car you trained, using the file name from your `logs` folder:

```bash
python play.py logs/<time>_my_first_try_best.npz
```

## How it works

**What the car sees.** A 12 × 12 grid centered on itself, where each square covers 3 × 3 meters. Each square says whether there's a car there, how fast that car is moving, and whether there's road.

**What it does.** Those 576 numbers go through 8 hidden neurons and come out as one steering value. The simulator handles the speed.

**How it's scored.** It earns points for staying centered in its lane and for moving, and a drive ends when it crashes or leaves the road. So driving longer means a higher score.

**How it learns.** Each epoch uses two methods, and the best car so far is kept:

1. **Mutation.** Make 5 copies of the best car with small random changes, and keep one if it beats the record.
2. **Backpropagation.** A second copy, the learner, drives 4 times with random wiggles added to its steering. Wiggles that went better than expected become more likely, and ones that went worse become less likely.

"Better than expected" needs an expectation, so a second network, the **critic**, learns how much reward usually follows from each situation (it's called `predictor` in the code). It's only used in training. The finished solution is just the one driving network, the actor.

If you know the field: the second method is an actor-critic with PPO-style clipping and generalized advantage estimation, with the gradients and Adam written by hand.

## Results

100 cars trained from scratch for each version, with up to 50 epochs of backpropagation, or the same 500 practice drives for mutation only:

| | Mutation only (`baseline.py`) | With backpropagation (`train.py`) | Control: scrambled gradients |
|---|---|---|---|
| Typical distance | 0.84 laps | **8.06 laps** | 0.43 laps |
| Cars that completed a lap | 40 of 100 | **96 of 100** | 16 of 100 |
| Solved (7+ laps) | 8 of 100 | **79 of 100** | 1 of 100 |
| Drives from **new starts** that completed a lap | 3% | **28%** | 2% |

The control is the same code with the direction of its corrections scrambled. It did worse than the baseline, so the gain comes from the gradients, not from the extra practice.

`trained_car.npz` is one of the better cars, not a typical one. Training is partly luck, so yours will differ.

## The challenge

Every practice drive starts from the same spot with the same traffic, so the car partly memorizes one drive. From new starts, only 28% of drives complete a lap, and many end by running into the back of the other car.

**Can you make it drive well from anywhere?** Some places to start, all in `train.py`:

- **Practice from different starts.** Every drive uses `START`. What if each one used a different number?
- **Change how it learns.** Try `WIGGLE`, `LEARNING_RATE`, `LOOK_AHEAD` and `BACKPROP_DRIVES`, at the top of the file.
- **Change what it sees.** `CONFIG` sets the grid's size and contents.
- **Change the network.** It has only 8 hidden neurons. Look for `NeuralNetwork(input_dim, out_dim, 8)`.

### Check that it really helped

One training can look great by luck. `compare.py` trains many cars, tests them from the practiced start and from new ones, and tells you whether the difference is bigger than luck:

```bash
python compare.py baseline.py "original"
python compare.py train.py "my change"
```

The full test trains 100 cars per version, several at a time. Add `--runs 16 --drives 200` for a quick look, but small tests often can't tell a real gain from luck.

If you get a car that handles new starts, open an issue or a pull request. I'd love to see it.

## Files

| File | What it does |
|---|---|
| `play.py` | Watch a trained car |
| `train.py` | The network and both learning methods. **Change this one** |
| `baseline.py` | The original version, with mutation only |
| `watch.py` | Trains one car and shows, logs and charts its progress |
| `compare.py` | Trains many cars to test whether a change helped |
| `trained_car.npz` | A trained car |

## Credits

The track and physics are from [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (`racetrack-v1`).

[MIT license](LICENSE)
