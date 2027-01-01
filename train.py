"""Critic-trained neural network solution for Gymnasium racetrack-v1, using only NumPy.

Each epoch tries 5 random mutations of the best car, then lets a second copy learn by
backpropagation. Whichever drives best is kept.

Run it with logging:  python watch.py train.py "my first try"
Or on its own:        python train.py      (saves best.npz and learner.npz, and continues
                                            from them next time)
"""
import os
import gymnasium as gym
import highway_env
import numpy as np

# ---- backpropagation settings ----
BACKPROP_DRIVES = 4     # learning drives per round (0 = off, mutation only)
WIGGLE = 0.3            # size of the random steering wiggles in a learning drive
LEARNING_RATE = 0.001   # how far each small correction moves the weights
LOOK_AHEAD = 0.95       # how much later rewards count (0.95 = roughly the next 4 seconds)
PASSES = 8              # times each batch of learning drives is studied

LEARNING_LOG = []       # one row of numbers per round, saved by watch.py

# ---- what the car sees ----
START = 42              # the starting spot it practices from
CONFIG = {
    "observation": {
        "type": "OccupancyGrid",
        "features": ["presence", "vx", "vy", "on_road"],
        "grid_size": [[-18, 18], [-18, 18]],
        "grid_step": [3, 3],
        "as_image": False,
        "align_to_vehicle_axes": True,
    },
}

class NeuralNetwork():

    def __init__(self, input_dimensions, action_space_size, hidden_dim):
        self.start_ratio = 0.2
        self.weights_ratio = 0.2
        self.bias_ratio = 0.2
        self.decay = 0.99

        self.input_dim = input_dimensions
        self.output_dim = action_space_size
        self.hidden_dim = hidden_dim
        self.sizes = [self.input_dim, self.hidden_dim, self.output_dim]

        self.weights = []
        self.bias = []
        self.history = []
        self.limit_output = True    # False = the output can be any number (used by the predictor)
        self.adam = None            # running averages used by apply_gradients
        self._init_weights_biases()

    def _init_weights_biases(self):
        for i in range(len(self.sizes) - 1):
            a,b = self.sizes[i], self.sizes[i+1]
            self.weights.append(np.random.randn(a, b) * self.start_ratio)
            self.bias.append(np.random.randn(b) * self.start_ratio)

    def _activation_function(self, layer):
        return np.tanh(layer)

    def _output_function(self, layer):
        return np.tanh(layer)
        # return np.exp(layer) / np.sum(np.exp(layer)) #softmax

    def forward(self, x, weights, bias):
        self.history = []
        x = x.flatten()
        for i in range(len(self.sizes) - 1):
            x = self._activation_function(x @ weights[i] + bias[i])
            self.history.append(x)
        return self._output_function(x)

    def mutate(self, fraction=0.3):
        weights = [w.copy() for w in self.weights]
        bias = [b.copy() for b in self.bias]
        for arrays in (weights, bias):
            for a in arrays:
                n = max(1, int(round(a.size * fraction)))
                idx = np.random.choice(a.size, size=n, replace=False)
                flat = a.reshape(-1)
                step = np.maximum(0.1 * np.abs(flat[idx]), 0.2)
                flat[idx] += np.random.randn(n) * step
        return weights, bias

    def all_layers(self, obs):
        # The same sums as forward, for many steps at once, keeping every layer's output
        layers = [obs]
        for i in range(len(self.weights)):
            x = layers[-1] @ self.weights[i] + self.bias[i]
            is_last = i == len(self.weights) - 1
            layers.append(self._activation_function(x) if self.limit_output or not is_last else x)
        output = self._output_function(layers[-1]) if self.limit_output else layers[-1]
        return layers, output

    def backwards(self, step_history):
        # step_history = [obs, actions, better, old_steering], one row per step
        # better = how much better than expected things went after each action
        # reward -> actions -> hidden layer -> obs
        obs, actions, better, old_steering = step_history
        layers, steering = self.all_layers(obs)

        # How much more likely is this action now than when it was driven? Once it has
        # moved 20% the way we want, leave it alone: one batch shouldn't change too much.
        change = np.exp((((actions - old_steering) ** 2 - (actions - steering) ** 2)
                         / (2 * WIGGLE ** 2)).sum(axis=1))
        done = ((better > 0) & (change > 1.2)) | ((better < 0) & (change < 0.8))
        push = np.where(done, 0.0, better * change)

        # The loss: goes down as good actions become more likely and bad ones less likely
        self.loss = -np.mean(np.minimum(change * better, np.clip(change, 0.8, 1.2) * better))

        # reward -> actions: steer more like the wiggles that went well
        error = -push[:, None] * (actions - steering) / WIGGLE ** 2 / len(obs)
        return self.gradients(layers, steering, error)

    def gradients(self, layers, output, error):
        # Passes an error at the output back through the layers. Returns how much
        # each weight and bias contributed to it. (1 - x**2 is the slope of tanh.)
        weight_grads, bias_grads = [], []
        if self.limit_output:
            error = error * (1 - output ** 2)
        for i in reversed(range(len(self.weights))):
            if self.limit_output or i < len(self.weights) - 1:
                error = error * (1 - layers[i + 1] ** 2)
            weight_grads.insert(0, layers[i].T @ error)
            bias_grads.insert(0, error.sum(axis=0))
            error = error @ self.weights[i].T
        return weight_grads, bias_grads

    def apply_gradients(self, weight_grads, bias_grads, rate, limit=None):
        # Moves every weight and bias a little in the direction that reduces the error.
        # This is Adam: it averages recent gradients, and scales them so that every
        # weight moves by a similar amount.
        grads = weight_grads + bias_grads
        size = np.sqrt(sum((g ** 2).sum() for g in grads))
        if limit is not None and size > limit:
            grads = [g * limit / size for g in grads]
        if self.adam is None:
            self.adam = [0, [np.zeros_like(g) for g in grads], [np.zeros_like(g) for g in grads]]
        self.adam[0] += 1
        n, average, spread = self.adam
        for i, (values, g) in enumerate(zip(self.weights + self.bias, grads)):
            average[i] = 0.9 * average[i] + 0.1 * g
            spread[i] = 0.999 * spread[i] + 0.001 * g ** 2
            values -= (rate * (average[i] / (1 - 0.9 ** n))
                       / (np.sqrt(spread[i] / (1 - 0.999 ** n)) + 1e-8))
        return size

    def copy_from(self, other):
        self.weights = [w.copy() for w in other.weights]
        self.bias = [b.copy() for b in other.bias]
        self.adam = None

    def set_weights(self, weights):
        self.weights = weights

    def set_bias(self, bias):
        self.bias = bias

    def save(self, path, reward):
        data = {f"w{i}": w for i, w in enumerate(self.weights)}
        data.update({f"b{i}": b for i, b in enumerate(self.bias)})
        data["reward"] = np.array(reward)
        np.savez(path, **data)

    def load(self, path):
        data = np.load(path)
        self.weights = [data[f"w{i}"] for i in range(len(self.sizes) - 1)]
        self.bias = [data[f"b{i}"] for i in range(len(self.sizes) - 1)]
        return float(data["reward"])

class BackpropLearner():
    # A car that learns by backpropagation, next to the mutated ones.
    # It has two networks: the driver, and a predictor that guesses how much reward
    # is coming. Doing better than the guess means the steering was good.

    def __init__(self, best_car):
        self.driver = NeuralNetwork(best_car.input_dim, best_car.output_dim, best_car.hidden_dim)
        self.driver.copy_from(best_car)
        self.predictor = NeuralNetwork(best_car.input_dim, 1, 32)
        self.predictor.limit_output = False
        self.predictor.weights = [w * 0.25 for w in self.predictor.weights]
        self.predictor.bias = [b * 0.25 for b in self.predictor.bias]

    def predict(self, obs):
        return self.predictor.all_layers(obs)[1][:, 0] * 10

    def learning_drive(self, env):
        # Like run_session, but with random steering wiggles, and it records what the
        # car saw before each action, the action, and the reward that followed
        obs, info = env.reset(seed=START)
        seen, actions, rewards = [], [], []
        done = False
        while not done:
            seen.append(obs.flatten())
            action = self.driver.forward(obs, self.driver.weights, self.driver.bias)
            action = action + WIGGLE * np.random.randn(*action.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            actions.append(action)
            rewards.append(reward + info["speed"] / 10.0)
            done = terminated or truncated
        seen, rewards = np.array(seen), np.array(rewards)

        # Compare what happened after each step with what the predictor expected.
        # Nothing follows a crash, but a drive that ran out of time would have gone on.
        expected = self.predict(seen)
        after_end = 0.0 if terminated else self.predict(obs.flatten()[None])[0]
        surprise = rewards + LOOK_AHEAD * np.append(expected[1:], after_end) - expected
        better = np.zeros(len(rewards))
        total = 0.0
        for t in reversed(range(len(rewards))):
            total = surprise[t] + LOOK_AHEAD * 0.9 * total
            better[t] = total
        return seen, np.array(actions), better, better + expected, rewards.sum()

    def learn(self, env):
        # One round: do the learning drives, then study them in small random batches
        drives = [self.learning_drive(env) for _ in range(BACKPROP_DRIVES)]
        obs, actions, better, came_next = [np.concatenate([d[i] for d in drives]) for i in range(4)]
        better = (better - better.mean()) / (better.std() + 1e-8)
        layers, old_steering = self.driver.all_layers(obs)
        guess_error = np.var(came_next - self.predict(obs)) / (np.var(came_next) + 1e-8)
        before = np.concatenate([v.flatten() for v in self.driver.weights + self.driver.bias])

        sizes, driver_losses, predictor_losses = [], [], []
        for _ in range(PASSES):
            order = np.random.permutation(len(obs))
            for batch in np.array_split(order, max(1, len(obs) // 64)):
                grads = self.driver.backwards([obs[batch], actions[batch], better[batch],
                                               old_steering[batch]])
                sizes.append(self.driver.apply_gradients(*grads, LEARNING_RATE, limit=0.5))
                driver_losses.append(self.driver.loss)
                # The predictor learns too: its error is simply guess minus what happened
                guess_layers, guess = self.predictor.all_layers(obs[batch])
                miss = guess - came_next[batch][:, None] / 10
                predictor_losses.append(np.mean(miss ** 2) / 2)
                grads = self.predictor.gradients(guess_layers, guess, miss / len(batch))
                self.predictor.apply_gradients(*grads, 0.003)

        after = np.concatenate([v.flatten() for v in self.driver.weights + self.driver.bias])
        return {
            "driver_loss": round(float(np.mean(driver_losses)), 5),
            "predictor_loss": round(float(np.mean(predictor_losses)), 5),
            "wiggle_drives_average": round(float(np.mean([d[4] for d in drives])), 1),
            "correction_size": round(float(np.mean(sizes)), 4),
            "weight_change_percent": round(100 * float(np.linalg.norm(after - before)
                                                       / np.linalg.norm(before)), 2),
            "stuck_neurons_percent": round(100 * float(np.mean(np.abs(layers[1]) > 0.97)), 1),
            "predictor_accuracy_percent": round(100 * max(0.0, 1 - float(guess_error)), 1),
        }

    def save(self, path, score):
        # Saves both networks and their running averages, so learning can continue later
        data = {"score": np.array(score)}
        for name, net in (("driver", self.driver), ("predictor", self.predictor)):
            for i, values in enumerate(net.weights + net.bias):
                data[f"{name}_{i}"] = values
                data[f"{name}_average_{i}"] = net.adam[1][i]
                data[f"{name}_spread_{i}"] = net.adam[2][i]
            data[f"{name}_steps"] = np.array(net.adam[0])
        np.savez(path, **data)

    def load(self, path):
        with np.load(path) as data:
            for name, net in (("driver", self.driver), ("predictor", self.predictor)):
                n = len(net.weights)
                values, average, spread = [[data[f"{name}{kind}_{i}"] for i in range(2 * n)]
                                           for kind in ("", "_average", "_spread")]
                net.weights, net.bias = values[:n], values[n:]
                net.adam = [int(data[f"{name}_steps"]), average, spread]
            return float(data["score"])

def run_session(nn, weights, bias, env):
    obs, info = env.reset(seed=START)
    done = False
    total_reward = 0

    history = []

    while not done:
        action = nn.forward(obs, weights, bias)
        # a = np.random.choice(4, p=action)
        obs, reward, terminated, truncated, info = env.step(action)
        reward += info["speed"] / 10.0
        action = np.append(action, reward)
        # print(action)
        total_reward += reward
        done = terminated or truncated
        history.append([obs, action, reward])

    return total_reward

def main():
    config = CONFIG
    train_env = gym.make("racetrack-v1", config=config)
    view_env = gym.make("racetrack-v1", render_mode="human", config=config)
    input_dim = int(np.prod(train_env.observation_space.shape))
    out_dim = int(np.prod(train_env.action_space.shape))

    nn = NeuralNetwork(input_dim, out_dim, 8)
    save_path = "best.npz"
    learner_path = "learner.npz"
    learner = None
    resuming = os.path.exists(save_path)

    epoch = 0
    reward = float("-inf")
    try:
        reward = nn.load(save_path)
        print("loaded", save_path, "reward", reward)
    except FileNotFoundError:
        pass
    while epoch < 10000:
        best_weights = None
        best_bias = None
        best_score = reward
        record_by = "none"
        best_mutation = float("-inf")

        for _ in range(5):
            new_weights, new_bias = nn.mutate(0.1)
            total_reward = run_session(nn, new_weights, new_bias, train_env)
            best_mutation = max(best_mutation, total_reward)
            if total_reward > best_score:
                best_score = total_reward
                best_weights = new_weights
                best_bias = new_bias

        if best_weights is not None:
            print(epoch, " +", str(best_score - reward))
            nn.set_weights(best_weights)
            nn.set_bias(best_bias)
            reward = best_score
            nn.save(save_path, reward)
            record_by = "mutation"

        if BACKPROP_DRIVES:
            if learner is None:
                learner = BackpropLearner(nn)   # starts as a copy, then goes its own way
                learner_score = reward
                if resuming and os.path.exists(learner_path):
                    learner_score = learner.load(learner_path)
                    print("loaded", learner_path, "reward", learner_score)
            before = learner_score
            details = learner.learn(train_env)
            driver = learner.driver
            learner_score = run_session(driver, driver.weights, driver.bias, train_env)
            if learner_score > reward:
                print(epoch, " +", str(learner_score - reward), "(backprop)")
                nn.set_weights([w.copy() for w in driver.weights])
                nn.set_bias([b.copy() for b in driver.bias])
                reward = learner_score
                nn.save(save_path, reward)
                record_by = "backprop"
            learner.save(learner_path, learner_score)
            LEARNING_LOG.append({
                "round": epoch + 1,
                "record_by": record_by,
                "best_reward": round(float(reward), 1),
                "best_mutation_reward": round(float(best_mutation), 1),
                "learner_reward_before": round(float(before), 1),
                "learner_reward_after": round(float(learner_score), 1),
                **details,
            })

        run_session(nn, nn.weights, nn.bias, view_env)
        epoch += 1

    input()
    train_env.close()
    view_env.close()

if __name__ == "__main__":
    main()
