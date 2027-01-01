import gymnasium as gym
import highway_env
import numpy as np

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

    def backwards(self, step_history):
        # step_history = [obs, actions, reward]
        # self.history = output of each layer
        # self.weights
        # self.bias
        # reward -> actions -> hidden layer -> obs
        print(step_history[0][2])
        pass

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

def run_session(nn, weights, bias, env):
    obs, info = env.reset(seed=42)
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
    config = {
        "observation": {
            "type": "OccupancyGrid",
            "features": ["presence", "vx", "vy", "on_road"],
            "grid_size": [[-18, 18], [-18, 18]],
            "grid_step": [3, 3],
            "as_image": False,
            "align_to_vehicle_axes": True,
        },
        # "action": {
        #     "type": "ContinuousAction",
        #     "longitudinal": True,
        #     "lateral": True,
        # },
    }
    train_env = gym.make("racetrack-v1", config=config)
    view_env = gym.make("racetrack-v1", render_mode="human", config=config)
    input_dim = int(np.prod(train_env.observation_space.shape))
    out_dim = int(np.prod(train_env.action_space.shape))

    nn = NeuralNetwork(input_dim, out_dim, 8)
    save_path = "best.npz"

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

        for _ in range(5):
            new_weights, new_bias = nn.mutate(0.1)
            total_reward = run_session(nn, new_weights, new_bias, train_env)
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

        run_session(nn, nn.weights, nn.bias, view_env)
        epoch += 1

    input()
    train_env.close()
    view_env.close()

if __name__ == "__main__":
    main()
