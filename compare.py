"""Did a change make the car learn better, or was it luck?

Usage:  python compare.py <file> "<version name>"
   e.g. python compare.py baseline.py "original"
        python compare.py train.py "backprop"

Trains the file from scratch many times with no window, giving every training the same
number of practice drives. Each finished car is then driven from the start it practiced
on, and from 5 starts it has never seen. The results are compared with your earlier
versions: BETTER, WORSE or CAN'T TELL.

The full test is 100 trainings of 500 drives each. For a quick look, use fewer:
    python compare.py train.py "quick look" --runs 16 --drives 200

comparison.csv   one row per version
versions/        a copy of each version's code, and its individual runs
"""
import argparse, contextlib, csv, importlib.util, os, re, shutil, sys, tempfile
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")   # many trainings run at once, so one thread each
from datetime import datetime
from multiprocessing import Pool
import gymnasium as gym
import numpy as np
from highway_env.envs.common.observation import OccupancyGridObservation
from highway_env.road.lane import StraightLane

HERE = os.path.dirname(os.path.abspath(__file__))
PRACTICED_START = 42
NEW_STARTS = range(1000, 1005)


class Finished(Exception):
    pass


def fast_road_layer(self, layer_index, lane_perception_distance=100):
    """Same result as highway-env's version, but handles all points at once."""
    me, spacing = self.observer_vehicle, np.amin(self.grid_step)
    points = []
    for ends in self.env.road.network.graph.values():
        for lanes in ends.values():
            for lane in lanes:
                origin, _ = lane.local_coordinates(me.position)
                along = np.arange(origin - lane_perception_distance,
                                  origin + lane_perception_distance,
                                  spacing).clip(0, lane.length)
                if isinstance(lane, StraightLane):
                    points.append(lane.start + along[:, None] * lane.direction)
                else:
                    angle = lane.direction * along / lane.radius + lane.start_phase
                    points.append(lane.center + lane.radius
                                  * np.column_stack([np.cos(angle), np.sin(angle)]))
    x, y = (np.concatenate(points) - me.position).T
    if self.align_to_vehicle_axes:
        c, s = np.cos(me.heading), np.sin(me.heading)
        x, y = c * x + s * y, -s * x + c * y
    i = np.floor((x - self.grid_size[0, 0]) / self.grid_step[0]).astype(int)
    j = np.floor((y - self.grid_size[1, 0]) / self.grid_step[1]).astype(int)
    ok = (i >= 0) & (i < self.grid.shape[-2]) & (j >= 0) & (j < self.grid.shape[-1])
    self.grid[layer_index, i[ok], j[ok]] = 1


class Tracker(gym.Wrapper):
    """Watches training drives and measures distance around the track."""
    drives = 0
    limit = None     # stop after this many drives

    def position(self):
        # Where the car is on the loop, from 0 to 1
        v = self.unwrapped.vehicle
        graph = self.unwrapped.road.network.graph
        sections, node = [], "a"
        while not sections or node != "a":
            nxt = next(iter(graph[node]))
            sections.append((node, graph[node][nxt][0].length))
            node = nxt
        before = 0
        for name, length in sections:
            if name == v.lane_index[0]:
                along = v.lane.local_coordinates(v.position)[0] / v.lane.length
                before += min(max(along, 0), 1) * length
                break
            before += length
        return before / sum(length for _, length in sections)

    def reset(self, **kwargs):
        if self.limit is not None and self.drives >= self.limit:
            raise Finished
        self.drives += 1
        result = self.env.reset(**kwargs)
        self.last, self.laps = self.position(), 0.0
        return result

    def step(self, action):
        result = self.env.step(action)
        now = self.position()
        self.laps += (now - self.last + 0.5) % 1 - 0.5
        self.last = now
        return result


class NoWindow:
    """Stands in for the viewing window, so no time is spent on it."""
    def __init__(self, env):
        self.obs = np.zeros(env.observation_space.shape)

    def reset(self, **kwargs):
        return self.obs, {}

    def step(self, action):
        return self.obs, 0.0, True, False, {"speed": 0.0}

    def close(self):
        pass


def load_code(path):
    spec = importlib.util.spec_from_file_location("code_under_test", path)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    return code


def load_car(code, path):
    """Rebuilds a saved car. The layer sizes are read from the file."""
    with np.load(path) as saved:
        inputs, hidden = saved["w0"].shape
        outputs = saved["w1"].shape[1]
    nn = code.NeuralNetwork(inputs, outputs, hidden)
    nn.load(path)
    return nn


def drive(nn, env, seed):
    """One drive from the given start. Returns the distance in laps."""
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(nn.forward(obs, nn.weights, nn.bias))
        done = terminated or truncated
    return env.laps


def one_run(job):
    """Trains one car. Returns its laps from the practiced start, and from new ones."""
    source, seed, drives = job
    OccupancyGridObservation.fill_road_layer_by_lanes = fast_road_layer
    code = load_code(source)
    real_make, made = gym.make, []

    def make(*args, render_mode=None, **kwargs):
        if render_mode == "human":
            return NoWindow(made[0])
        made.append(Tracker(real_make(*args, **kwargs)))
        made[0].limit = drives
        return made[0]

    np.random.seed(seed)
    gym.make = make
    try:
        # A temporary folder means no old best.npz is loaded or overwritten
        with tempfile.TemporaryDirectory() as folder, open(os.devnull, "w") as quiet:
            os.chdir(folder)
            try:
                with contextlib.redirect_stdout(quiet), contextlib.suppress(Finished):
                    code.main()
                nn = load_car(code, "best.npz")
            finally:
                os.chdir(HERE)
    finally:
        gym.make = real_make
    made[0].limit = None
    return (drive(nn, made[0], PRACTICED_START),
            float(np.mean([drive(nn, made[0], s) for s in NEW_STARTS])))


def verdict(new, old):
    """Compare two lists of distances. Returns a verdict and a win rate."""
    new, old = np.array(new), np.array(old)
    # How often a random new run beats a random old run (50% = no difference)
    diff = new[:, None] - old[None, :]
    wins = ((diff > 0) + 0.5 * (diff == 0)).mean()
    # How far from 50% luck alone usually gets (Mann-Whitney test, about 1 in 100)
    luck = 2.58 * np.sqrt((len(new) + len(old) + 1) / (12 * len(new) * len(old)))
    if abs(wins - 0.5) <= luck:
        return "CAN'T TELL (could be luck)", wins
    return ("BETTER" if wins > 0.5 else "WORSE"), wins


def main():
    parser = argparse.ArgumentParser(description="Train a file many times and compare it with earlier versions.")
    parser.add_argument("file", help="the code to test, e.g. train.py")
    parser.add_argument("name", help='a name for this version, e.g. "smaller mutations"')
    parser.add_argument("--runs", type=int, default=100, help="how many cars to train (default 100)")
    parser.add_argument("--drives", type=int, default=500, help="practice drives per car (default 500)")
    args = parser.parse_args()
    source = os.path.abspath(args.file)
    if not os.path.exists(source):
        sys.exit(f"Can't find {args.file}")

    versions = os.path.join(HERE, "versions")
    os.makedirs(versions, exist_ok=True)
    file = f"{datetime.now():%Y%m%d-%H%M%S}_" + re.sub(r"[^\w-]+", "_", args.name)
    shutil.copy(source, os.path.join(versions, file + ".py"))

    runs = []
    jobs = [(source, seed, args.drives) for seed in range(args.runs)]
    with Pool(max(1, min(args.runs, (os.cpu_count() or 3) - 2)), maxtasksperchild=1) as pool:
        for run in pool.imap_unordered(one_run, jobs):
            runs.append(run)
            print(f"\r{len(runs)}/{args.runs} cars trained", end="", flush=True)
    practiced, new = zip(*runs)
    with open(os.path.join(versions, file + ".csv"), "w", newline="") as f:
        csv.writer(f).writerows([("practiced", "new"), *runs])

    path = os.path.join(HERE, "comparison.csv")
    earlier = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            earlier = list(csv.DictReader(f))
    row = {
        "version": args.name,
        "typical_laps": round(float(np.median(practiced)), 2),
        "percent_full_lap": round(100 * float(np.mean(np.array(practiced) >= 1))),
        "typical_laps_new_starts": round(float(np.median(new)), 2),
        "runs": args.runs,
        "drives": args.drives,
        "file": file,
    }
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, row)
        if not earlier:
            writer.writeheader()
        writer.writerow(row)

    # Only versions given the same amount of practice are comparable
    earlier = [e for e in earlier if int(e["drives"]) == args.drives]
    print(f"\n\n{'version':<26}{'typical laps':>14}{'made a full lap':>17}{'laps, new starts':>18}")
    for e in earlier + [row]:
        print(f"{e['version'][:25]:<26}{e['typical_laps']:>14}{str(e['percent_full_lap']) + '%':>17}"
              f"{e['typical_laps_new_starts']:>18}")
    print()
    if not earlier:
        return print("First version saved. Later versions will be compared with it.")
    first, best = earlier[0], max(earlier, key=lambda e: float(e["typical_laps"]))
    for label, e in [("first version", first), ("best so far", best)][:1 if best is first else 2]:
        with open(os.path.join(versions, e["file"] + ".csv"), newline="") as f:
            old = list(csv.DictReader(f))
        print(f"Compared with the {label} ({e['version']}):")
        for where, laps, key in [("practiced start", practiced, "practiced"), ("new starts", new, "new")]:
            answer, wins = verdict(laps, [float(x[key]) for x in old])
            print(f"   {where:<16} {answer}. A car from this version beats one of those {wins:.0%} of the time")


if __name__ == "__main__":
    main()
