"""Record every drive you watch, live, and compare it with the baseline.

Usage:  python watch.py <file> "<version name>"
   e.g. python watch.py baseline.py "original"
        python watch.py train.py "smaller mutations"

Runs the file as normal, but starts from scratch each time (your best.npz is
not loaded or changed). It keeps going until you press Ctrl+C. Each drive is
printed and saved the moment it ends, so you can check the files at any time
without stopping it.

To save time, drives run without the window. Every 20 drives, the best of
those 20 is replayed in the window. Change this with SHOW_EVERY=5 (or 1 to see
every drive, or 0 for no window at all), e.g.
    SHOW_EVERY=5 python watch.py train.py "smaller mutations"

logs/<time>_<name>.csv            every watched drive
logs/<time>_<name>.py             the code that produced it
logs/<time>_<name>_best.npz       the best car's weights
results.csv                       one summary row per version (the first is what others are compared with)
results.png                       reward of each drive, one line per version

If the code uses backpropagation, there are also:
logs/<time>_<name>_learning.csv   what backpropagation did in each round
logs/<time>_<name>_loss.png       the loss, round by round
logs/<time>_<name>_learner.npz    the learner's weights

To load a saved car and keep training it, start the command with RESUME, e.g.
    RESUME=logs/<time>_<name>_best.npz python watch.py train.py "v1 continued"
"""
import csv, importlib.util, os, re, shutil, sys, tempfile, time
os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")   # lets Ctrl+C stop the program
from datetime import datetime
import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")   # draw the chart to a file, without opening a window
import matplotlib.pyplot as plt
from highway_env.envs.common.observation import OccupancyGridObservation
import compare

RUNS = int(os.environ.get("RUNS", 0))   # 0 = no limit
SHOW_EVERY = int(os.environ.get("SHOW_EVERY", 20))   # 0 = never show the window
RESUME = os.environ.get("RESUME", "")   # a saved ..._best.npz to continue from
CHECKPOINTS = [25, 50, 100, 250, 500, 1000]
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
SUMMARY = os.path.join(HERE, "results.csv")
FIELDS = (["version", "date", "runs", "best_reward", "laps_of_best",
           "first_full_lap_at_run", "most_laps"]
          + [f"reward_at_run_{n}" for n in CHECKPOINTS]
          + [f"laps_at_run_{n}" for n in CHECKPOINTS] + ["minutes", "log"])


def read_summary():
    """The versions recorded so far. Moves aside a results.csv in an older format."""
    if not os.path.exists(SUMMARY):
        return []
    with open(SUMMARY, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames != FIELDS:
        n, old = 1, os.path.join(HERE, "results_old.csv")
        while os.path.exists(old):
            n += 1
            old = os.path.join(HERE, f"results_old{n}.csv")
        os.replace(SUMMARY, old)
        print(f"(an older results.csv was renamed to {os.path.basename(old)})")
        return []
    return rows


def read_log(log):
    path = os.path.join(LOGS, log + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        # Older logs don't count practice drives, but always used 5 per run
        return [(float(r["reward"]), float(r["laps"]),
                 int(r.get("practice_drives") or 5 * int(r["run"]))) for r in csv.DictReader(f)]


def summarize(name, date, log, rows):
    best = max(rows, key=lambda r: r[1])
    summary = {
        "version": name,
        "date": date,
        "runs": len(rows),
        "best_reward": best[1],
        "laps_of_best": best[2],
        "first_full_lap_at_run": next((r[0] for r in rows if r[2] >= 1), "none yet"),
        "most_laps": max(r[2] for r in rows),
    }
    for n in CHECKPOINTS:
        summary[f"reward_at_run_{n}"] = rows[n - 1][1] if len(rows) >= n else ""
    for n in CHECKPOINTS:
        summary[f"laps_at_run_{n}"] = rows[n - 1][2] if len(rows) >= n else ""
    summary["minutes"] = rows[-1][5]
    summary["log"] = log
    return summary


def save_summary(summary):
    """Adds this version's row to results.csv, or updates it in place."""
    rows = [r for r in read_summary() if r["log"] != summary["log"]] + [summary]
    with open(SUMMARY, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def draw_chart():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for v in read_summary():
        drives = read_log(v["log"])
        if drives:
            ax.step([d[2] for d in drives], [d[0] for d in drives], where="post",
                    linewidth=2, label=f"{v['version']} ({v['date']})")
    ax.axhline(330, color="grey", linestyle=":", linewidth=1)
    ax.text(1, 335, "about 1 lap", color="grey", fontsize=9)
    ax.set_xlabel("Practice drives so far")
    ax.set_ylabel("Reward")
    ax.set_title("Reward of each watched drive")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results.png"), dpi=120)
    plt.close(fig)


def draw_loss(rounds, path):
    """The learner's score and both losses, one panel each."""
    ink, muted, blue = "#0b0b0b", "#8a8a8a", "#257de0"
    x = [r["round"] for r in rounds]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].step(x, [r["best_reward"] for r in rounds], where="post", color=muted,
                 linewidth=2, label="Best car")
    axes[0].plot(x, [r["learner_reward_after"] for r in rounds], color=blue,
                 linewidth=1.5, label="Learner")
    axes[0].set_title("Reward (higher is better)", loc="left", color=ink)
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].plot(x, [r["predictor_loss"] for r in rounds], color=blue, linewidth=1.5)
    axes[1].set_title("Predictor loss: how wrong its guesses of coming reward are", loc="left", color=ink)
    axes[1].set_ylim(bottom=0)
    axes[2].plot(x, [r["driver_loss"] for r in rounds], color=blue, linewidth=1.5)
    axes[2].set_title("Driver loss: below 0 means good steering is becoming more likely",
                      loc="left", color=ink)
    axes[2].axhline(0, color="#c2c2c2", linewidth=1)
    axes[2].set_xlabel("Round")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e7e7e7")
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


class PracticeCounter(gym.Wrapper):
    """Wraps the practice environment and counts its drives."""
    drives = 0

    def reset(self, **kwargs):
        self.drives += 1
        return self.env.reset(**kwargs)


class Recorder(compare.Tracker):
    """Wraps the window's environment and records each drive as it ends."""

    def __init__(self, env, name, log, baseline, viewer, practice, learning):
        super().__init__(env)
        self.practice = practice      # counts the practice drives
        self.learning = learning      # the code's LEARNING_LOG, if it has one
        self.learning_saved = 0
        self.copied = {}              # when each weights file was last copied
        self.viewer = viewer          # a second copy of the track, with the window
        self.batch_best = None        # the best drive since the window last showed one
        self.name, self.log, self.baseline = name, log, baseline
        self.date = f"{datetime.now():%Y-%m-%d %H:%M}"
        self.rows, self.started = [], time.time()
        self.file = open(os.path.join(LOGS, log + ".csv"), "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["run", "reward", "laps", "seconds", "ended_by", "minutes_in",
                              "practice_drives"])
        self.file.flush()

    def reset(self, **kwargs):
        self.reward, self.actions, self.seed = 0.0, [], kwargs.get("seed")
        return super().reset(**kwargs)

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        result = super().step(action)
        _, reward, terminated, truncated, info = result
        self.reward += reward + info["speed"] / 10.0   # same score as baseline.py
        if terminated or truncated:
            self.record("crashed into car" if self.unwrapped.vehicle.crashed else
                        "left road" if not self.unwrapped.vehicle.on_road else
                        "drove full 5 min")
            if len(self.rows) == RUNS:
                raise compare.Finished
        return result

    def record(self, ended):
        run = len(self.rows) + 1
        row = [run, round(self.reward, 1), round(self.laps, 2),
               round(float(self.unwrapped.time), 1), ended,
               round((time.time() - self.started) / 60, 1), self.practice.drives]
        changed = not self.rows or row[1] != self.rows[-1][1]
        if self.batch_best is None or row[1] >= self.batch_best["reward"]:
            self.batch_best = {"run": run, "reward": row[1], "seed": self.seed,
                               "actions": self.actions}
        self.rows.append(row)
        self.writer.writerow(row)
        self.file.flush()

        line = f"run {run:>4} | reward {row[1]:>7.1f} | {row[2]:>5.2f} laps | {row[3]:>5.1f} s | {ended:<16}"
        if self.baseline is None:
            line += " || (this is the baseline)"
        elif row[6] <= self.baseline["drives"][-1][2]:
            # Compare after the same amount of practice, not the same number of runs
            b_reward, b_laps, b_practice = next(
                (d for d in reversed(self.baseline["drives"]) if d[2] <= row[6]),
                self.baseline["drives"][0])
            gap = row[1] - b_reward
            verdict = "AHEAD" if gap > 0.5 else "BEHIND" if gap < -0.5 else "LEVEL"
            line += (f" || baseline after {b_practice} practice drives: {b_reward:.1f}, "
                     f"{b_laps:.2f} laps -> {verdict}")
        else:
            line += (f" || (baseline stopped after {self.baseline['drives'][-1][2]} "
                     f"practice drives; this has had {row[6]})")
        print(line, flush=True)

        if row[2] >= 1 and all(r[2] < 1 for r in self.rows[:-1]):
            msg = f"*** first full lap at run {run}, after {row[6]} practice drives"
            if self.baseline is not None:
                b_first = next((d[2] for d in self.baseline["drives"] if d[1] >= 1), None)
                msg += (f" (baseline: after {b_first})" if b_first else
                        f" (baseline: none in {self.baseline['drives'][-1][2]} practice drives)")
            print(msg, flush=True)

        save_summary(summarize(self.name, self.date, self.log, self.rows))
        if changed:
            draw_chart()
        self.save_weights()
        self.save_learning(redraw=run % 5 == 0)
        if self.viewer is not None and run % SHOW_EVERY == 0:
            self.show_batch_best(run)

    def save_weights(self):
        """Keeps a copy of the weights the code has saved, in the logs folder."""
        for file, ending in (("best.npz", "_best.npz"), ("learner.npz", "_learner.npz")):
            if os.path.exists(file) and os.stat(file).st_mtime_ns != self.copied.get(file):
                self.copied[file] = os.stat(file).st_mtime_ns
                shutil.copy(file, os.path.join(LOGS, self.log + ending))

    def save_learning(self, redraw):
        """Writes down what backpropagation did, and redraws the loss."""
        if not self.learning:
            return
        with open(os.path.join(LOGS, self.log + "_learning.csv"), "a", newline="") as f:
            writer = csv.DictWriter(f, self.learning[0])
            if self.learning_saved == 0:
                writer.writeheader()
            writer.writerows(self.learning[self.learning_saved:])
            self.learning_saved = len(self.learning)
        if redraw:
            draw_loss(self.learning, os.path.join(LOGS, self.log + "_loss.png"))

    def show_batch_best(self, run):
        """Replays the best drive of the last SHOW_EVERY in the window."""
        best, self.batch_best = self.batch_best, None
        print(f"    [window: replaying run {best['run']}, reward {best['reward']:.1f}, "
              f"the best of runs {run - SHOW_EVERY + 1}-{run}]", flush=True)
        self.viewer.reset(seed=best["seed"])
        replayed = 0.0
        for action in best["actions"]:
            _, reward, terminated, truncated, info = self.viewer.step(action)
            replayed += reward + info["speed"] / 10.0
            if terminated or truncated:
                break
        if abs(replayed - best["reward"]) > 0.1:
            print(f"    (note: the replay scored {replayed:.1f}, not {best['reward']:.1f})",
                  flush=True)


def main():
    if len(sys.argv) != 3 or not sys.argv[1].endswith(".py"):
        sys.exit('Give the file and a version name, e.g.\n'
                 '  python watch.py train.py "smaller mutations"')
    source, name = os.path.abspath(sys.argv[1]), sys.argv[2]
    if not os.path.exists(source):
        sys.exit(f"Can't find {sys.argv[1]}")
    resume = os.path.abspath(RESUME) if RESUME else None
    if resume and not (resume.endswith("_best.npz") and os.path.exists(resume)):
        sys.exit(f"RESUME should be a saved ..._best.npz file. Can't use {RESUME}")
    os.makedirs(LOGS, exist_ok=True)
    log = f"{datetime.now():%Y%m%d-%H%M%S}_" + re.sub(r"[^\w-]+", "_", name)
    shutil.copy(source, os.path.join(LOGS, log + ".py"))   # the exact code that was run

    versions = read_summary()
    baseline = None
    if versions:
        baseline = {"name": versions[0]["version"], "drives": read_log(versions[0]["log"])}
        if not baseline["drives"]:
            sys.exit(f"The baseline's log is missing or empty: logs/{versions[0]['log']}.csv")
        print(f"Comparing with the baseline: {baseline['name']} "
              f"({len(baseline['drives'])} drives recorded)")
    if resume:
        print(f"Continuing from {os.path.basename(resume)}. It has already practiced, so "
              "AHEAD and BEHIND aren't a fair comparison.")
    print("Press Ctrl+C to stop. Everything is saved after each drive.")
    if SHOW_EVERY:
        print(f"The window shows the best of every {SHOW_EVERY} drives.\n")
    else:
        print("The window is off.\n")

    # Faster practice drives; checked to give exactly the same observations
    OccupancyGridObservation.fill_road_layer_by_lanes = compare.fast_road_layer
    real_make, made = gym.make, []

    def make(*args, **kwargs):
        if kwargs.get("render_mode") == "human":
            # The watched drive runs without a window; the best ones are replayed
            viewer = real_make(*args, **kwargs) if SHOW_EVERY else None
            kwargs.pop("render_mode")
            practice = next(e for e in made if isinstance(e, PracticeCounter))
            env = Recorder(real_make(*args, **kwargs), name, log, baseline, viewer,
                           practice, getattr(code, "LEARNING_LOG", None))
            made.extend([e for e in (viewer, env) if e is not None])
        else:
            env = PracticeCounter(real_make(*args, **kwargs))
            made.append(env)
        return env

    sys.path.insert(0, os.path.dirname(source))
    spec = importlib.util.spec_from_file_location("code_under_test", source)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    gym.make = make
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)   # an empty folder, so no old best.npz is loaded
        if resume:
            shutil.copy(resume, "best.npz")
            learner = resume.replace("_best.npz", "_learner.npz")
            if os.path.exists(learner):
                shutil.copy(learner, "learner.npz")
        try:
            code.main()
        except (compare.Finished, KeyboardInterrupt, SystemExit):
            pass
        finally:
            os.chdir(HERE)
            gym.make = real_make
            for env in made:
                env.close()

    recorder = next((e for e in made if isinstance(e, Recorder)), None)
    if not recorder or not recorder.rows:
        sys.exit("\nNo drives finished, so nothing was saved.")
    recorder.file.close()
    draw_chart()
    if recorder.learning:
        draw_loss(recorder.learning, os.path.join(LOGS, log + "_loss.png"))
    summary = summarize(name, recorder.date, log, recorder.rows)
    print(f"\nStopped after {len(recorder.rows)} drives. Saved in results.csv, "
          f"results.png and logs/{log}.csv")
    for key in ["best_reward", "laps_of_best", "first_full_lap_at_run", "minutes"]:
        print(f"  {key}: {summary[key]}")


if __name__ == "__main__":
    main()
