"""Watch a trained car drive.

Usage:  python play.py                       the included car, from the start it practiced on
        python play.py --new-starts          from starting spots it has never seen
        python play.py best.npz              a car you trained yourself
        python play.py --real-time           at real speed (the default is as fast as it can draw)

Press Ctrl+C, or close the window, to stop.
"""
import argparse, itertools, os
os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")   # lets Ctrl+C stop the program
import gymnasium as gym
from highway_env.envs.common.observation import OccupancyGridObservation
import compare, train

HERE = os.path.dirname(os.path.abspath(__file__))


def window_closed():
    raise SystemExit


def main():
    parser = argparse.ArgumentParser(description="Watch a trained car drive.")
    parser.add_argument("car", nargs="?", default=os.path.join(HERE, "trained_car.npz"),
                        help="a saved car (default: the included one)")
    parser.add_argument("--new-starts", action="store_true", help="use starts it has never practiced")
    parser.add_argument("--real-time", action="store_true", help="drive at real speed")
    parser.add_argument("--drives", type=int, default=0, help="stop after this many drives")
    args = parser.parse_args()
    if not os.path.exists(args.car):
        raise SystemExit(f"Can't find {args.car}")

    OccupancyGridObservation.fill_road_layer_by_lanes = compare.fast_road_layer
    nn = compare.load_car(train, args.car)
    env = compare.Tracker(gym.make("racetrack-v1", render_mode="human",
                                   config={**train.CONFIG, "real_time_rendering": args.real_time}))
    close, env.unwrapped.close = env.unwrapped.close, window_closed
    print("Your car is the one the window follows. Press Ctrl+C to stop.", flush=True)
    try:
        for n in itertools.count(1) if not args.drives else range(1, args.drives + 1):
            laps = compare.drive(nn, env, 5000 + n if args.new_starts else train.START)
            u = env.unwrapped
            ended = ("crashed into the other car" if u.vehicle.crashed else
                     "left the road" if not u.vehicle.on_road else "drove the full 5 minutes")
            print(f"drive {n:>3} | {laps:5.2f} laps | {u.time:5.1f} s | {ended}", flush=True)
    except (KeyboardInterrupt, SystemExit):
        print("Stopped.")
    finally:
        close()


if __name__ == "__main__":
    main()
