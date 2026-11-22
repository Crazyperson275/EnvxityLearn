# Replays the AerialDistanceReward unit tests (bench/aerial_distance_test.cpp) in RocketSimVis.
#
# The tests use hand-built states, so what you see is the exact positions/touches the reward was
# graded on, not real physics. Run with the Python313 exe from the repo root, after building the
# tests with bench\build_aerial_test.bat:
#
#   python bench\aerial_test_viz.py --launch          # opens RocketSimVis, plays the two showcase dribbles
#   python bench\aerial_test_viz.py --test takeover   # any tests whose name contains "takeover"
#   python bench\aerial_test_viz.py --all --speed 0.5 # every test, half speed
#   python bench\aerial_test_viz.py --list
#   python bench\aerial_test_viz.py --launch --port 9274  # if something else (e.g. main.py) holds 9273
#
# Drawn lines:
#   - ring around each car with an active chain: radius = minSeparation; the ball has to leave
#     it between touches for the next touch to pay
#   - trail of the ball since the last touch (the segment the next touch would pay for)
#   - paid touch: vertical bar above the touch point, height proportional to the reward
#   - unpaid touch: small X at the touch point
# Every touch's verdict (and why) is printed to the console as it happens.
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "out", "aerial_distance_test.exe")
FRAMES = os.path.join(ROOT, "out", "aerial_test_frames.jsonl")
VIS = os.path.join(ROOT, "RocketSim", "rocketsim-vis", "src", "main.py")
ADDR = ["127.0.0.1", 9273]  # Port set by --port

BAR_UU_PER_REWARD = 1500  # Height of a paid-touch bar per 1.0 reward
RING_SEGMENTS = 32


def sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def mul(a, s): return [a[0] * s, a[1] * s, a[2] * s]
def length(a): return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
def norm(a):
    l = length(a)
    return [a[0] / l, a[1] / l, a[2] / l] if l > 1e-6 else [0, 0, 0]
def cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def record():
    if not os.path.exists(EXE):
        sys.exit(f"{EXE} not found, build it first: bench\\build_aerial_test.bat")
    env = dict(os.environ, AERIAL_TEST_RECORD=FRAMES)
    res = subprocess.run([EXE], env=env, capture_output=True, text=True)
    failed = [l for l in res.stdout.splitlines() if l.startswith("FAIL") or "FAIL " in l]
    print(res.stdout.strip().splitlines()[-1])
    for l in failed:
        print("  " + l)


def load():
    tests = {}  # name -> list of sims (each a list of frames), in order
    order = []
    with open(FRAMES) as f:
        for line in f:
            fr = json.loads(line)
            name = fr["test"]
            if name not in tests:
                tests[name] = {}
                order.append(name)
            tests[name].setdefault(fr["sim"], []).append(fr)
    return [(name, list(tests[name].values())) for name in order]


def car_orientation(vel, to_ball):
    # Nose along the direction of travel (or at the ball when hovering), roof up
    fwd = norm([vel[0], vel[1], 0]) if math.hypot(vel[0], vel[1]) > 50 else norm([to_ball[0], to_ball[1], 0])
    if fwd == [0, 0, 0]:
        fwd = [0, 1, 0]
    right = norm(cross(fwd, [0, 0, 1]))
    up = cross(right, fwd)
    return fwd, right, up


def ring(center, radius, axis_a, axis_b):
    pts = [add(center, add(mul(axis_a, math.cos(t) * radius), mul(axis_b, math.sin(t) * radius)))
           for t in (2 * math.pi * i / RING_SEGMENTS for i in range(RING_SEGMENTS + 1))]
    return [{"start": pts[i], "end": pts[i + 1]} for i in range(RING_SEGMENTS)]


def x_mark(p, s=60):
    return [{"start": add(p, [-s, 0, -s]), "end": add(p, [s, 0, s])},
            {"start": add(p, [-s, 0, s]), "end": add(p, [s, 0, -s])},
            {"start": add(p, [0, -s, -s]), "end": add(p, [0, s, s])}]


def bar(p, reward):
    h = max(40, reward * BAR_UU_PER_REWARD)
    top = add(p, [0, 0, h])
    return [{"start": p, "end": top},
            {"start": add(top, [-50, 0, 0]), "end": add(top, [50, 0, 0])},
            {"start": add(top, [0, -50, 0]), "end": add(top, [0, 50, 0])}]


def play_sim(sock, frames, speed, label):
    dt = frames[0]["dt"]
    min_gap, min_sep = frames[0]["minGap"], frames[0]["minSep"]
    marks = []            # Persistent touch markers for this sim
    trail = []            # Ball positions since the last touch
    prev = None
    total = {}
    unpaid = {}           # car id -> [count, start time, label] of a run of unpaid touches

    def flush_unpaid(car_id):
        run = unpaid.pop(car_id, None)
        if run and run[0] > 1:
            print(f"  t={run[1]:5.2f}s  {run[2]}: ...{run[0]} unpaid touches in a row "
                  f"over {(step - 1) * dt - run[1]:.2f}s (ball glued to the car)")

    next_t = time.perf_counter()
    for step, fr in enumerate(frames):
        ball = fr["ball"]
        ball_vel = mul(sub(ball, prev["ball"]), 1 / dt) if prev else [0, 0, 0]
        touchers = [c for c in fr["cars"] if c["touched"]]
        lines = []
        cars = []
        t = step * dt
        for i, c in enumerate(fr["cars"]):
            pc = prev["cars"][i] if prev else None
            vel = mul(sub(c["pos"], pc["pos"]), 1 / dt) if pc else [0, 0, 0]
            fwd, right, up = car_orientation(vel, sub(ball, c["pos"]))
            cars.append({
                "car_id": c["id"], "team_num": c["team"],
                "phys": {"pos": c["pos"], "vel": vel, "ang_vel": [0, 0, 0], "forward": fwd, "up": up},
                "boost_amount": 100, "on_ground": c["pos"][2] < 30, "is_demoed": False,
            })
            total[c["id"]] = total.get(c["id"], 0) + c["reward"]
            who = f"{'Blue' if c['team'] == 0 else 'Orange'} {c['id']}"
            was_active = pc["active"] if pc else False

            if c["touched"]:
                if c["pos"][2] < 256:
                    msg = "ground touch, no chain"
                elif not was_active or len(touchers) > 1:
                    why = "shared touch" if len(touchers) > 1 and was_active else "first air touch"
                    msg = f"CHAIN START +{c['reward']:.3f} (height reward, {why})"
                elif c["reward"] > 0:
                    msg = (f"PAID +{c['reward']:.3f}  (ball free {c['lastGap']:.2f}s >= {min_gap:.2f}, "
                           f"got {c['lastSep']:.0f}uu away >= {min_sep:.0f})")
                else:
                    reasons = []
                    if c["lastGap"] < min_gap:
                        reasons.append(f"ball free only {c['lastGap']:.2f}s < {min_gap:.2f}")
                    if c["lastSep"] < min_sep:
                        reasons.append(f"ball only {c['lastSep']:.0f}uu away < {min_sep:.0f}")
                    msg = "no pay (" + (", ".join(reasons) or "ball moved toward own goal") + ")"
                    if c["id"] in unpaid:
                        # Glued: collapse the run of unpaid touches into one summary line
                        unpaid[c["id"]][0] += 1
                        msg = None
                    else:
                        unpaid[c["id"]] = [1, t, who]
                        marks += x_mark(ball)
                if msg:
                    if not msg.startswith("no pay"):
                        flush_unpaid(c["id"])
                        if c["reward"] > 0:
                            marks += bar(ball, c["reward"])
                    print(f"  t={t:5.2f}s  {who}: {msg}")
            elif was_active and not c["active"]:
                flush_unpaid(c["id"])
                reason = "landed" if c["pos"][2] < 256 else "another car touched the ball"
                print(f"  t={t:5.2f}s  {who}: chain ended ({reason})")

            if c["active"]:
                travel = norm([vel[0], vel[1], 0]) if math.hypot(vel[0], vel[1]) > 50 else [0, 1, 0]
                lines += ring(c["pos"], min_sep, travel, [0, 0, 1])

        if touchers:
            trail = [ball]
        else:
            trail.append(ball)
        lines += [{"start": trail[i], "end": trail[i + 1]} for i in range(len(trail) - 1)]
        lines += marks

        packet = {
            "gamemode": "soccar",
            "ball_phys": {"pos": ball, "vel": ball_vel, "ang_vel": [0, 0, 0]},
            "cars": cars,
            "render": {"lines": lines[:0x2000]},
        }
        sock.sendto(json.dumps(packet).encode(), tuple(ADDR))
        prev = fr
        next_t += dt / speed
        time.sleep(max(0, next_t - time.perf_counter()))

    step = len(frames)
    for car_id in list(unpaid):
        flush_unpaid(car_id)
    totals = ", ".join(f"car {k}: {v:+.3f}" for k, v in total.items())
    print(f"  total reward: {totals}")
    return prev, marks


def hold(sock, frame, marks, seconds):
    # Keep the last frame (and its markers) on screen for a moment
    packet = {
        "gamemode": "soccar",
        "ball_phys": {"pos": frame["ball"], "vel": [0, 0, 0], "ang_vel": [0, 0, 0]},
        "cars": [{"car_id": c["id"], "team_num": c["team"],
                  "phys": {"pos": c["pos"], "vel": [0, 0, 0], "ang_vel": [0, 0, 0]},
                  "boost_amount": 100, "on_ground": c["pos"][2] < 30, "is_demoed": False} for c in frame["cars"]],
        "render": {"lines": marks[:0x2000]},
    }
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        sock.sendto(json.dumps(packet).encode(), tuple(ADDR))
        time.sleep(1 / 30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="showcase", help="play tests whose name contains this (default: showcase)")
    ap.add_argument("--all", action="store_true", help="play every test")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
    ap.add_argument("--loop", action="store_true", help="repeat until Ctrl+C")
    ap.add_argument("--launch", action="store_true", help="start RocketSimVis first")
    ap.add_argument("--list", action="store_true", help="list the tests and exit")
    ap.add_argument("--port", type=int, default=9273, help="RocketSimVis UDP port (default 9273)")
    args = ap.parse_args()
    ADDR[1] = args.port
    sys.stdout.reconfigure(line_buffering=True)  # Touch log stays in sync even when piped

    record()
    tests = load()
    if args.list:
        for name, sims in tests:
            print(f"  {name}  ({sum(len(s) for s in sims)} steps)")
        return
    chosen = tests if args.all else [(n, s) for n, s in tests if args.test.lower() in n.lower()]
    if not chosen:
        sys.exit(f"no test matches '{args.test}', try --list")

    if args.launch:
        subprocess.Popen([sys.executable, VIS], cwd=os.path.dirname(VIS), env=dict(os.environ, RSVIS_PORT=str(args.port)))
        print("Waiting for RocketSimVis to open...")
        time.sleep(6)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        while True:
            for name, sims in chosen:
                for i, frames in enumerate(sims):
                    part = f" (part {i + 1}/{len(sims)})" if len(sims) > 1 else ""
                    print(f"\n== {name}{part}: {len(frames)} steps")
                    last, marks = play_sim(sock, frames, args.speed, name)
                    hold(sock, last, marks, 2.0)
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
