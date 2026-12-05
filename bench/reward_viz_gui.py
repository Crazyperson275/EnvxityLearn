# Sends real render + reward packets to a running RocketSimVis, mimicking
# Learner.render(). Start RocketSimVis first, then run this for ~10 seconds and
# screenshot the result. Run with the Python313 exe from the repo root:
#   python bench/reward_viz_gui.py
import json
import os
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim  # noqa: E402
from reward_viz_check import makeEnv  # noqa: E402


def main():
    sim.init("collision_meshes", silent=True)
    envSet = sim.EnvSet([makeEnv(0, True)], 8, 7, True, vizRewards=True)
    numActions = envSet.numActions
    rng = np.random.default_rng(42)

    team = envSet.getStats()["team"]
    counts = [0, 0]
    playerLabels = []
    for t in team:
        counts[t] += 1
        playerLabels.append(("Blue " if t == 0 else "Orange ") + str(counts[t] - 1))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = ("127.0.0.1", 9273)
    stepTime = 8 / 120 / 1.2
    nextStep = time.perf_counter()
    episodeStep = 0

    print("Sending packets to RocketSimVis for 10s...")
    end = time.perf_counter() + 10
    while time.perf_counter() < end:
        envSet.reset()
        obs, masks = envSet.obs.copy(), envSet.actionMasks.copy()
        envSet.stepFirstHalf()
        actions = np.array([rng.choice(numActions) for _ in range(envSet.numPlayers)])
        envSet.stepSecondHalf(actions)
        terminal = bool(envSet.terminals[0] != 0)

        packet = envSet.getRenderState(0)
        viz = envSet.getRewardViz(0)
        packet["rewards"] = {
            "names": list(viz["names"]),
            "weights": [float(w) for w in viz["weights"]],
            "zeroSum": list(viz["zeroSum"]),
            "values": viz["values"].tolist(),
            "valuesMixed": viz["valuesMixed"].tolist(),
            "debug": viz["debug"],
            "totals": envSet.rewards[:len(playerLabels)].tolist(),
            "step": episodeStep,
            "terminal": terminal,
            "players": playerLabels,
        }
        sock.sendto(json.dumps(packet).encode(), addr)
        episodeStep = 0 if terminal else episodeStep + 1

        nextStep += stepTime
        time.sleep(max(0, nextStep - time.perf_counter()))
    print("Done, sent", episodeStep, "steps in the last episode")


if __name__ == "__main__":
    main()
