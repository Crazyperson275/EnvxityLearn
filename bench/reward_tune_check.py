# RewardAutoTuner check: weight direction, bounds, step cap, save/load, and the real
# EnvSet calls it relies on. Run with the Python313 exe from the repo root
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import main
import sim
from learn.rewardschedule import RewardAutoTuner

from learn import LearnerConfig

sim.init(LearnerConfig().collisionMeshesPath, silent=True)
envs = [main.makeEnv(i) for i in range(2)]
envSet = sim.EnvSet(envs, 4, 3, True)
start = [40] * len(envs[0].rewards)  # Fixed, main.py's weights change
tunes = {"ChainDashReward": (0.002, 5, 150)}
tuner = RewardAutoTuner(tunes, envSet, start)
name = "ChainDashReward"
assert tuner.weight[name] == 40

envSet.reset()
envSet.stepFirstHalf()
envSet.stepSecondHalf(np.zeros(envSet.numPlayers, np.int64))
assert len(tuner.sample(envSet.getLastRewards())) == 1


def run(rate, iterations):
    for _ in range(iterations):
        old = tuner.weight[name]
        report = {}
        tuner.record(report, [rate * 1000], 1000)
        tuner.onIteration(report)
        assert 5 <= tuner.weight[name] <= 150
        assert old / 1.00201 <= tuner.weight[name] <= old * 1.00201
    return tuner.weight[name]


assert run(4e-6, 3000) == 150       # Rare (today's rate): up to the cap
assert run(1e-2, 3000) == 5         # Farmed: down to the floor
assert abs(run(4e-5, 3000) - 50) < 1  # In between: pays the budget

other = RewardAutoTuner(tunes, envSet, start)
other.loadState(tuner.state())
assert other.state() == tuner.state()
print("reward auto-tune check passed")
