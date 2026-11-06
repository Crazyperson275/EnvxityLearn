# Probes how arena terminals distribute over steps (wave vs spread) with random actions
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim

sim.init(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collision_meshes"), silent=True)


def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.terminals = [sim.NoTouchCondition(15), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.2),
        (sim.RandomMutator(True, True, False), 0.4),
        (sim.RandomMutator(True, True, True), 0.4),
    ])
    return env


numGames = 1000
envSet = sim.EnvSet([makeEnv(i) for i in range(numGames)], 8, 7, False)
rng = np.random.default_rng(0)

epLen = np.zeros(numGames, np.int64)
termHistory = []
epLens = {1: [], 2: []}  # terminal type -> episode lengths
for step in range(600):
    envSet.reset()
    envSet.stepFirstHalf()
    actions = rng.integers(0, envSet.numActions, envSet.numPlayers)
    envSet.stepSecondHalf(actions)
    terms = envSet.terminals
    epLen += 1
    for t in (1, 2):
        ended = terms == t
        if ended.any():
            epLens[t].extend(epLen[ended].tolist())
    termHistory.append((terms != 0).sum())
    epLen[terms != 0] = 0

termHistory = np.array(termHistory)
print("per-step terminal counts (first 600 steps):")
print(termHistory)
print(f"\nsteps with >100 terminals: {np.flatnonzero(termHistory > 100)}")
for t, lens in epLens.items():
    if lens:
        arr = np.array(lens)
        name = {1: "goal", 2: "trunc(NoTouch)"}[t]
        print(f"{name}: n={len(arr)} mean={arr.mean():.1f} min={arr.min()} max={arr.max()} "
              f"p50={np.percentile(arr, 50):.0f} p90={np.percentile(arr, 90):.0f}")
