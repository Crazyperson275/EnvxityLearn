# Verifies envSet.obsFinite matches np.isfinite(obs).all() on every pass,
# including after terminals/reset (both write paths: step and reset)
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim

sim.init(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collision_meshes"), silent=True)


def makeEnv(idx):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [(sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.75)]
    env.terminals = [sim.NoTouchCondition(1), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    env.mutator = sim.CombinedMutator([
        (sim.KickoffMutator(), 0.5),
        (sim.RandomMutator(True, True, False), 0.5),
    ])
    return env


numGames = 64
envSet = sim.EnvSet([makeEnv(i) for i in range(numGames)], 8, 7, False)
rng = np.random.default_rng(0)

checks = 0
mismatches = 0
for step in range(500):
    envSet.reset()
    # Read obs the same way collect() does: after reset, before stepping
    agree = bool(envSet.obsFinite.all()) == np.isfinite(envSet.obs.copy()).all()
    checks += 1
    mismatches += not agree
    if not agree:
        print(f"step {step}: MISMATCH flag={envSet.obsFinite.all()} numpy={np.isfinite(envSet.obs).all()}")
        print("non-finite arenas:", np.flatnonzero(envSet.obsFinite == 0))
        break

    envSet.stepFirstHalf()
    actions = rng.integers(0, envSet.numActions, envSet.numPlayers)
    envSet.stepSecondHalf(actions)

print(f"{checks} passes checked, {mismatches} mismatches")
print("PASS" if mismatches == 0 else "FAIL")
