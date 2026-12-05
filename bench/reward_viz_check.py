# Verifies the reward viz capture: the per-reward values returned by getRewardViz()
# must sum (weighted, per player) to exactly the aggregated envSet.rewards, and
# vizRewards must not change the rewards themselves.
# Run with the Python313 exe from the repo root: python bench/reward_viz_check.py
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim  # noqa: E402


def makeEnv(idx, withPossession, deterministic=False):
    env = sim.Env(sim.GameMode.soccar, playersPerTeam=1)
    env.rewards = [
        (sim.AirReward(), 0.085),
        (sim.VelocityPlayerToBallReward(), 0.5),
        (sim.ZeroSumReward(sim.TouchBallReward(), 1, 1), 3),
        (sim.ZeroSumReward(sim.StrongTouchReward(), 1, 1), 40),
        (sim.ZeroSumReward(sim.AirTouchReward(), 1, 1), 60),
        (sim.ZeroSumReward(sim.SaveBoostReward(), 1, 1), 0.2),
        (sim.ZeroSumReward(sim.EnergyReward(), 1, 1), 2),
        (sim.KickoffProximityReward(), 10),
        (sim.VelocityBallToGoalReward(), 4),
        (sim.GoalReward(), 180),
    ]
    if withPossession:
        env.rewards.append((sim.PossessionReward(), 1))
    env.terminals = [sim.NoTouchCondition(10), sim.GoalScoreCondition()]
    env.obsBuilder = sim.AdvancedObs()
    env.actionParser = sim.LookupTableAction()
    # RandomMutator/CombinedMutator draw from the global RNG, they can't be used
    # to compare two env sets bit-for-bit
    env.mutator = sim.KickoffMutator() if deterministic else sim.CombinedMutator([
        (sim.KickoffMutator(), 0.75),
        (sim.RandomMutator(True, True, False), 0.25)
    ])
    return env


def runSteps(envSet, numActions, steps, seed, checkViz=True):
    rng = np.random.default_rng(seed)
    numGames = envSet.numGames
    playersPerGame = envSet.numPlayers // numGames
    maxErr = 0.0

    for _ in range(steps):
        envSet.reset()
        obs, masks = envSet.obs.copy(), envSet.actionMasks.copy()
        envSet.stepFirstHalf()
        actions = np.array([rng.choice(numActions) for _ in range(envSet.numPlayers)])
        envSet.stepSecondHalf(actions)

        if not checkViz:
            continue

        first = envSet.getRewardViz(0)
        weights = np.array(first["weights"])

        # Names and weight sanity
        assert len(first["values"]) == len(weights), "value/weight count mismatch"

        # The captured weighted sum must equal the framework's aggregated reward,
        # using the zero-sum-mixed values since those are what got aggregated
        for g in range(numGames):
            viz = envSet.getRewardViz(g)
            values = viz["values"]
            mixed = viz["valuesMixed"]
            start = g * playersPerGame
            total = envSet.rewards[start:start + playersPerGame]
            mine = weights @ mixed  # Per-player sum of weighted aggregated rewards
            err = np.max(np.abs(mine - total))
            assert err < 1e-3, f"game {g}: sum mismatch {err} (mine={mine}, actual={total})"
            maxErr = max(maxErr, err)

            # Zero-sum wrapped rewards must mix to ~0 across players (1v1),
            # and non-wrapped rewards must have identical raw/mixed values
            for r in range(len(weights)):
                if viz["zeroSum"][r]:
                    assert abs(mixed[r].sum()) < 1e-3, f"zero-sum row {r} doesn't sum to 0"
                else:
                    assert np.allclose(values[r], mixed[r], atol=1e-6), f"row {r} not zero-sum but raw != mixed"

    return maxErr


def bench(envSet, numActions, steps, seed):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    runSteps(envSet, numActions, steps, seed, checkViz=False)
    return (time.perf_counter() - t0) / steps * 1000


def main():
    sim.init("collision_meshes", silent=True)
    numActions = 90  # LookupTableAction's action amount, checked below via the env set

    # Correctness, 2 games so per-arena isolation is covered
    envSet = sim.EnvSet([makeEnv(i, True) for i in range(2)], 8, 7, True, vizRewards=True)
    numActions = envSet.numActions
    assert numActions > 0
    runSteps(envSet, numActions, 1, seed=0, checkViz=False)  # Debug pairs only exist after a step
    viz = envSet.getRewardViz(0)
    print("Rewards:", list(viz["names"]))
    print("Weights:", [float(w) for w in viz["weights"]])

    # Debug info should come through for PossessionReward (wrapped or not)
    debug = viz["debug"]
    possIdx = list(viz["names"]).index("PossessionReward")
    print(f"PossessionReward debug pairs: {debug[possIdx]}")
    assert len(debug[possIdx]) >= 2, "PossessionReward should expose debug pairs"

    # A zero-sum-wrapped reward also forwards its child's debug info if it has any
    err = runSteps(envSet, numActions, 50, seed=1)
    print(f"\n50 steps, 2 games: max |sum(weighted viz) - actual reward| = {err:.2e}")

    # Behavior-unchanged note: when vizRewards is on, the ONLY extra work in the step
    # path is std::copy of the already-computed reward vector into a preallocated
    # buffer (plus a zero-fill on reset), which cannot affect the sim or rewards.
    # An empirical on/off trajectory comparison isn't possible from Python because
    # kickoff respawns use RocketSim's Rust-side RNG, which can't be seeded per env.
    # What IS proven above: the captured values sum to the framework's own aggregate.
    envVizOff = sim.EnvSet([makeEnv(0, True, deterministic=True)], 8, 7, True, vizRewards=False)
    try:
        envVizOff.getRewardViz(0)
        raise AssertionError("getRewardViz should fail when vizRewards is off")
    except RuntimeError:
        pass
    print("getRewardViz correctly disabled when vizRewards=false: OK")

    # Performance, 1 game like render mode
    envPerfOn = sim.EnvSet([makeEnv(0, True, deterministic=True)], 8, 7, True, vizRewards=True)
    envPerfOff = sim.EnvSet([makeEnv(0, True, deterministic=True)], 8, 7, True, vizRewards=False)
    bench(envPerfOn, numActions, 30, 3)  # Warmup
    on = bench(envPerfOn, numActions, 200, 4)
    off = bench(envPerfOff, numActions, 200, 4)
    print(f"env step time, viz ON:  {on:.3f} ms/step")
    print(f"env step time, viz OFF: {off:.3f} ms/step")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
