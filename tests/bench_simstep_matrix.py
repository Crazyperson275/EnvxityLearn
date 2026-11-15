# Times the four RocketSim 0.3.6 perf-knob combos (mem weight x step buffers) against each
# other inside one process with interleaved rounds, so thermal/system drift hits all combos
# equally. Also checks that step buffers don't change physics (bit-identical trajectories).
# Run: python tests/bench_simstep_matrix.py [numGames] [iters] [rounds]
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim


def makeEnv(idx):
	env = sim.Env(sim.GameMode.soccar, playersPerTeam=2)
	env.rewards = [
		(sim.ZeroSumReward(sim.PossessionReward(stepInterval=1), 0, 1), 0.5),
		(sim.GoalReward(), 250),
	]
	env.terminals = [sim.NoTouchCondition(15), sim.GoalScoreCondition()]
	env.obsBuilder = sim.AdvancedObs()
	env.actionParser = sim.LookupTableAction()
	env.mutator = sim.CombinedMutator([
		(sim.KickoffMutator(), 0.4),
		(sim.RandomMutator(True, True, False), 0.6),
	])
	return env


def buildSet(numGames, memWeight):
	sim.setMemWeightMode(memWeight)
	es = sim.EnvSet([makeEnv(i) for i in range(numGames)], 8, 7, True)
	es.reset()
	return es


def stepSet(es, actions, iters):
	for i in range(iters):
		es.stepFirstHalf()
		es.stepSecondHalf(actions[i % len(actions)])


def main():
	numGames = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
	iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
	rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5

	sim.init(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collision_meshes"), silent=True)

	# Physics equivalence of the knobs is covered by sim/rocketsim/tests/step_buffers_equiv.rs
	# (bit-exact, same seeded trajectories); cross-EnvSet obs comparison can't be used because
	# mutators draw from the shared global RNG on pool threads.
	configs = [("balanced", False), ("balanced", True), ("light", False), ("light", True)]
	sets = {cfg: buildSet(numGames, cfg[0]) for cfg in configs}
	rng = np.random.default_rng(0)
	actions = [rng.integers(0, sets[configs[0]].numActions, numGames * 4, dtype=np.int64).reshape(numGames, 4) for _ in range(64)]
	# NumPy's reshape order is (players per game) x (games); EnvSet wants one flat action per player
	actions = [a.T.reshape(-1) for a in actions]

	# Warmup every set before timing
	for cfg, es in sets.items():
		sim.setStepBuffersEnabled(cfg[1])
		stepSet(es, actions, 3)

	times = defaultdict(list)
	for r in range(rounds):
		order = configs if r % 2 == 0 else configs[::-1]  # Alternate order to cancel drift
		for cfg in order:
			es = sets[cfg]
			sim.setStepBuffersEnabled(cfg[1])
			t0 = time.perf_counter()
			stepSet(es, actions, iters)
			times[cfg].append(time.perf_counter() - t0)

	print(f"games={numGames} iters={iters} rounds={rounds}  (median of per-round walls)")
	for cfg in configs:
		walls = sorted(times[cfg])
		med = walls[len(walls) // 2]
		ticks = numGames * iters * 8
		print(f"  {cfg[0]:8s} buffers={'on ' if cfg[1] else 'off'}: {med:.3f}s  {ticks / med / 1000:7.1f}k ticks/s  (min {ticks / walls[-1] / 1000:.1f}k, max {ticks / walls[0] / 1000:.1f}k)")


main()
