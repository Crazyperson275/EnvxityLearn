# Measures pure sim throughput (no torch/learner), mirroring main.py's env config.
# Run: python tests/bench_simstep.py [numGames] [iterations] [label]
import os
import sys
import time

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


def main():
	numGames = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
	iters = int(sys.argv[2]) if len(sys.argv) > 2 else 50
	label = sys.argv[3] if len(sys.argv) > 3 else "run"
	memWeight = sys.argv[4] if len(sys.argv) > 4 else "balanced"  # broadphase mem mode for new arenas
	stepBuffers = (sys.argv[5] if len(sys.argv) > 5 else "off") == "on"  # shared per-thread step scratch

	sim.init(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collision_meshes"), silent=True)
	sim.setMemWeightMode(memWeight)
	sim.setStepBuffersEnabled(stepBuffers)
	es = sim.EnvSet([makeEnv(i) for i in range(numGames)], 8, 7, True)
	es.reset()
	rng = np.random.default_rng(0)
	actions = rng.integers(0, es.numActions, es.numPlayers, dtype=np.int64)

	for _ in range(3):  # Warmup, also grows any lazy allocations
		es.stepFirstHalf()
		es.stepSecondHalf(actions)

	t0 = time.perf_counter()
	c0 = time.process_time()
	for _ in range(iters):
		es.stepFirstHalf()
		es.stepSecondHalf(actions)
	wall = time.perf_counter() - t0
	cpu = time.process_time() - c0

	ticks = numGames * iters * 8
	cores = os.cpu_count()
	util = cpu / wall / cores * 100
	print(f"[{label}] games={numGames} iters={iters}")
	print(f"  wall: {wall:.2f}s  cpu: {cpu:.2f}s  util: {util:.0f}% of {cores} cores")
	print(f"  throughput: {ticks / wall / 1000:.1f}k ticks/s  ({numGames * iters / wall:.0f} policy steps/s)")


main()
