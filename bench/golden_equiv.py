# Golden-master check of the C++ game side, for refactors that must not change behaviour.
# Run with the Python313 exe:
#   python bench/golden_equiv.py --save out/golden_base.npz      (with the reference _sim)
#   python bench/golden_equiv.py --compare out/golden_base.npz   (after rebuilding)
# Kickoff spawns come from an RNG that can't be seeded, so every config makes many games,
# keys each by its initial car positions and records the first episode of one game per key
# (a second game with the same key proves the trajectory only depends on the key). Actions
# are a deterministic function of the game's own state. Slot shuffling is off, and
# RandomMutator / FuzzedKickoffMutator are only smoke tested (unseedable on pool threads).
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sim  # noqa: E402

STEPS = 450
# name: (players per team, games, primary obs, alt obs, alt period)
CONFIGS = {
	"attn": (1, 64, lambda: sim.EnvixityOBSPadded(3, False, True, True), lambda: sim.GalactusObs(3, False), 2),
	"default": (1, 64, lambda: sim.DefaultObs(), lambda: sim.DefaultObsPadded(1), 1),
	"padded": (1, 64, lambda: sim.DefaultObsPadded(1), lambda: sim.EnvixityOBSPadded(3, False, False, True), 3),
	"advanced": (2, 256, lambda: sim.AdvancedObs(), lambda: sim.EnvixityOBSPadded(3, False, True), 1),
	"attention": (3, 128, lambda: sim.AttentionObs(3), lambda: sim.EnvixityOBSPadded(3, False), 2),
}
# 3v3 has 60 spawn orders, too many to see all of them every run: compare the shared ones
PARTIAL = {"attention"}


def makeRewards():
	plain = [sim.PlayerGoalReward, sim.AssistReward, sim.ShotReward, sim.ShotPassReward, sim.SaveReward,
			 sim.BumpReward, sim.BumpedPenalty, sim.DemoReward, sim.DemoedPenalty, sim.VelocityPlayerToBallReward,
			 sim.FaceBallReward, sim.EnergyReward, sim.AirTouchReward, sim.KickoffProximityReward, sim.TouchBallReward,
			 sim.SpeedReward, sim.WavedashReward, sim.WalldashReward, sim.PickupBoostReward, sim.AirReward,
			 sim.TouchAccelReward]
	rewards = [r() for r in plain]
	rewards += [
		sim.GoalReward(), sim.GoalReward(-0.5), sim.VelocityReward(), sim.VelocityReward(True),
		sim.VelocityBallToGoalReward(), sim.VelocityBallToGoalReward(True), sim.SaveBoostReward(),
		sim.StrongTouchReward(), sim.ChainDashReward(), sim.AerialDistanceReward(1, 2, 0.0, 0.0),
		sim.PossessionReward(), sim.PossessionReward(2),
		sim.ZeroSumReward(sim.PossessionReward(2), 0.3), sim.ZeroSumReward(sim.StrongTouchReward(), 1, 1),
		sim.ZeroSumReward(sim.ChainDashReward(0.8), 0.5, 0.7), sim.ZeroSumReward(sim.AerialDistanceReward(1, 1), 0),
	]
	return [(r, 0.1 + 0.01 * i) for i, r in enumerate(rewards)]


def makeEnv(ppt, obs, mutator=None):
	env = sim.Env(sim.GameMode.soccar, playersPerTeam=ppt)
	env.rewards = makeRewards()
	env.terminals = [sim.NoTouchCondition(9), sim.TimeoutCondition(13), sim.GoalScoreCondition()]
	env.obsBuilder = obs
	env.actionParser = sim.LookupTableAction()
	env.mutator = mutator or sim.KickoffMutator()
	return env


# The lookup table as the sim applies it, read back from the cars' controls
def readActionTable():
	envSet = sim.EnvSet([makeEnv(1, sim.AdvancedObs())], numThreads=1)
	table = []
	for i in range(envSet.numActions):
		envSet.stepFirstHalf()
		envSet.stepSecondHalf(np.full(envSet.numPlayers, i, np.int32))
		c = envSet.getRenderState(0)["cars"][0]["controls"]
		table.append([c[k] for k in ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")])
	return np.array(table, np.float32)


# Chases the ball, with scripted pseudo-random bursts (jumps, flips, air actions)
def pickAction(table, render, player, mask, step):
	car = render["cars"][player]
	h = (step // 4 * 2654435761 + player * 40503 + 12345) & 0xFFFFFFFF
	h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
	avail = np.flatnonzero(mask)
	# Orange mostly idles every so often, so blue gets open goals
	if car["team_num"] == 1 and 150 < step % 400 < 330:
		return int(avail[0])
	if step > 40 and h % 7 < 2:
		return int(avail[(h >> 8) % len(avail)])
	phys = car["phys"]
	to = np.subtract(render["ball_phys"]["pos"], phys["pos"])
	side = float(np.dot(to, phys["right"]))
	steer = 0 if abs(side) < 60 else np.sign(side)
	jump = float(to[2] > 150 and step % 5 < 2)
	want = np.array([1, steer, -jump, steer if not jump else 0, 0, jump, 1, 0], np.float32)
	score = np.abs(table[avail] - want) @ np.array([3, 2, 1, 2, 1, 4, 2, 1], np.float32)
	return int(avail[np.argmin(score)])


def runConfig(name, table, out):
	ppt, games, obs, altObs, period = CONFIGS[name]
	envSet = sim.EnvSet([makeEnv(ppt, obs()) for _ in range(games)], tickSkip=4, actionDelay=3,
						ballPredTicks=0, vizRewards=True, numThreads=1)
	n = 2 * ppt
	altPlayers = [p for p in range(envSet.numPlayers) if p % n != 1]
	envSet.setAltObs(altObs(), altPlayers, period)

	out[f"{name}/meta"] = np.array([repr((envSet.obsVersion, envSet.actionTableHash, envSet.obsSize,
		envSet.numActions, envSet.obsQuerySize, envSet.obsTokenSize, list(envSet.rewardNames),
		envSet.tickSkip, envSet.actionDelay))])

	pos = envSet.getStats()["pos"].reshape(games, -1)
	byKey = {}
	for g in range(games):
		byKey.setdefault(pos[g].round(1).tobytes().hex(), []).append(g)
	tracked = {g: key for key, ids in byKey.items() for g in ids[:2]}
	records = {g: {} for g in tracked}
	live = set(tracked)
	wasDemoed = {g: np.zeros(n, bool) for g in tracked}

	def record(g, field, value):
		records[g].setdefault(field, []).append(np.array(value))

	def recordObs(g):
		s = slice(g * n, (g + 1) * n)
		record(g, "obs", envSet.obs[s])
		record(g, "masks", envSet.actionMasks[s])
		record(g, "altObs", envSet.altObs[s])
		record(g, "obsFinite", envSet.obsFinite[g])
		record(g, "stepsSinceReset", envSet.stepsSinceReset[g])

	for g in live:
		recordObs(g)

	for step in range(STEPS):
		if not live:
			break
		envSet.reset()
		if step == 100:
			envSet.setRewardWeight(0, 3.5)
		actions = np.zeros(envSet.numPlayers, np.int32)
		for g in live:
			render = envSet.getRenderState(g)
			for p in range(n):
				actions[g * n + p] = pickAction(table, render, p, envSet.actionMasks[g * n + p], step)
		envSet.stepFirstHalf()
		envSet.stepSecondHalf(actions)

		stats = envSet.getStats()
		ballPos = envSet.getBallPos()
		last = envSet.getLastRewards()
		for g in list(live):
			s = slice(g * n, (g + 1) * n)
			demoed = stats["demoed"][s]
			# A demo respawn lands somewhere random, so the record stops just before it
			if np.any(wasDemoed[g] & ~demoed):
				live.discard(g)
				continue
			wasDemoed[g] = demoed
			recordObs(g)
			record(g, "rewards", envSet.rewards[s])
			record(g, "terminals", envSet.terminals[g])
			viz = envSet.getRewardViz(g)
			record(g, "vizRaw", viz["values"])
			record(g, "vizMixed", viz["valuesMixed"])
			record(g, "vizDebug", [v for pairs in viz["debug"] for _, v in pairs])
			record(g, "vizInfo", repr((list(viz["names"]), list(viz["weights"]), list(viz["zeroSum"]),
									   [[k for k, _ in pairs] for pairs in viz["debug"]])))
			# The saved reward is one random player's raw value
			assert np.all((viz["values"] == last[g][:, None]).any(axis=1)), "getLastRewards isn't any player's value"
			for field in stats:
				if field == "game":
					assert np.all(stats[field][s] == g)
				elif field in ("ballPos", "ballVel", "goalScored", "padActive"):
					record(g, field, stats[field][g])
				else:
					record(g, field, stats[field][s])
			assert np.array_equal(ballPos[g], stats["ballPos"][g])
			if step % 10 == 0:
				render = envSet.getRenderState(g)
				for car in render["cars"]:
					del car["car_id"]
				record(g, "render", repr(render))
				pred = envSet.getBallPred(g)
				record(g, "predPos", pred["pos"])
				record(g, "predVel", pred["vel"])
			if envSet.terminals[g]:
				live.discard(g)

	for key, ids in byKey.items():
		first = {f: np.stack(v) for f, v in records[ids[0]].items()}
		if len(ids) > 1:
			for f, v in records[ids[1]].items():
				# getBallPred's reuse counters aside, the same spawn must replay exactly
				assert np.array_equal(first[f], np.stack(v)), f"{name}: same spawn, different '{f}' (not deterministic)"
		for f, v in first.items():
			out[f"{name}/{key}/{f}"] = v
	return byKey


def summarize(out):
	total = lambda field: sum(float(np.sum(v)) for k, v in out.items() if k.endswith("/" + field))
	names = None
	active = None
	for k, v in out.items():
		if k.endswith("/vizRaw"):
			a = (v != 0).any(axis=(0, 2))
			active = a if active is None else active | a
		elif k.endswith("/vizInfo") and names is None:
			names = eval(str(v[0]))[0]
	terms = sorted({int(t) for k, v in out.items() if k.endswith("/terminals") for t in v})
	print(f"coverage: {int(total('touched'))} touch steps, {int(total('goalScored'))} goals, {int(total('bump'))} bumps, "
		  f"{int(total('demo'))} demos, terminal types {terms}")
	print("rewards never nonzero:", [f"{i}:{names[i]}" for i in np.flatnonzero(~active)])


def smokeMutators():
	for mutator in (sim.FuzzedKickoffMutator(), sim.RandomMutator(True, True, False),
					sim.CombinedMutator([(sim.KickoffMutator(), 0.5), (sim.RandomMutator(False, False, True), 0.5)])):
		envSet = sim.EnvSet([makeEnv(1, sim.AdvancedObs(), mutator)], numThreads=1)
		envSet.stepFirstHalf()
		envSet.stepSecondHalf(np.zeros(envSet.numPlayers, np.int32))
		assert np.isfinite(envSet.obs).all()


def main():
	parser = argparse.ArgumentParser()
	group = parser.add_mutually_exclusive_group(required=True)
	group.add_argument("--save")
	group.add_argument("--compare")
	args = parser.parse_args()
	path = os.path.abspath(args.save or args.compare)

	os.chdir(ROOT)
	sim.init("collision_meshes", silent=True)
	table = readActionTable()
	out = {"actionTable": table}
	keys = {name: runConfig(name, table, out) for name in CONFIGS}
	smokeMutators()
	for name, byKey in keys.items():
		steps = [len(out[f"{name}/{k}/rewards"]) for k in byKey]
		print(f"{name}: {len(byKey)} spawns, {sum(steps)} recorded game steps")
	summarize(out)

	if args.save:
		np.savez_compressed(path, **out)
		print("saved", path)
		return

	base = np.load(path)
	partial = lambda k: k.split("/")[0] in PARTIAL and not k.endswith("/meta")
	missing = [k for k in set(base.files) ^ set(out) if not partial(k)]
	shared = set(base.files) & set(out)
	for name in PARTIAL:
		assert any(k.startswith(name + "/") and k.endswith("/obs") for k in shared), f"{name}: no shared spawn"
	bad = [k for k in sorted(shared) if base[k].shape != out[k].shape or base[k].dtype != out[k].dtype
		   or base[k].tobytes() != out[k].tobytes()]
	if missing or bad:
		print(f"FAILED: {len(bad)} arrays differ, {len(missing)} only on one side")
		for k in (bad + missing)[:20]:
			print(" ", k)
		sys.exit(1)
	print(f"IDENTICAL: {len(shared)} arrays")


if __name__ == "__main__":
	main()
