# Checks EnvixityOBSPadded's flat and attention layouts. Run with the Python313 exe.
# Every comparison is on the same states (one env, the reference built as its alt obs):
# the env's RNG is seeded per pool thread from the clock, so two runs never match.
#   - flat ballPred=True is the flat :1 obs + a 45-float tail
#   - attention: sizes, one-hot/padding tokens, gather(attention obs) == flat :1 obs,
#     pred tokens == GalactusObs's prediction tail, blue == orange at mirrored kickoffs
#   - loadPPO accepts a flat :1 save in the attention env (and still refuses one without envVersions)
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import sim  # noqa: E402

STEPS = 300
SEED = 1234
QUERY, TOKEN = 87, 55
BALL, BALLPRED, TEAMMATE, OPPONENT = range(4)


def makeEnv(ppt, obsBuilder, mutator=None):
	env = sim.Env(sim.GameMode.soccar, playersPerTeam=ppt)
	env.rewards = [(sim.GoalReward(), 1)]
	env.terminals = [sim.NoTouchCondition(10), sim.GoalScoreCondition()]
	env.obsBuilder = obsBuilder
	env.actionParser = sim.LookupTableAction()
	env.mutator = mutator or sim.CombinedMutator([
		(sim.KickoffMutator(), 0.5), (sim.RandomMutator(True, True, False), 0.5)])
	return env


# Steps one single-game env with seeded random actions; yields (envSet) before each step's actions
def rollout(ppt, obsBuilder, alt=None, steps=STEPS, mutator=None):
	sim.seedRng(SEED)
	envSet = sim.EnvSet([makeEnv(ppt, obsBuilder, mutator)], tickSkip=4, actionDelay=3, numThreads=1)
	if alt is not None:
		envSet.setAltObs(alt, list(range(envSet.numPlayers)), 1)
	rng = np.random.default_rng(SEED)
	for _ in range(steps):
		envSet.reset()
		yield envSet
		envSet.stepFirstHalf()
		envSet.stepSecondHalf(rng.integers(0, envSet.numActions, envSet.numPlayers).astype(np.int32))


def check(cond, msg):
	if not cond:
		raise AssertionError(msg)
	print("  ok:", msg)


def tokensOf(obs):
	return obs[:, QUERY:].reshape(len(obs), -1, TOKEN)


def main():
	import torch
	from learn.distill import makeObsAdapter

	print("Flat layout: ballPred only appends a tail")
	for ppt in (1, 3):
		err = 0.0
		for envSet in rollout(ppt, sim.EnvixityOBSPadded(3, shuffleSlots=False),
							  alt=sim.EnvixityOBSPadded(3, shuffleSlots=False, ballPred=True)):
			obs, alt = envSet.obs, envSet.altObs
			assert alt.shape[1] == obs.shape[1] + 45
			err = max(err, np.abs(alt[:, :obs.shape[1]] - obs).max())
		check(err == 0, f"{ppt}v{ppt}: flat :2 obs == flat :1 obs + tail ({envSet.obsVersion}, {obs.shape[1]} dims)")

	for ppt in (1, 3):
		print(f"Attention layout {ppt}v{ppt}")
		# Two runs with the same seed: one checks the gather adapter against the flat obs,
		# the other the pred tokens against GalactusObs's prediction tail
		for altName, alt in (("flat", sim.EnvixityOBSPadded(3, shuffleSlots=False)), ("galactus", sim.GalactusObs(3, shuffleSlots=False))):
			adapter, err = None, 0.0
			for envSet in rollout(ppt, sim.EnvixityOBSPadded(3, ballPred=True, attention=True), alt=alt):
				obs = envSet.obs.copy()
				if adapter is None:
					check(envSet.obsVersion == "envixityattn:3", "version envixityattn:3")
					check((envSet.obsQuerySize, envSet.obsTokenSize) == (QUERY, TOKEN), "query/token sizes")
					check(envSet.obsSize == QUERY + 7 * TOKEN, "obsSize == query + 7 tokens")
					adapter = makeObsAdapter(envSet.obsSize, 2 * ppt, 61 + 45 + 5 * 46,
											 context="check", studentObsVersion=envSet.obsVersion)
				tokens = tokensOf(obs)
				types = tokens[:, :, :4]
				present = types.sum(-1)
				assert np.all((present == 1) | (np.abs(tokens).sum(-1) == 0)), "a token is neither one-hot nor all-zero"
				assert np.all(types[:, 0, BALL] == 1) and np.all(types[:, 1, BALLPRED] == 1), "ball/pred tokens missing"
				numPresent = present[:, 2:].sum(-1)
				assert np.all(numPresent == 2 * ppt - 1), f"expected {2 * ppt - 1} players, got {numPresent}"

				ref = envSet.altObs.copy()
				if altName == "flat":
					got = adapter.projectNumpy(obs)
					assert torch.equal(adapter.projectTorch(torch.from_numpy(obs)), torch.from_numpy(got))
					err = max(err, np.abs(got - ref).max())
				else:
					# GalactusObs ends with 5 x (pos*POS_COEF, vel*VEL_COEF) at the same ticks and inversion,
					# the pred token's payload starts with the same 30 floats
					gal = ref[:, -30:].reshape(len(ref), 5, 6)
					err = max(err, np.abs(tokens[:, 1, 4:34].reshape(len(ref), 5, 6) - gal).max())
			check(True, "every step: tokens one-hot or padding, ball/pred present, player count right")
			if altName == "flat":
				check(err == 0, f"gather(attention obs) == flat :1 obs (max err {err})")
			else:
				check(err < 1e-6, f"pred tokens match GalactusObs's prediction tail (max err {err})")

	print("Orange mirror (kickoffs: mirrored spawns)")
	for builder in (lambda: sim.EnvixityOBSPadded(3, ballPred=True, attention=True),
					lambda: sim.EnvixityOBSPadded(3, shuffleSlots=False)):
		for envSet in rollout(1, builder(), steps=1, mutator=sim.KickoffMutator()):
			obs = envSet.obs
			check(np.abs(obs[0] - obs[1]).max() < 1e-5, f"blue == orange obs at kickoff ({envSet.obsVersion})")


	print("loadPPO: flat :1 save in the attention env")
	import tempfile
	from dataclasses import asdict
	from learn.ppo import PPO, PPOConfig, loadPPO
	envSet = next(rollout(1, sim.EnvixityOBSPadded(3, ballPred=True, attention=True), steps=1))
	cfg = PPOConfig()
	flat = PPO(61 + 45 + 5 * 46, envSet.numActions, cfg, torch.device("cpu"))
	envVersions = {"obs": envSet.obsVersion, "actionTable": envSet.actionTableHash}
	path = os.path.join(tempfile.mkdtemp(), "models.pt")
	for saved, shouldLoad in (({"obs": "envixityobspadded:1", "actionTable": envSet.actionTableHash}, True), (None, False)):
		state = flat.state()
		state["envVersions"] = saved
		torch.save(state, path)
		try:
			loaded = loadPPO(path, torch.device("cpu"), envSet.numActions, envSet.obsQuerySize, envSet.obsTokenSize, envVersions)
			ok = not loaded.cfg.attention
		except RuntimeError:
			ok = False
		check(ok == shouldLoad, f"envVersions {saved}: {'loads' if shouldLoad else 'refused'}")

	# collect()'s step copy: the same numbers as numpy's fp16 cast
	halfObs, masksCopy = np.empty(envSet.obs.shape, np.float16), np.empty_like(envSet.actionMasks)
	envSet.copyStep(halfObs, masksCopy)
	check(np.array_equal(halfObs, envSet.obs.astype(np.float16)) and np.array_equal(masksCopy, envSet.actionMasks),
		"copyStep() matches the fp16-rounded obs and the action masks")

	# collectHalf for attention (learn/actors.py takesHalfObs): fp16-rounded obs must act the same
	if torch.cuda.is_available():
		print("Attention policy on fp16-rounded obs")
		from learn.actors import takesHalfObs
		from learn.models import policyProbs
		obs = torch.from_numpy(np.concatenate([e.obs.copy() for e in rollout(3, sim.EnvixityOBSPadded(3, ballPred=True, attention=True), steps=64)])).cuda()
		cfg = PPOConfig()
		cfg.attention, cfg.sharedHead.layerSizes = True, [256]
		cfg.useFP16 = True
		ppo = PPO(obs.shape[1], envSet.numActions, cfg, torch.device("cuda"), QUERY, TOKEN)
		check(takesHalfObs(ppo), "takesHalfObs() is True for the attention model")
		masks = torch.ones(len(obs), envSet.numActions, dtype=torch.bool, device="cuda")
		with torch.no_grad(), torch.autocast("cuda"):
			full, half = (policyProbs(ppo.models, o, masks, 1) for o in (obs, obs.half()))
		check(torch.equal(full, half), f"policy probs on fp32 and fp16 obs are bit-identical ({len(obs)} obs)")


if __name__ == "__main__":
	sim.init("collision_meshes", silent=True)
	main()
