import json
import math
import os
import time
import traceback

import numpy as np
import torch
from torch import nn

from .metrics import Report
from .opponents import StaticPolicy
from .ppo import ModelConfig, PPO, PPOConfig, makeActorFor


# Welford count cap when seeding the learner's return normalizer from the teacher's
# stats: a finished teacher's count can be in the billions, which would freeze the
# normalizer for the new run. Capped, it stays a prior that still adapts if the
# reward function changed along with the architecture
RETURN_STAT_SEED_COUNT_CAP = 100_000

distillDisplayRows = [
	"Distill Phase",
	"Distill Stage",
	"Distill Action Loss",
	"Distill Value Loss",
	"Distill Argmax Match",
	"",
	"Total Distill Steps",
	"",
	"Collection Time",
	"Distill Learn Time",
	"Distill Steps/Second",
]


# AdvancedObs layout (sim/obs/AdvancedObs.cpp): a fixed header - ball pos/vel/angVel
# (9), prev action (8), boost pad timers (34) - then one 29-dim block per car, in
# order: self, teammates, opponents. Header and blocks are identical regardless of
# team size, so a 1v1 teacher's view (self + single opponent) can be carved out of
# any larger obs
ADV_HEADER_SIZE = 51
ADV_PLAYER_BLOCK = 29


# Projects student obs onto a smaller-team teacher's obs when the teacher was
# trained on a different team size (e.g. a 1v1 model teaching a 2v2 student).
# The projected view keeps the header, the player's own block and the opponent
# block nearest the ball (the car a 1v1 policy reacts to), dropping teammates and
# far opponents. Returns None when the sizes already match
def makeObsAdapter(studentObsSize, playersPerGame, teacherObsSize):
	if studentObsSize == teacherObsSize:
		return None

	halfPlayers = playersPerGame // 2
	if teacherObsSize != ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK:
		raise RuntimeError(
			f"Can't project {studentObsSize}-dim student obs onto the transfer source's "
			f"{teacherObsSize} dims: expected a 1v1 obs ({ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK})")
	if studentObsSize != ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK * halfPlayers:
		raise RuntimeError(
			f"Student obs ({studentObsSize}) doesn't match the AdvancedObs layout for "
			f"{playersPerGame} players ({ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK * halfPlayers})")

	opponentsStart = ADV_HEADER_SIZE + ADV_PLAYER_BLOCK * halfPlayers  # header + self + teammates
	numOpponents = halfPlayers

	class ObsAdapter:
		def projectTorch(self, obs):
			header = obs[:, :ADV_HEADER_SIZE]
			selfBlock = obs[:, ADV_HEADER_SIZE:ADV_HEADER_SIZE + ADV_PLAYER_BLOCK]
			opps = obs[:, opponentsStart:].unflatten(1, (numOpponents, ADV_PLAYER_BLOCK))
			# The header leads with the ball pos and every block with its car pos (both
			# scaled by POS_COEF, which cancels in the comparison)
			dists = (opps[:, :, :3] - header[:, None, :3]).pow(2).sum(-1)
			nearest = dists.argmin(1)
			chosen = opps[torch.arange(len(obs), device=obs.device), nearest]
			return torch.cat((header, selfBlock, chosen), -1)

		def projectNumpy(self, obs):
			header = obs[:, :ADV_HEADER_SIZE]
			selfBlock = obs[:, ADV_HEADER_SIZE:ADV_HEADER_SIZE + ADV_PLAYER_BLOCK]
			opps = obs[:, opponentsStart:].reshape(len(obs), numOpponents, ADV_PLAYER_BLOCK)
			dists = ((opps[:, :, :3] - header[:, None, :3]) ** 2).sum(-1)
			chosen = opps[np.arange(len(obs)), dists.argmin(1)]
			return np.concatenate((header, selfBlock, chosen), -1)

	print(f"Distillation: projecting {studentObsSize}-dim obs onto the teacher's "
		  f"{teacherObsSize} dims (self + nearest-to-ball opponent kept, "
		  f"teammates and far opponents dropped)")
	return ObsAdapter()


# Rebuilds a saved model (path to a models.pt or its checkpoint folder) as a frozen
# teacher on `device`, using the architecture config stored in the save itself - so
# the teacher's shape can differ from the student's (resized layers, MLP vs
# attention, different team size via the obs adapter). Only the action space and
# the obs builder type have to match.
# Returns (teacher PPO, teacher returnStat dict or None)
def loadTeacher(path, numActions, device, obsQuerySize=0, obsTokenSize=0):
	if os.path.isdir(path):
		path = os.path.join(path, "models.pt")

	state = torch.load(path, map_location=device)
	obsSize = state["obsSize"]
	if state["numActions"] != numActions:
		raise RuntimeError(
			f"Transfer source \"{path}\" was trained on a different action space "
			f"({state['numActions']} actions vs {numActions})")

	att = state.get("attention")
	if (att is not None) != (obsQuerySize > 0):
		kind = "an attention" if att is not None else "a flat"
		raise RuntimeError(
			f"Transfer source \"{path}\" uses {kind} obs layout, but the env "
			f"{'does not' if att is not None else 'does'} - the obs builders don't match")
	if att is not None and (att["querySize"] != obsQuerySize or att["tokenSize"] != obsTokenSize):
		raise RuntimeError(
			f"Transfer source \"{path}\" has a different attention obs layout "
			f"(query {att['querySize']} vs {obsQuerySize}, token {att['tokenSize']} vs {obsTokenSize})")

	# Rebuild the teacher's architecture from its own saved config
	cfg = PPOConfig()
	cfg.policy = ModelConfig(**state["configs"]["policy"])
	cfg.critic = ModelConfig(**state["configs"]["critic"])
	# No shared head entry in the save = attention model (or none configured)
	cfg.sharedHead = ModelConfig(**state["configs"].get("sharedHead", {"layerSizes": []}))
	querySize = tokenSize = 0
	if att is not None:
		cfg.attention = True
		cfg.attentionBlocks = att["blocks"]
		cfg.attentionHeads = att["heads"]
		cfg.attentionSize = att["size"]
		querySize, tokenSize = att["querySize"], att["tokenSize"]

	teacher = PPO(obsSize, numActions, cfg, device, querySize, tokenSize)
	with torch.no_grad():
		for name, model in teacher.models.items():
			model.load_state_dict(state["models"][name])
			model.eval()  # No-op with the current nets (no dropout/running stats), future-proof
	teacher.cfg.policyTemperature = state.get("policyTemperature", 1)

	# Return-normalizer stats live next to models.pt in stats.json; older saves
	# may not have them
	returnStat = None
	statsPath = os.path.join(os.path.dirname(path), "stats.json")
	if os.path.isfile(statsPath):
		with open(statsPath) as f:
			stats = json.load(f)
		if "returnStat" in stats:
			returnStat = stats["returnStat"]
		else:
			print(f"Distillation: \"{statsPath}\" has no returnStat, the return normalizer starts fresh")
	else:
		print(f"Distillation: no stats.json next to \"{path}\", the return normalizer starts fresh")

	return teacher, returnStat


# One supervised pass over a collected batch: same minibatch/scaler/clip structure
# as PPO.learn, but the loss is pure imitation of the teacher - forward
# KL(teacher || student) over the masked action distribution plus MSE between
# critic values. Forward KL is mass-covering, so the student keeps the teacher's
# exploration entropy for PPO to start from.
# Returns the epoch-0 (action loss, argmax match) averages for early stopping -
# later epochs score data the student just trained on, so their metrics inflate
def distillLearn(ppo, teacher, obs, masks, epochs, valueWeight, report, adapter=None):
	sums = {"action": 0, "value": 0, "match": 0}
	firstSums = {"action": 0, "match": 0}
	numMinibatches = 0
	firstMinibatches = 0

	for epoch in range(epochs):
		order = torch.randperm(len(obs), device=ppo.device)
		for mb in order.split(ppo.cfg.miniBatchSize):
			# The teacher may watch a projected view of the obs (smaller-team teacher)
			tObs = obs[mb] if adapter is None else adapter.projectTorch(obs[mb])
			with torch.no_grad(), torch.autocast("cuda", enabled=ppo.useFP16):
				tProbs = teacher.policyProbs(tObs, masks[mb])
				tValues = teacher.values(tObs)

			with torch.autocast("cuda", enabled=ppo.useFP16):
				sProbs = ppo.policyProbs(obs[mb], masks[mb])
				sValues = ppo.values(obs[mb])

			actionLoss = (tProbs * (tProbs.log() - sProbs.log())).sum(-1).mean()
			valueLoss = nn.functional.mse_loss(sValues.float(), tValues.float())
			loss = actionLoss + valueWeight * valueLoss
			ppo.scaler.scale(loss).backward()

			# Same unscale/clip/step cycle as PPO.learn
			for optim in ppo.optims.values():
				ppo.scaler.unscale_(optim)
			for model in ppo.models.values():
				nn.utils.clip_grad_norm_(model.parameters(), 0.5)
			for optim in ppo.optims.values():
				ppo.scaler.step(optim)
				optim.zero_grad()
			ppo.scaler.update()

			with torch.no_grad():
				match = (sProbs.argmax(-1) == tProbs.argmax(-1)).float().mean()
				sums["action"] += actionLoss.detach()
				sums["value"] += valueLoss.detach()
				sums["match"] += match
				numMinibatches += 1
				if epoch == 0:
					firstSums["action"] += actionLoss.detach()
					firstSums["match"] += match
					firstMinibatches += 1

	if report is not None:
		report["Distill Action Loss"] = (sums["action"] / numMinibatches).item()
		report["Distill Value Loss"] = (sums["value"] / numMinibatches).item()
		report["Distill Argmax Match"] = (sums["match"] / numMinibatches).item()
	return (firstSums["action"] / firstMinibatches).item(), (firstSums["match"] / firstMinibatches).item()


# Short student-vs-teacher evaluation, side-balanced (the student plays blue in
# half the games and orange in the other, so field asymmetries cancel out) and
# report-only. Runs until goalBudget goals land or stepBudget env passes elapse
def evaluateVsTeacher(learner, teacherActor, goalBudget=100, stepBudget=100_000):
	envSet = learner.envSet
	numGames = len(envSet.arenaPlayerStartIdx)
	teams = envSet.getStats()["team"]
	studentIsBlue = np.arange(numGames) < numGames / 2
	studentPlayers = studentIsBlue[learner.playerGame] == (teams == 0)

	studentGoals = teacherGoals = 0
	steps = 0
	while studentGoals + teacherGoals < goalBudget and steps < stepBudget:
		envSet.reset()
		obs = envSet.obs.copy()
		masks = envSet.actionMasks.copy()
		envSet.stepFirstHalf()

		actions, _ = learner.actor(obs, masks)
		teacherActions, _ = teacherActor(obs, masks)
		actions[~studentPlayers] = teacherActions[~studentPlayers]
		envSet.stepSecondHalf(actions)
		steps += 1

		ended = np.flatnonzero(envSet.terminals == 1)
		if not len(ended):
			continue
		stats = envSet.getStats()
		for game in ended:
			# Ball at y >= 0 is orange's goal line, so blue scored (same read as
			# PastOpponentManager.recordOutcomes)
			blueScored = stats["ballPos"][game, 1] >= 0
			if blueScored == studentIsBlue[game]:
				studentGoals += 1
			else:
				teacherGoals += 1

	goals = studentGoals + teacherGoals
	winRate = studentGoals / goals if goals else 0
	print(f"Distillation eval: student {studentGoals} - {teacherGoals} teacher "
		  f"({winRate:.0%} of {goals} goals over {steps:,} env passes)")

	report = Report()
	report["Distill Eval Win Rate"] = winRate
	report["Distill Eval Student Goals"] = studentGoals
	report["Distill Eval Teacher Goals"] = teacherGoals
	report["Distill Eval Goal Diff"] = studentGoals - teacherGoals
	report.display([
		"Distill Eval Win Rate",
		"Distill Eval Student Goals",
		"Distill Eval Teacher Goals",
		"Distill Eval Goal Diff",
	])
	if learner.metrics:
		learner.metrics.send(report.data)


def upload(device, arr):
	# Pinned tensors from takeEpisodes() copy across asynchronously
	if isinstance(arr, torch.Tensor):
		return arr.to(device, non_blocking=True)
	return torch.from_numpy(arr).to(device)


# The distillation pre-training phase (cfg.transferFrom, fresh runs only): loads
# the saved model as a frozen teacher and trains the fresh student to reproduce
# its outputs. Teacher self-play phases first, then a DAgger-style tail where the
# student acts while the teacher still labels every state - covering states the
# student visits but the teacher never did. Early-stops on convergence, evaluates
# student vs teacher, then hands a clean learner to PPO
def runDistillation(learner, path):
	cfg = learner.cfg
	envSet = learner.envSet
	ppo = learner.ppo

	print(f'Distillation: loading teacher from "{path}"...')
	teacher, teacherReturnStat = loadTeacher(
		path, envSet.numActions, learner.device, envSet.obsQuerySize, envSet.obsTokenSize)

	# Cross-team-size transfer: a 1v1 teacher watches a projected view of the obs
	adapter = makeObsAdapter(
		envSet.obsSize, envSet.numPlayers // len(envSet.arenaPlayerStartIdx), teacher.obsSize)
	if adapter is not None and teacher.cfg.attention:
		raise RuntimeError("Cross-team-size projection isn't supported for attention obs")

	baseTeacherActor = makeActorFor(
		StaticPolicy(teacher.models, ppo.device, ppo.useFP16, teacher.cfg.policyTemperature),
		envSet.numPlayers, teacher.obsSize, envSet.numActions)
	if adapter is None:
		teacherActor = baseTeacherActor
	else:
		# collect()/eval hand the actor full-size obs; project before the actor sees them
		def teacherActor(obs, masks):
			return baseTeacherActor(adapter.projectNumpy(obs), masks)

	numPhases = math.ceil(cfg.transferDistillSteps / cfg.transferDistillPhaseSteps)
	studentPhases = max(1, round(numPhases * cfg.transferDistillStudentActPortion)) \
		if cfg.transferDistillStudentActPortion > 0 else 0
	teacherPhases = numPhases - studentPhases
	print(f"Distillation: {numPhases} phases of {cfg.transferDistillPhaseSteps:,} steps "
		  f"({teacherPhases} teacher self-play + {studentPhases} student-acted), "
		  f"{cfg.transferDistillEpochs} epochs each, LR {cfg.transferDistillLR:.2e}")

	# Everything the phase loop touches is restored in the finally below,
	# simple-first ordered, so an exception mid-phase can't corrupt the learner
	savedIterationSteps = cfg.ppo.timestepsPerIteration
	savedTrainMask = learner.trainMask.copy()
	savedOpponents = learner.opponents
	distilled = 0
	phaseIdx = 0
	matchStreak = plateauStreak = 0
	prevFirstAction = None
	stopReason = "step budget reached"
	try:
		learner.opponents = None  # The phase's actor drives every player...
		learner.trainMask[:] = True  # ...and every player's steps are distillation data
		ppo.setLearningRates(cfg.transferDistillLR, cfg.transferDistillLR, verbose=False)

		while distilled < cfg.transferDistillSteps:
			# Phases collect their own size, independent of the real iteration size
			cfg.ppo.timestepsPerIteration = min(cfg.transferDistillPhaseSteps, cfg.transferDistillSteps - distilled)
			studentActing = phaseIdx >= teacherPhases
			stage = "student-acted" if studentActing else "teacher self-play"

			report = Report()
			t = time.perf_counter()
			stepsCollected = learner.collect(report, actor=learner.actor if studentActing else teacherActor)
			exp = learner.takeEpisodes()
			collectionTime = time.perf_counter() - t

			obs = upload(learner.device, exp["obs"])
			masks = upload(learner.device, exp["masks"]).bool()

			t = time.perf_counter()
			firstAction, firstMatch = distillLearn(
				ppo, teacher, obs, masks, cfg.transferDistillEpochs, cfg.transferDistillValueWeight,
				report, adapter)
			learnTime = time.perf_counter() - t

			distilled += stepsCollected
			phaseIdx += 1
			report["Distill Phase"] = phaseIdx
			report["Distill Stage"] = stage
			report["Total Distill Steps"] = distilled
			report["Collection Time"] = collectionTime
			report["Distill Learn Time"] = learnTime
			report["Distill Steps/Second"] = stepsCollected / (collectionTime + learnTime)
			report.finish()
			report.display(distillDisplayRows)
			if learner.metrics:
				learner.metrics.send(report)
			print(f"Distillation: phase {phaseIdx}/{numPhases} ({stage}) done, "
				  f"{distilled:,}/{cfg.transferDistillSteps:,} steps")

			# Early stop, only once the student-acting stage began: that's where the
			# metrics are honest about the states that matter. Argmax match can stall
			# under near-tied distributions, so a first-epoch action-loss plateau
			# (<= 1% relative change) stops too. Either needs `patience` phases in a row
			if studentActing or studentPhases == 0:
				matchStreak = matchStreak + 1 if firstMatch >= cfg.transferDistillMinMatch else 0
				if prevFirstAction is not None and firstAction > 1e-8:
					relChange = abs(prevFirstAction - firstAction) / firstAction
					plateauStreak = plateauStreak + 1 if relChange <= 0.01 else 0
				else:
					plateauStreak = 0
				if matchStreak >= cfg.transferDistillPatience:
					stopReason = f"argmax match >= {cfg.transferDistillMinMatch:.0%} for {matchStreak} phases"
					break
				if plateauStreak >= cfg.transferDistillPatience:
					stopReason = f"action loss plateaued for {plateauStreak} phases"
					break
			prevFirstAction = firstAction

		print(f"Distillation: done ({stopReason})")

		if cfg.transferDistillEval:
			try:
				evaluateVsTeacher(learner, teacherActor)
			except Exception:
				print("Distillation: eval failed, continuing:\n" + traceback.format_exc())

		# Seed the return normalizer from the teacher, only on successful completion:
		# the distilled critic predicts values on the teacher's return scale, and the
		# normalizer needs that scale to keep early PPO advantages sane
		if learner.returnStat is not None:
			if teacherReturnStat is not None:
				learner.returnStat.mean = teacherReturnStat["mean"]
				learner.returnStat.var = teacherReturnStat["var"]
				learner.returnStat.count = min(teacherReturnStat["count"], RETURN_STAT_SEED_COUNT_CAP)
				print(f"Distillation: seeded return normalizer from teacher "
					  f"(count {teacherReturnStat['count']:,} capped at {learner.returnStat.count:,})")
			else:
				print("Distillation: no teacher return stats, return normalizer starts fresh")
	finally:
		cfg.ppo.timestepsPerIteration = savedIterationSteps
		learner.trainMask[:] = savedTrainMask
		learner.opponents = savedOpponents
		# Fresh optimizer state for PPO (distillation's supervised moments don't suit
		# its loss character); this also restores the configured LRs. The GradScaler
		# is kept - its scale is fp16 range calibration, not learning state
		ppo.resetOptimizers()
		# Drop leftover half-acted episodes so PPO's first iteration is pure
		# student-acted data with matching logProbs
		for vals in learner.steps.values():
			vals.clear()
		learner.stepBase = 0
		learner.epStart[:] = 0
		learner.epLen[:] = 0
		learner.truncNextObs.clear()
		del teacher, teacherActor
		if learner.device.type == "cuda":
			torch.cuda.empty_cache()
