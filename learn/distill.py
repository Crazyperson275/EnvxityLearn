import json
import math
import os
import time
import traceback

import numpy as np
import torch
from torch import nn

from .actors import StaticPolicy, makeActorFor
from .metrics import Report
from .models import actionMinProb
# makeEnvixity* are only re-exported
from .obsadapters import makeEnvixityAdapter, makeEnvixityAttnGather, makeEnvixityLift, makeObsAdapter
from .ppo import loadPPO


# Welford count cap when seeding the learner's return normalizer from the teacher's
# stats: a finished teacher's count can be in the billions, which would freeze the
# normalizer for the new run. Capped, it stays a prior that still adapts if the
# reward function changed along with the architecture
RETURN_STAT_SEED_COUNT_CAP = 100_000

# The RL teacher pull frees its teacher once the faded weight drops to this
# (with a zero end weight) - a weight this small does nothing, but its teacher
# forward still costs. A nonzero end weight never frees (the pull is configured
# to persist)
TRANSFER_PULL_FREE_WEIGHT = 1e-2


# The teacher-pull weight at a given RL timestep count: linear from
# cfg.transferPullWeight to cfg.transferPullEndWeight over cfg.transferPullSteps
# starting at `anchor`, held at the end weight afterwards. ts < anchor gives the
# start weight; steps == 0 gives the end weight immediately (for ts >= anchor,
# regardless of which weight is higher)
def transferPullWeightAt(cfg, totalTimesteps, anchor=0):
	if cfg.transferPullWeight <= 0:
		return 0
	if totalTimesteps < anchor:
		return cfg.transferPullWeight
	if cfg.transferPullSteps <= 0:
		return cfg.transferPullEndWeight
	progress = min(1.0, (totalTimesteps - anchor) / cfg.transferPullSteps)
	return cfg.transferPullWeight + (cfg.transferPullEndWeight - cfg.transferPullWeight) * progress


# The teacher kept alive after distillation: learn() adds a decaying
# KL-toward-teacher term to every minibatch (the teacher pull), so early PPO
# updates can't tear down the distilled behavior before real rewards confirm it
class TeacherPull:
	def __init__(self, teacher, adapter, valueWeight):
		self.teacher = teacher
		self.adapter = adapter
		self.valueWeight = valueWeight
		self.useFP16 = teacher.useFP16
		# Idempotent guarantee (loadPPO already does this): nothing may leave the
		# teacher in train mode and silently change its targets
		for model in teacher.models.values():
			model.eval()

	# KL(teacher || student) over the masked action distribution (plus optional
	# value MSE). Deliberately NOT under no_grad: the gradient must flow through
	# the student's probs/values - only the teacher forward is grad-free.
	# The KL itself runs in plain fp32 OUTSIDE the autocast block: actionMinProb
	# (1e-11) is below fp16's smallest subnormal, so a half-precision prob can
	# round to 0 and turn log() into NaN on masked actions
	def loss(self, sProbs, sValues, obs, masks):
		with torch.no_grad(), torch.autocast("cuda", enabled=self.useFP16):
			tObs = obs if self.adapter is None else self.adapter.projectTorch(obs)
			tProbs = self.teacher.policyProbs(tObs, masks)
			tValues = self.teacher.values(tObs) if self.valueWeight > 0 else None

		tProbs = tProbs.float().clamp_min(actionMinProb)
		actionLoss = (tProbs * (tProbs.log() - sProbs.float().clamp_min(actionMinProb).log())).sum(-1).mean()
		if tValues is not None:
			actionLoss = actionLoss + self.valueWeight * nn.functional.mse_loss(sValues.float(), tValues.float())
		return actionLoss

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


# Rebuilds a saved model (path to a models.pt or its checkpoint folder) as a frozen
# teacher on `device` via loadPPO, plus the return-normalizer stats saved next to
# it, if any. envVersions (the current env's obs/action-table identity) is checked
# against the save when both record it - see loadPPO
# Returns (teacher PPO, teacher returnStat dict or None)
def loadTeacher(path, numActions, device, obsQuerySize=0, obsTokenSize=0, envVersions=None):
    if os.path.isdir(path):
        path = os.path.join(path, "models.pt")

    teacher = loadPPO(path, device, numActions, obsQuerySize, obsTokenSize, envVersions,
                      label="Transfer source")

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


# loadTeacher for this env, plus the cross-team-size obs adapter (None when the obs
# sizes match): a 1v1 teacher watches a projected view of the obs
# Returns (teacher PPO, adapter, teacher returnStat dict or None)
def loadTeacherFor(envSet, path, device, context="Distillation"):
	teacher, returnStat = loadTeacher(
		path, envSet.numActions, device, envSet.obsQuerySize, envSet.obsTokenSize,
		{"obs": envSet.obsVersion, "actionTable": envSet.actionTableHash})
	adapter = makeObsAdapter(
		envSet.obsSize, envSet.numPlayers // len(envSet.arenaPlayerStartIdx), teacher.obsSize,
		context=context, studentObsVersion=envSet.obsVersion)
	if adapter is not None and teacher.cfg.attention:
		raise RuntimeError("Cross-team-size projection isn't supported for attention obs")
	return teacher, adapter, returnStat


# Free-memory budget (bytes) for caching the distillation teacher's targets.
# Half the free VRAM on CUDA (the cache isn't the only thing that needs room),
# a fixed cap on CPU, and 0 when the query fails - the caller then falls back to
# recomputing the targets every epoch
def teacherTargetBudget(ppo):
	if ppo.device.type == "cuda":
		try:
			free, _ = torch.cuda.mem_get_info(ppo.device)
		except Exception:
			return 0
		return free // 2
	return 8 * 1024 ** 3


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

	# The teacher is frozen, so its outputs are per-row constants - compute them
	# once per phase instead of once per epoch (the adapter projection too; at
	# epochs > 1 that saves (epochs - 1) full teacher passes). Stored fp32: fp16
	# outputs upcast exactly, while storing fp16 would let near-zero probabilities
	# flush to 0 and shift the KL targets
	numRows = len(obs)
	precompute = numRows * ppo.numActions * 4 <= teacherTargetBudget(ppo)
	if precompute:
		tProbsAll = torch.empty(numRows, ppo.numActions, device=ppo.device)
		tValuesAll = torch.empty(numRows, device=ppo.device)
		with torch.no_grad(), torch.autocast("cuda", enabled=ppo.useFP16):
			for mb in torch.arange(numRows, device=ppo.device).split(ppo.cfg.miniBatchSize):
				tObs = obs[mb] if adapter is None else adapter.projectTorch(obs[mb])
				# .float(): index-put won't upcast an fp16 autocast output into the
				# fp32 caches (and fp16 -> fp32 is exact, no precision lost)
				tProbsAll[mb] = teacher.policyProbs(tObs, masks[mb]).float()
				tValuesAll[mb] = teacher.values(tObs).float()
	else:
		print("Distillation: not enough free memory to cache the teacher's targets, "
		      "recomputing them every epoch")

	for epoch in range(epochs):
		order = torch.randperm(numRows, device=ppo.device)
		for mb in order.split(ppo.cfg.miniBatchSize):
			# The teacher may watch a projected view of the obs (smaller-team teacher)
			if precompute:
				tProbs, tValues = tProbsAll[mb], tValuesAll[mb]
			else:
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

			ppo.optimizerStep()  # Same unscale/clip/step cycle as PPO.learn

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
		learner.metrics.send(report)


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
	teacher, adapter, teacherReturnStat = loadTeacherFor(envSet, path, learner.device)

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

			obs = upload(learner.device, exp["obs"]).float()  # may be stored as fp16 (Learner.obsHalf)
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

		# Hand the teacher to the learner for the RL pull: learn() keeps adding a
		# decaying KL toward it, so early PPO updates can't tear the distilled
		# behavior down before rewards confirm it. Ownership transfer is atomic -
		# the local goes None so the finally below frees only unclaimed teachers
		if cfg.transferPullWeight > 0:
			learner.teacherPull = TeacherPull(teacher, adapter, cfg.transferPullValueWeight)
			learner.pullAnchor = learner.totalTimesteps
			learner.pullTeacherPath = path
			teacher = None
			print(f"Distillation: teacher kept for the RL pull "
				  f"(weight {cfg.transferPullWeight:g} -> {cfg.transferPullEndWeight:g} "
				  f"over {cfg.transferPullSteps:,} RL steps)")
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
		learner.dropPartialEpisodes()
		if teacher is not None:
			del teacher  # The learner took ownership when the RL pull is enabled
		del teacherActor
		if learner.device.type == "cuda":
			torch.cuda.empty_cache()
