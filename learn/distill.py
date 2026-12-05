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
from .ppo import actionMinProb, loadPPO, makeActorFor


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


# AdvancedObs layout (sim/obs/AdvancedObs.cpp): a fixed header - ball pos/vel/angVel
# (9), prev action (8), boost pad timers (34) - then one 29-dim block per car, in
# order: self, teammates, opponents. Header and blocks are identical regardless of
# team size, so a 1v1 teacher's view (self + single opponent) can be carved out of
# any larger obs
ADV_HEADER_SIZE = 51
ADV_PLAYER_BLOCK = 29

# EnvixityObsPadded layout (sim/obs/EnvixityObsPadded.cpp): the AdvancedObs header
# (51) + 10 ball extras, then the self block (29 advanced + 15 extras), then
# (maxPlayers-1) teammate slots and maxPlayers opponent slots, each slot being a
# present flag + a 45-dim player block. Slots are shuffled, so a teacher's view is
# rebuilt by picking present slots by distance to the ball. Keep in sync with
# EnvixityObsPadded::BALL_EXTRAS / PLAYER_EXTRAS
ENVIXITY_OBS_PREFIX = "envixityobspadded:"
ENVIXITY_BALL_EXTRAS = 10
ENVIXITY_PLAYER_EXTRAS = 16
ENVIXITY_PLAYER_BLOCK = ADV_PLAYER_BLOCK + ENVIXITY_PLAYER_EXTRAS
ENVIXITY_SLOT = 1 + ENVIXITY_PLAYER_BLOCK
ENVIXITY_HEADER_SIZE = ADV_HEADER_SIZE + ENVIXITY_BALL_EXTRAS

# EnvixityObsPadded(attention=True) layout: query = prev action (8) + boost pads (34)
# + self block (45), then tokens of [type one-hot (4)][payload (45)][self-relative (6)]:
# ball, 5 ball pred (":2" only), (maxPlayers-1) teammates, maxPlayers opponents, unshuffled.
# Keep in sync with EnvixityObsPadded::GetQuerySize/GetTokenSize/TokenType
ENVIXITY_ATTN_PREFIX = "envixityattn:"
ATTN_QUERY = 8 + 34 + ENVIXITY_PLAYER_BLOCK
ATTN_TYPES = 4  # BALL, BALLPRED, TEAMMATE, OPPONENT
ATTN_TOKEN = ATTN_TYPES + ENVIXITY_PLAYER_BLOCK + 6
ATTN_PRED_TOKENS = 5


# Gathers an envixityobspadded:1 model's flat obs out of an attention env's obs: every
# flat field is in it (the ball token holds the header and ball extras, a player
# token's type one-hot doubles as the present flag). Same maxPlayers only
def makeEnvixityAttnGather(studentObsSize, teacherObsSize, studentObsVersion, context="Distillation"):
	numPred = ATTN_PRED_TOKENS if not studentObsVersion.endswith(":1") else 0
	numTokens, rem = divmod(studentObsSize - ATTN_QUERY, ATTN_TOKEN)
	numPlayerTokens = numTokens - 1 - numPred
	if rem or numPlayerTokens <= 0 or numPlayerTokens % 2 == 0:
		raise RuntimeError(f"{context}: obs size {studentObsSize} doesn't match the {studentObsVersion} layout")
	maxPlayers = (numPlayerTokens + 1) // 2
	flatSize = ENVIXITY_HEADER_SIZE + ENVIXITY_PLAYER_BLOCK + (2 * maxPlayers - 1) * ENVIXITY_SLOT
	if teacherObsSize != flatSize:
		raise RuntimeError(
			f"{context}: can't feed a {teacherObsSize}-dim flat model from the {studentObsVersion} env: "
			f"only an EnvixityObsPadded model with the same maxPlayers ({maxPlayers}, {flatSize} dims) is supported")

	def tok(t, a, b):
		base = ATTN_QUERY + t * ATTN_TOKEN
		return list(range(base + a, base + b))

	payload = (ATTN_TYPES, ATTN_TYPES + ENVIXITY_PLAYER_BLOCK)
	idx = tok(0, ATTN_TYPES, ATTN_TYPES + 9) + list(range(0, 42))  # Ball pos/vel/angVel, prev action + pads
	idx += tok(0, ATTN_TYPES + 9, ATTN_TYPES + 9 + ENVIXITY_BALL_EXTRAS) + list(range(42, ATTN_QUERY))  # Ball extras, self
	t = 1 + numPred
	for count, flagType in ((maxPlayers - 1, 2), (maxPlayers, 3)):  # TEAMMATE, OPPONENT
		for _ in range(count):
			idx += tok(t, flagType, flagType + 1) + tok(t, *payload)
			t += 1
	assert len(idx) == flatSize
	idxNumpy = np.array(idx)
	idxTorch = {}

	class AttnGather:
		def projectTorch(self, obs):
			if obs.device not in idxTorch:
				idxTorch[obs.device] = torch.from_numpy(idxNumpy).to(obs.device)
			return obs[:, idxTorch[obs.device]]

		def projectNumpy(self, obs):
			return obs[:, idxNumpy]

	print(f"{context}: gathering the model's {teacherObsSize}-dim flat EnvixityObsPadded obs "
		  f"from the {studentObsSize}-dim {studentObsVersion} obs")
	return AttnGather()


# Projects an EnvixityObsPadded student onto an AdvancedObs teacher's obs (any team
# size up to what the game has: the teacher gets the header, the self block, and the
# nearest-to-ball present teammates (k-1) and opponents (k) of its k-per-team layout)
def makeEnvixityAdapter(studentObsSize, playersPerGame, teacherObsSize, context="Distillation"):
	body = studentObsSize - ENVIXITY_HEADER_SIZE - ENVIXITY_PLAYER_BLOCK + ENVIXITY_SLOT
	if body <= 0 or body % (2 * ENVIXITY_SLOT):
		raise RuntimeError(f"{context}: student obs size {studentObsSize} doesn't match the EnvixityObsPadded layout")
	maxPlayers = body // (2 * ENVIXITY_SLOT)

	teacherBody = teacherObsSize - ADV_HEADER_SIZE
	if teacherBody <= 0 or teacherBody % (2 * ADV_PLAYER_BLOCK):
		raise RuntimeError(
			f"{context}: can't project {studentObsSize}-dim EnvixityObsPadded obs onto the transfer source's "
			f"{teacherObsSize} dims: expected an AdvancedObs layout ({ADV_HEADER_SIZE} + {2 * ADV_PLAYER_BLOCK} per player per team)")
	k = teacherBody // (2 * ADV_PLAYER_BLOCK)
	perTeam = playersPerGame // 2
	if k > perTeam:
		raise RuntimeError(f"{context}: the teacher is {k}v{k} but the env only has {perTeam} per team")

	selfEnd = ENVIXITY_HEADER_SIZE + ENVIXITY_PLAYER_BLOCK
	oppStart = selfEnd + (maxPlayers - 1) * ENVIXITY_SLOT

	def pick(slots, header, count, xp):
		# slots: (N, S, ENVIXITY_SLOT). Absent slots (flag 0) sort last
		flag = slots[:, :, 0]
		pos = slots[:, :, 1:4]
		d = ((pos - header[:, None, :3]) ** 2).sum(-1)
		d = xp.where(flag > 0, d, xp.inf)
		return d, slots[:, :, 1:1 + ADV_PLAYER_BLOCK]

	class EnvixityAdapter:
		def projectTorch(self, obs):
			n = len(obs)
			header = obs[:, :ADV_HEADER_SIZE]
			selfBlock = obs[:, ENVIXITY_HEADER_SIZE:ENVIXITY_HEADER_SIZE + ADV_PLAYER_BLOCK]
			parts = [header, selfBlock]
			for start, end, count in ((selfEnd, oppStart, k - 1), (oppStart, obs.shape[1], k)):
				if count == 0:
					continue
				slots = obs[:, start:end].unflatten(1, (-1, ENVIXITY_SLOT))
				d, blocks = pick(slots, header, count, torch)
				idx = d.topk(count, dim=1, largest=False).indices
				# Keep a stable (distance) order so the teacher sees nearest first
				chosen = blocks[torch.arange(n, device=obs.device)[:, None], idx]
				parts.append(chosen.flatten(1))
			return torch.cat(parts, -1)

		def projectNumpy(self, obs):
			n = len(obs)
			header = obs[:, :ADV_HEADER_SIZE]
			selfBlock = obs[:, ENVIXITY_HEADER_SIZE:ENVIXITY_HEADER_SIZE + ADV_PLAYER_BLOCK]
			parts = [header, selfBlock]
			for start, end, count in ((selfEnd, oppStart, k - 1), (oppStart, obs.shape[1], k)):
				if count == 0:
					continue
				slots = obs[:, start:end].reshape(n, -1, ENVIXITY_SLOT)
				d, blocks = pick(slots, header, count, np)
				idx = np.argsort(d, axis=1)[:, :count]
				chosen = blocks[np.arange(n)[:, None], idx]
				parts.append(chosen.reshape(n, -1))
			return np.concatenate(parts, -1)

	print(f"{context}: projecting {studentObsSize}-dim EnvixityObsPadded obs onto the model's "
		  f"{teacherObsSize}-dim AdvancedObs ({k}v{k}: self + nearest players kept)")
	return EnvixityAdapter()


# Projects student obs onto a smaller-team teacher's obs when the teacher was
# trained on a different team size (e.g. a 1v1 model teaching a 2v2 student).
# The projected view keeps the header, the player's own block and the opponent
# block nearest the ball (the car a 1v1 policy reacts to), dropping teammates and
# far opponents. Returns None when the sizes already match
def makeObsAdapter(studentObsSize, playersPerGame, teacherObsSize, context="Distillation", studentObsVersion=None):
	if studentObsSize == teacherObsSize:
		return None

	if studentObsVersion is not None and studentObsVersion.startswith(ENVIXITY_ATTN_PREFIX):
		return makeEnvixityAttnGather(studentObsSize, teacherObsSize, studentObsVersion, context)

	if studentObsVersion is not None and studentObsVersion.startswith(ENVIXITY_OBS_PREFIX):
		# shortcut: flat :2 (ballPred tail) has no adapters, add the 45-float tail handling if flat ballPred is ever trained
		if not studentObsVersion.endswith(":1"):
			raise RuntimeError(f"{context}: no obs projection for a flat {studentObsVersion} env (ballPred is attention-only for adapters)")
		return makeEnvixityAdapter(studentObsSize, playersPerGame, teacherObsSize, context)

	# AdvancedObs env, EnvixityObsPadded model (bigger obs): rebuild its obs from ours
	if (studentObsVersion is not None and studentObsVersion.startswith("advancedobs:")
			and teacherObsSize > studentObsSize):
		return makeEnvixityLift(studentObsSize, playersPerGame, teacherObsSize, context)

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

	print(f"{context}: projecting {studentObsSize}-dim obs onto the model's "
		  f"{teacherObsSize} dims (self + nearest-to-ball opponent kept, "
		  "teammates and far opponents dropped)")
	return ObsAdapter()


# Lifts AdvancedObs env obs to an EnvixityObsPadded model's obs, so an Envixity model
# can play or teach in an AdvancedObs env. The extras are recomputed from what the
# advanced obs holds (everything except three car flags: airTime and isFlipping are
# unknowable and given as 0, isSupersonic is approximated as speed >= 2200). Slots
# are filled in state order (the model was trained on shuffled slots, so order is
# free) and the rest padded with zeros
def makeEnvixityLift(studentObsSize, playersPerGame, teacherObsSize, context="Distillation"):
	perTeam = playersPerGame // 2
	if studentObsSize != ADV_HEADER_SIZE + 2 * ADV_PLAYER_BLOCK * perTeam:
		raise RuntimeError(
			f"{context}: env obs ({studentObsSize}) doesn't match the AdvancedObs layout for {playersPerGame} players")
	slotsBody = teacherObsSize - ENVIXITY_HEADER_SIZE - ENVIXITY_PLAYER_BLOCK
	if slotsBody <= 0 or slotsBody % ENVIXITY_SLOT or (slotsBody // ENVIXITY_SLOT + 1) % 2:
		raise RuntimeError(
			f"{context}: the model's {teacherObsSize}-dim obs isn't an EnvixityObsPadded layout")
	maxPlayers = (slotsBody // ENVIXITY_SLOT + 1) // 2
	if perTeam > maxPlayers:
		raise RuntimeError(f"{context}: the model supports {maxPlayers} per team but the env has {perTeam}")

	POS, VEL = 1 / 5000.0, 1 / 2300.0
	ATTACK, OWN = (0.0, 5120.0, 642.775 / 2), (0.0, -5120.0, 642.775 / 2)

	def lift(obs, cat, const):
		n = len(obs)
		dtype = obs.dtype

		def zeros(*shape):
			return obs.new_zeros(shape) if hasattr(obs, "new_zeros") else np.zeros(shape, dtype)

		def dirDist(v, distScale=1.0):  # v: (..., 3) already scaled by POS
			length = ((v * v).sum(-1)[..., None] + 1e-12) ** 0.5
			return cat([v / length, length * distScale])

		header = obs[:, :ADV_HEADER_SIZE]
		ball = header[:, :6]
		bPos, bVel = ball[:, :3], ball[:, 3:6]
		bSpeed = ((bVel * bVel).sum(-1)[:, None]) ** 0.5
		goalA, goalO = const(ATTACK) * POS, const(OWN) * POS
		ballExtras = cat([bSpeed, bPos[:, 2:3], dirDist(goalA - bPos), dirDist(goalO - bPos)])

		blocks = obs[:, ADV_HEADER_SIZE:].reshape(n, 2 * perTeam, ADV_PLAYER_BLOCK)
		pos, fwd, up, vel = (blocks[..., 0:3], blocks[..., 3:6], blocks[..., 6:9], blocks[..., 9:12])
		lbp, lbv = blocks[..., 18:21], blocks[..., 21:24]
		# right = up x forward (RocketSim RotMat)
		right = cat([(up[..., 1] * fwd[..., 2] - up[..., 2] * fwd[..., 1])[..., None],
					 (up[..., 2] * fwd[..., 0] - up[..., 0] * fwd[..., 2])[..., None],
					 (up[..., 0] * fwd[..., 1] - up[..., 1] * fwd[..., 0])[..., None]])

		def local(w):  # world-frame vector -> the car's frame (forward, right, up)
			return cat([(w * fwd).sum(-1)[..., None], (w * right).sum(-1)[..., None], (w * up).sum(-1)[..., None]])

		speed = ((vel * vel).sum(-1)[..., None]) ** 0.5
		supersonic = (speed >= 2200 * VEL) * 1.0
		lbpLen = ((lbp * lbp).sum(-1)[..., None] + 1e-12) ** 0.5
		closing = -(lbv * lbp).sum(-1)[..., None] / lbpLen
		extras = cat([
			speed, supersonic, zeros(n, 2 * perTeam, 1), zeros(n, 2 * perTeam, 1),  # speed, supersonic, flipping, airTime
			dirDist(lbp), closing,
			dirDist(local(goalA - pos)), local(goalO - pos) / (((local(goalO - pos) ** 2).sum(-1)[..., None] + 1e-12) ** 0.5),
		])
		players = cat([blocks, extras])  # (n, 2*perTeam, 45); order: self, teammates, opponents

		def slot(block):  # (n, 45) -> present flag + block
			return cat([obs.new_ones((n, 1)) if hasattr(obs, "new_ones") else np.ones((n, 1), dtype), block])

		empty = zeros(n, ENVIXITY_SLOT)
		parts = [header, ballExtras, players[:, 0]]
		parts += [slot(players[:, i]) for i in range(1, perTeam)] + [empty] * (maxPlayers - perTeam)
		parts += [slot(players[:, i]) for i in range(perTeam, 2 * perTeam)] + [empty] * (maxPlayers - perTeam)
		return cat(parts)

	class EnvixityLift:
		def projectTorch(self, obs):
			return lift(obs, lambda xs: torch.cat(xs, -1), lambda v: obs.new_tensor(v))

		def projectNumpy(self, obs):
			return lift(obs, lambda xs: np.concatenate(xs, -1), lambda v: np.array(v, dtype=obs.dtype))

	print(f"{context}: lifting {studentObsSize}-dim AdvancedObs onto the model's "
		  f"{teacherObsSize}-dim EnvixityObsPadded (airTime/isFlipping given as 0, supersonic approximated)")
	return EnvixityLift()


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
	teacher, teacherReturnStat = loadTeacher(
		path, envSet.numActions, learner.device, envSet.obsQuerySize, envSet.obsTokenSize,
		{"obs": envSet.obsVersion, "actionTable": envSet.actionTableHash})

	# Cross-team-size transfer: a 1v1 teacher watches a projected view of the obs
	adapter = makeObsAdapter(
		envSet.obsSize, envSet.numPlayers // len(envSet.arenaPlayerStartIdx), teacher.obsSize,
		studentObsVersion=envSet.obsVersion)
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
		for vals in learner.steps.values():
			vals.clear()
		learner.stepBase = 0
		learner.epStart[:] = 0
		learner.epLen[:] = 0
		learner.truncNextObs.clear()
		if teacher is not None:
			del teacher  # The learner took ownership when the RL pull is enabled
		del teacherActor
		if learner.device.type == "cuda":
			torch.cuda.empty_cache()
