"""Obs adapters: project one obs layout onto the one a saved model was trained on."""
import numpy as np
import torch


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
# ball, ball pred (":3": 1 token, the old ":2": 5), (maxPlayers-1) teammates, maxPlayers opponents, unshuffled.
# Keep in sync with EnvixityObsPadded::GetQuerySize/GetTokenSize/TokenType
ENVIXITY_ATTN_PREFIX = "envixityattn:"
ATTN_QUERY = 8 + 34 + ENVIXITY_PLAYER_BLOCK
ATTN_TYPES = 4  # BALL, BALLPRED, TEAMMATE, OPPONENT
ATTN_TOKEN = ATTN_TYPES + ENVIXITY_PLAYER_BLOCK + 6
ATTN_PRED_TOKENS = {"1": 0, "2": 5, "3": 1}  # By envixityattn version


# Gathers an envixityobspadded:1 model's flat obs out of an attention env's obs: every
# flat field is in it (the ball token holds the header and ball extras, a player
# token's type one-hot doubles as the present flag). Same maxPlayers only
def makeEnvixityAttnGather(studentObsSize, teacherObsSize, studentObsVersion, context="Distillation"):
	numPred = ATTN_PRED_TOKENS[studentObsVersion.rpartition(":")[2]]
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
