#include "EnvixityObsPadded.h"
#include "../state/StateUtil.h"
#include "../rocketsim/BallPredTracker.h"

namespace {
	// Unit direction (3) + distance (1, scaled) of a local-frame vector
	void AddDirDist(RLGC::FList& obs, const Vec& v, float distCoef) {
		float len = v.Length();
		obs += (len > 1e-3f) ? v / len : Vec(0, 0, 0);
		obs += len * distCoef;
	}

	// Ball speed, height, and where each goal is relative to the ball (global frame)
	void AddBallExtras(RLGC::FList& obs, const PhysState& ball) {
		using RLGC::AdvancedObs;
		obs += ball.vel.Length() * AdvancedObs::VEL_COEF;
		obs += ball.pos.z * AdvancedObs::POS_COEF;
		AddDirDist(obs, RLGC::CommonValues::ORANGE_GOAL_CENTER - ball.pos, AdvancedObs::POS_COEF); // Attack goal
		AddDirDist(obs, RLGC::CommonValues::BLUE_GOAL_CENTER - ball.pos, AdvancedObs::POS_COEF);   // Own goal
	}

	void AddOneHot(RLGC::FList& obs, int type) {
		for (int i = 0; i < RLGC::EnvixityObsPadded::TOKEN_TYPE_AMOUNT; i++)
			obs += (float)(i == type);
	}

	// Pads the token payload up to PLAYER_BLOCK, then adds its position/velocity in the self car's frame
	void EndToken(RLGC::FList& obs, size_t tokenStart, const PhysState& phys, const PhysState& self) {
		using RLGC::AdvancedObs;
		size_t payloadEnd = tokenStart + RLGC::EnvixityObsPadded::TOKEN_TYPE_AMOUNT + RLGC::EnvixityObsPadded::PLAYER_BLOCK;
		obs.insert(obs.end(), payloadEnd - obs.size(), 0.f);
		obs += self.rotMat.Dot(phys.pos - self.pos) * AdvancedObs::POS_COEF;
		obs += self.rotMat.Dot(phys.vel - self.vel) * AdvancedObs::VEL_COEF;
	}
}

// Writes the AdvancedObs player block followed by the extras
void RLGC::EnvixityObsPadded::AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball) {
	AdvancedObs::AddPlayerToObs(obs, player, inv, ball);

	auto phys = InvertPhys(player, inv);

	obs += phys.vel.Length() * VEL_COEF;
	obs += (float)player.isSupersonic;
	obs += (float)player.isFlipping;
	obs += RS_MIN(player.airTime, 2.f) / 2.f;

	// Direction and distance to the ball in the car's frame
	Vec toBall = ball.pos - phys.pos;
	AddDirDist(obs, phys.rotMat.Dot(toBall), POS_COEF);

	// Closing speed toward the ball (positive = approaching)
	float dist = toBall.Length();
	obs += (dist > 1e-3f) ? (phys.vel - ball.vel).Dot(toBall / dist) * VEL_COEF : 0.f;

	// Goals in the car's frame (team-relative: attack goal is always orange's, i.e. +Y)
	AddDirDist(obs, phys.rotMat.Dot(CommonValues::ORANGE_GOAL_CENTER - phys.pos), POS_COEF);
	obs += phys.rotMat.Dot((CommonValues::BLUE_GOAL_CENTER - phys.pos).Normalized());
}

BallPredTracker* RLGC::EnvixityObsPadded::GetPred(const GameState& state) {
	// Update is a no-op if another consumer (e.g. PossessionReward) already did it this step
	BallPredTracker* pred = state.ballPred;
	if (!pred || !state.lastArena)
		RG_ERR_CLOSE("EnvixityObsPadded: ballPred needs the GameState's ball prediction tracker");
	pred->UpdatePredFromArena(state.lastArena);
	return pred;
}

RLGC::FList RLGC::EnvixityObsPadded::BuildObs(const Player& player, const GameState& state) {
	FList obs;
	BuildObsInto(player, state, obs);
	return obs;
}

void RLGC::EnvixityObsPadded::BuildObsInto(const Player& player, const GameState& state, FList& obs) {
	if (attention)
		return BuildAttentionObs(player, state, obs);

	obs.clear();

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);
	auto& padTimers = state.GetBoostPadTimers(inv);

	// Same header as AdvancedObs
	obs += ball.pos * POS_COEF;
	obs += ball.vel * VEL_COEF;
	obs += ball.angVel * ANG_VEL_COEF;

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		obs += player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		obs += pads[i] ? 1.f : 1.f / (1.f + padTimers[i]);

	AddBallExtras(obs, ball);

	size_t headerSize = obs.size();
	AddPlayerToObs(obs, player, inv, ball);
	// Slot = present flag + player block
	const int slotSize = 1 + (int)(obs.size() - headerSize);

	size_t numTeammates = 0, numOpponents = 0;
	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;
		(otherPlayer.team == player.team ? numTeammates : numOpponents)++;
	}

	if ((int)numTeammates > maxPlayers - 1)
		RG_ERR_CLOSE("EnvixityObsPadded: Too many teammates for obs, maximum is " << (maxPlayers - 1));
	if ((int)numOpponents > maxPlayers)
		RG_ERR_CLOSE("EnvixityObsPadded: Too many opponents for obs, maximum is " << maxPlayers);

	// Reuse slot buffers; real players first, the rest zero padded
	teammateSlots.resize(maxPlayers - 1);
	opponentSlots.resize(maxPlayers);
	for (auto& s : teammateSlots) s.clear();
	for (auto& s : opponentSlots) s.clear();

	int ti = 0, oi = 0;
	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		FList& slot = (otherPlayer.team == player.team) ? teammateSlots[ti++] : opponentSlots[oi++];
		slot += 1.f;
		AddPlayerToObs(slot, otherPlayer, inv, ball);
	}

	for (auto& s : teammateSlots) if (s.empty()) s.assign(slotSize, 0.f);
	for (auto& s : opponentSlots) if (s.empty()) s.assign(slotSize, 0.f);

	if (shuffleSlots) {
		std::shuffle(teammateSlots.begin(), teammateSlots.end(), ::Math::GetRandEngine());
		std::shuffle(opponentSlots.begin(), opponentSlots.end(), ::Math::GetRandEngine());
	}

	for (auto& s : teammateSlots) obs += s;
	for (auto& s : opponentSlots) obs += s;

	if (ballPred) {
		BallPredTracker* pred = GetPred(state);
		auto self = InvertPhys(player, inv);
		for (int tick : PRED_SAMPLE_TICKS) {
			PhysState p = InvertPhys(pred->GetBallStateForTick(tick), inv);
			obs += p.pos * POS_COEF;
			obs += p.vel * VEL_COEF;
			obs += self.rotMat.Dot(p.pos - self.pos) * POS_COEF;
		}
	}
}

void RLGC::EnvixityObsPadded::BuildAttentionObs(const Player& player, const GameState& state, FList& obs) {
	obs.clear();

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);
	auto self = InvertPhys(player, inv);
	auto& pads = state.GetBoostPads(inv);
	auto& padTimers = state.GetBoostPadTimers(inv);

	// Query
	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		obs += player.prevAction[i];
	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		obs += pads[i] ? 1.f : 1.f / (1.f + padTimers[i]);
	AddPlayerToObs(obs, player, inv, ball);
	RG_ASSERT(obs.size() == GetQuerySize());

	// Ball token
	size_t start = obs.size();
	AddOneHot(obs, BALL);
	obs += ball.pos * POS_COEF;
	obs += ball.vel * VEL_COEF;
	obs += ball.angVel * ANG_VEL_COEF;
	AddBallExtras(obs, ball);
	EndToken(obs, start, ball, self);

	if (ballPred) {
		BallPredTracker* pred = GetPred(state);
		for (int tick : PRED_SAMPLE_TICKS) {
			PhysState p = InvertPhys(pred->GetBallStateForTick(tick), inv);
			start = obs.size();
			AddOneHot(obs, BALLPRED);
			obs += p.pos * POS_COEF;
			obs += p.vel * VEL_COEF;
			obs += (float)tick / PRED_SAMPLE_TICKS[PRED_SAMPLES - 1]; // Tokens are unordered, the time says which sample
			EndToken(obs, start, p, self);
		}
	}

	// Player tokens, teammates then opponents, padded with all-zero tokens
	const int tokenSize = GetTokenSize();
	for (int pass = 0; pass < 2; pass++) {
		bool teammates = pass == 0;
		int count = 0;
		for (auto& other : state.players) {
			if (other.carId == player.carId || (other.team == player.team) != teammates)
				continue;
			start = obs.size();
			AddOneHot(obs, teammates ? TEAMMATE : OPPONENT);
			AddPlayerToObs(obs, other, inv, ball);
			EndToken(obs, start, InvertPhys(other, inv), self);
			count++;
		}

		int maxCount = teammates ? maxPlayers - 1 : maxPlayers;
		if (count > maxCount)
			RG_ERR_CLOSE("EnvixityObsPadded: Too many " << (teammates ? "teammates" : "opponents") << " for obs, maximum is " << maxCount);
		obs.insert(obs.end(), (size_t)(maxCount - count) * tokenSize, 0.f);
	}

	RG_ASSERT(obs.size() == GetQuerySize() + (1 + (ballPred ? PRED_SAMPLES : 0) + 2 * maxPlayers - 1) * tokenSize);
}
