#include "EnvixityObsPadded.h"
#include "../state/StateUtil.h"

namespace {
	// Unit direction (3) + distance (1, scaled) of a local-frame vector
	void AddDirDist(RLGC::FList& obs, const Vec& v, float distCoef) {
		float len = v.Length();
		obs += (len > 1e-3f) ? v / len : Vec(0, 0, 0);
		obs += len * distCoef;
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

RLGC::FList RLGC::EnvixityObsPadded::BuildObs(const Player& player, const GameState& state) {
	FList obs;
	BuildObsInto(player, state, obs);
	return obs;
}

void RLGC::EnvixityObsPadded::BuildObsInto(const Player& player, const GameState& state, FList& obs) {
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

	// Ball extras (global frame): speed, height, and where each goal is relative to the ball
	obs += ball.vel.Length() * VEL_COEF;
	obs += ball.pos.z * POS_COEF;
	AddDirDist(obs, CommonValues::ORANGE_GOAL_CENTER - ball.pos, POS_COEF); // Attack goal
	AddDirDist(obs, CommonValues::BLUE_GOAL_CENTER - ball.pos, POS_COEF);   // Own goal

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
}
