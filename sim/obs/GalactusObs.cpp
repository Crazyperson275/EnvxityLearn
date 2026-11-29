#include "GalactusObs.h"
#include "../state/StateUtil.h"
#include "../rocketsim/BallPredTracker.h"
#include <algorithm>
#include <array>

namespace {
	constexpr int MAX_SLOTS = 8;
	constexpr float BIG_PAD_DISTANCE_GATE = 1500.f;
	constexpr int BIG_PAD_INDICES[] = { 3, 4, 15, 18, 29, 30 };
}

RLGC::FList RLGC::GalactusObs::BuildObs(const Player& player, const GameState& state) {
	FList obs;
	BuildObsInto(player, state, obs);
	return obs;
}

void RLGC::GalactusObs::BuildObsInto(const Player& player, const GameState& state, FList& obs) {
	obs.clear();

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);
	auto& padTimers = state.GetBoostPadTimers(inv);

	obs += ball.pos * POS_COEF;
	obs += ball.vel * VEL_COEF;
	obs += ball.angVel * ANG_VEL_COEF;

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		obs += player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		obs += pads[i] ? 1.f : 1.f / (1.f + padTimers[i]);

	// Offset to the nearest active big pad within range (world axes, team-inverted)
	{
		Vec pos = InvertPhys(player, inv).pos;
		Vec nearest = {};
		float nearestDistSq = BIG_PAD_DISTANCE_GATE * BIG_PAD_DISTANCE_GATE;
		for (int idx : BIG_PAD_INDICES) {
			if (!pads[idx])
				continue;
			Vec padPos = CommonValues::BOOST_LOCATIONS[idx];
			float distSq = pos.DistSq2D(padPos);
			if (distSq <= nearestDistSq) {
				nearestDistSq = distSq;
				nearest = padPos - pos;
			}
		}
		obs += nearest * POS_COEF;
	}

	AddPlayerToObs(obs, player, inv, ball);

	if (maxPlayers > MAX_SLOTS)
		RG_ERR_CLOSE("GalactusObs: maxPlayers can be at most " << MAX_SLOTS);

	std::array<const Player*, MAX_SLOTS> teammates = {}, opponents = {};
	int numTeammates = 0, numOpponents = 0;
	for (auto& other : state.players) {
		if (other.carId == player.carId)
			continue;

		if (other.team == player.team) {
			if (numTeammates >= maxPlayers - 1)
				RG_ERR_CLOSE("GalactusObs: Too many teammates for obs, maximum is " << (maxPlayers - 1));
			teammates[numTeammates++] = &other;
		} else {
			if (numOpponents >= maxPlayers)
				RG_ERR_CLOSE("GalactusObs: Too many opponents for obs, maximum is " << maxPlayers);
			opponents[numOpponents++] = &other;
		}
	}

	if (shuffleSlots) {
		std::shuffle(teammates.begin(), teammates.begin() + (maxPlayers - 1), ::Math::GetRandEngine());
		std::shuffle(opponents.begin(), opponents.begin() + maxPlayers, ::Math::GetRandEngine());
	}

	auto fnAddSlot = [&](const Player* other) {
		if (other)
			AddPlayerToObs(obs, *other, inv, ball);
		else
			for (int i = 0; i < PLAYER_OBS_SIZE; i++)
				obs += 0.f;
	};
	for (int i = 0; i < maxPlayers - 1; i++)
		fnAddSlot(teammates[i]);
	for (int i = 0; i < maxPlayers; i++)
		fnAddSlot(opponents[i]);

	// Ball prediction. Update is a no-op if another consumer already did it this step
	BallPredTracker* pred = state.ballPred;
	if (!pred || !state.lastArena)
		RG_ERR_CLOSE("GalactusObs: the GameState has no ball prediction tracker");
	pred->UpdatePredFromArena(state.lastArena);

	for (int tick : PRED_SAMPLE_TICKS) {
		PhysState predBall = InvertPhys(pred->GetBallStateForTick(tick), inv);
		obs += predBall.pos * POS_COEF;
		obs += predBall.vel * VEL_COEF;
	}
}
