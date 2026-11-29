#pragma once

#include "AdvancedObs.h"

namespace RLGC {
	// The obs GalactusV2 (GalactusV2/) was trained on: AdvancedObs' header, the nearest
	// active big pad, padded + shuffled player slots, and five ball prediction samples.
	// The prediction is the arena's shared tracker (GameState::ballPred), the same one
	// PossessionReward reads. Stateless, so one instance can serve every arena.
	// Mirrors GalactusV2/inc/RLGymCPP/ObsBuilders/GalactusOBS.cpp, don't change the layout
	class GalactusObs : public AdvancedObs {
	public:
		static constexpr int PLAYER_OBS_SIZE = 29;
		static constexpr int PRED_SAMPLE_TICKS[] = { 30, 60, 120, 180, 240 };

		int maxPlayers; // Per team
		bool shuffleSlots;

		GalactusObs(int maxPlayers = 3, bool shuffleSlots = true)
			: maxPlayers(maxPlayers), shuffleSlots(shuffleSlots) {}

		virtual std::string GetVersion() override { return "galactusobs:1"; }
		virtual int GetBallPredTicks() override { return PRED_SAMPLE_TICKS[4] + 1; }

		virtual FList BuildObs(const Player& player, const GameState& state) override;
		virtual void BuildObsInto(const Player& player, const GameState& state, FList& out) override;
	};
}
