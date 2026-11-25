#pragma once
#include "AdvancedObs.h"

namespace RLGC {
	// AdvancedObs layout (everything AdvancedObs has) with DefaultObsPadded's fixed-size
	// player slots, plus extra derived features.
	//
	// Layout: [advanced header][ball extras][self advanced block][self extras]
	//         then (maxPlayers-1) teammate slots, then maxPlayers opponent slots, each slot being
	//         [present flag][advanced block][extras]. Empty slots are all zeros (flag 0).
	//         Teammate and opponent slots are randomly shuffled each call to prevent slot bias
	//         (shuffleSlots = false turns that off, e.g. for deterministic debugging).
	//
	// distill.py's ENVIXITY_* constants mirror this layout, keep them in sync
	// Extras (all in the team-relative frame, i.e. inverted for orange):
	//   ball:   speed, height, ball->own goal and ball->opp goal in unit direction + distance
	//   player: speed, supersonic, isFlipping, airTime, local dir+dist to ball,
	//           closing speed toward ball, local dir to opp goal, local dir to own goal
	class EnvixityObsPadded : public AdvancedObs {
	public:
		constexpr static int
			BALL_EXTRAS = 2 + 2 * 4,
			PLAYER_EXTRAS = 4 + 4 + 1 + 4 + 3; // speed/supersonic/flipping/airTime, ball dir+dist, closing speed, attack goal dir+dist, own goal dir

		int maxPlayers;
		bool shuffleSlots;

		EnvixityObsPadded(int maxPlayers, bool shuffleSlots = true) : maxPlayers(maxPlayers), shuffleSlots(shuffleSlots) {}

		virtual std::string GetVersion() override { return "envixityobspadded:1"; }

		virtual void AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball) override;

		virtual FList BuildObs(const Player& player, const GameState& state) override;
		virtual void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

	protected:
		std::vector<FList> teammateSlots, opponentSlots;
	};
}
