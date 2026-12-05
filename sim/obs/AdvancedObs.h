#pragma once

#include "ObsBuilder.h"

namespace RLGC {
	// NOTE: This not based off of AdvancedObs in Python RLGym, and is specific to GigaLearn
	class AdvancedObs : public ObsBuilder {
	public:

		constexpr static float
			POS_COEF = 1 / 5000.f,
			VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / 3.f;

		// Floats AdvancedObs::AddPlayerToObs() adds per player
		constexpr static int PLAYER_BLOCK_SIZE = 29;

		// Bump when the obs layout changes (field added/removed/reordered/rescaled):
		// the version is saved with models and blocks loading one against a
		// different layout. Distill.py's ADV_HEADER_SIZE/ADV_PLAYER_BLOCK mirror
		// this layout, keep them in sync
		virtual std::string GetVersion() override { return "advancedobs:1"; }

		virtual void AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball);

		virtual FList BuildObs(const Player& player, const GameState& state) override;
		virtual void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

	protected:
		// Scratch for BuildObsInto so the per-player-per-step path doesn't allocate
		// (capacity retained across calls). Safe because each env owns its own
		// builder instance, checked at EnvSet construction
		FList teammatesScratch, opponentsScratch;
	};
}