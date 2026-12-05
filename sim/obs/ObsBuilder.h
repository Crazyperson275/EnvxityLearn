#pragma once
#include "../state/GameState.h"
#include "../state/Action.h"
#include "../util/Lists.h"

#include <string>

// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/obs_builders/obs_builder.py
namespace RLGC {
	// Blocks shared by the builders' layouts
	inline void AddPrevAction(FList& obs, const Player& player) {
		for (int i = 0; i < Action::ELEM_AMOUNT; i++)
			obs += player.prevAction[i];
	}

	// 1 for an available pad, otherwise a value that approaches 1 as its timer runs out
	inline void AddBoostPadTimers(FList& obs, const std::vector<bool>& pads, const std::vector<float>& padTimers) {
		for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
			obs += pads[i] ? 1.f : 1.f / (1.f + padTimers[i]);
	}

	// Just which pads are available
	inline void AddBoostPadFlags(FList& obs, const std::vector<bool>& pads) {
		for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
			obs += (float)pads[i];
	}

	class ObsBuilder {
	public:
		virtual void Reset(const GameState& initialState) {}

		// Ticks of ball prediction this builder reads from GameState::ballPred (0 = none).
		// EnvSet makes one tracker per arena, shared with every other consumer
		virtual int GetBallPredTicks() { return 0; }

		// NOTE: May be called once during environment initialization to determine policy neuron size
		virtual FList BuildObs(const Player& player, const GameState& state) = 0;

		// Same obs written into a reused buffer, so hot paths don't allocate every call
		// NOTE: Classes that override BuildObs() must override this too
		virtual void BuildObsInto(const Player& player, const GameState& state, FList& out) {
			out = BuildObs(player, state);
		}

		// For attention, 0 = not split
		virtual int GetQuerySize() { return 0; }
		virtual int GetTokenSize() { return 0; }

		// Identity of this obs layout ("name:version"): saved with models and
		// compared whenever a save is loaded against this env (transfer teachers,
		// external opponents), so a model trained on a different layout is a
		// startup error instead of silently garbage observations. The size checks
		// above catch resizes; this catches same-size reorders/semantic changes
		virtual std::string GetVersion() { return "obsbuilder:0"; }
	};
}