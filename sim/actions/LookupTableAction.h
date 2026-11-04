#pragma once
#include "ActionParser.h"

namespace RLGC {

	// Actions match DiscreteAction in RLGymPPO_CPP and lookup_act.py in Python RLGym, but also has action masking
	class LookupTableAction : public ActionParser {
	public:

		std::vector<Action> actions;
		std::vector<uint8_t> groundMask, airMask, jumpMask, boostMask;

		// Precomputed mask for every (onGround, canJump, noBoost) combination,
		// index (onGround ? 0 : 1) * 4 + canJump * 2 + noBoost
		std::vector<std::vector<uint8_t>> maskCombos;

		LookupTableAction();

		virtual Action ParseAction(int index, const Player& player, const GameState& state) override {
			return actions[index];
		}

		virtual int GetActionAmount() override {
			return actions.size();
		}

		virtual std::vector<uint8_t> GetActionMask(const Player& player, const GameState& state) override;
		virtual void GetActionMaskInto(const Player& player, const GameState& state, std::vector<uint8_t>& out) override;
	};
}