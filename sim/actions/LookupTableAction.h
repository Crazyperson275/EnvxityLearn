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

		// FNV-1a over the table contents, computed once at construction. Saved with
		// models so a save is never loaded against an edited table silently (the
		// action indices would parse to completely different controls)
		uint64_t tableHash = 0;

		LookupTableAction();

		virtual uint64_t GetTableHash() override { return tableHash; }

		virtual Action ParseAction(int index, const Player& player, const GameState& state) override {
			// Indices come straight from Python; an unmasked argmax or a masking bug
			// must be a catchable error, not an out-of-bounds read
			if (index < 0 || index >= (int)actions.size())
				RG_ERR_CLOSE("LookupTableAction: action index " << index << " is out of range (have " << actions.size() << ")");

			return actions[index];
		}

		virtual int GetActionAmount() override {
			return actions.size();
		}

		virtual std::vector<uint8_t> GetActionMask(const Player& player, const GameState& state) override;
		virtual void GetActionMaskInto(const Player& player, const GameState& state, std::vector<uint8_t>& out) override;
	};
}