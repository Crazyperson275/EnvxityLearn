#include "LookupTableAction.h"
#include <cstring>

RLGC::LookupTableAction::LookupTableAction() {
	constexpr float
		// Boolean input
		R_B[] = { 0, 1 },

		R_F[] = { -1, 0, 1 };

	// TODO: Use std permutations here or whatever			

	// Ground
	for (float throttle : R_F) {
		for (float steer : R_F) {
			for (float boost : R_B) {
				for (float handbrake : R_B) {
					// Prevent useless throttle when boosting
					if (boost == 1 && throttle != 1)
						continue;

					actions.push_back(
						{
							throttle, steer, 0, steer, 0, 0, boost, handbrake
						}
					);
				}
			}
		}
	}

	int numGroundActions = actions.size();

	// Aerial
	for (float pitch : R_F) {
		for (float yaw : R_F) {
			for (float roll : R_F) {
				for (float jump : R_B) {
					for (float boost : R_B) {
						// Only need roll for sideflip
						if (jump == 1 && yaw != 0)
							continue;

						// Duplicate with ground
						if (pitch == roll && roll == jump && jump == 0)
							continue;

						// Enable handbrake for potential wavedashes
						float handbrake = (jump == 1) && (pitch != 0 || yaw != 0 || roll != 0);

						actions.push_back(
							{
								boost, yaw, pitch, yaw, roll, jump, boost, handbrake
							}
						);
					}
				}
			}
		}
	}

	groundMask.resize(actions.size());
	airMask.resize(actions.size());
	jumpMask.resize(actions.size());
	boostMask.resize(actions.size());

	for (int i = 0; i < actions.size(); i++) {
		Action& action = actions[i];

		if (action.jump)
			jumpMask[i] = true;

		if (action.boost)
			boostMask[i] = true;

		if (i < numGroundActions)
			groundMask[i] = true;

		if (i >= numGroundActions && !action.jump)
			airMask[i] = true;

		// Add additional yaw-only actions to air mask
		// These actions were skipped during air action generation to prevent duplicates
		if (i < numGroundActions) {
			if (action.throttle == action.boost && (action.yaw != 0) == action.handbrake) {
				airMask[i] = true;
			}
		}
	}

	// Precompute the mask for every player state combination, applying the same
	// masks in the same order the per-call version used (base, then boost
	// removal, then jump re-add)
	maskCombos.resize(8);
	for (int combo = 0; combo < 8; combo++) {
		bool onGround = (combo / 4) == 0;
		bool canJump = (combo / 2) % 2;
		bool noBoost = combo % 2;

		auto& result = maskCombos[combo];
		result.assign(actions.size(), false);
		auto& base = onGround ? groundMask : airMask;
		for (int i = 0; i < actions.size(); i++)
			result[i] |= base[i];

		if (noBoost)
			for (int i = 0; i < actions.size(); i++)
				result[i] &= ~boostMask[i];

		if (canJump)
			for (int i = 0; i < actions.size(); i++)
				result[i] |= jumpMask[i];
	}

	// Hash the exact contents (float bit patterns + mask combos), not the generator
	// code, so it only changes when the table a model was trained on actually changes
	uint64_t hash = 14695981039346656037ull;
	auto fnv = [&hash](const void* data, size_t size) {
		auto bytes = (const uint8_t*)data;
		for (size_t i = 0; i < size; i++) {
			hash ^= bytes[i];
			hash *= 1099511628211ull;
		}
	};
	for (const Action& action : actions) {
		const float* vals = action.begin();
		for (size_t i = 0; i < Action::ELEM_AMOUNT; i++) {
			uint32_t bits;
			memcpy(&bits, vals + i, sizeof(bits));
			fnv(&bits, sizeof(bits));
		}
	}
	for (const auto& combo : maskCombos)
		fnv(combo.data(), combo.size() * sizeof(combo[0]));
	tableHash = hash;
}

void RLGC::LookupTableAction::GetActionMaskInto(const Player& player, const GameState& state, std::vector<uint8_t>& out) {
	bool isTurtled = player.worldContact.hasContact && player.worldContact.contactNormal.z > 0.9f;
	bool canJump = player.HasFlipOrJump() || isTurtled;
	int combo = (player.isOnGround ? 0 : 4) | (canJump ? 2 : 0) | (player.boost == 0 ? 1 : 0);
	out = maskCombos[combo];
}

std::vector<uint8_t> RLGC::LookupTableAction::GetActionMask(const Player& player, const GameState& state) {
	std::vector<uint8_t> result;
	GetActionMaskInto(player, state, result);
	return result;
}
