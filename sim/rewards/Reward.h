#pragma once
#include "../state/GameState.h"
#include "../state/Action.h"
#include <cstring>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>
#ifdef __GNUC__
#include <cstdlib>
#include <cxxabi.h>
#endif

// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/reward_function.py
namespace RLGC {
	class Reward {
	private:
		std::string _cachedName = {};

	public:
		virtual void Reset(const GameState& initialState) {}

		virtual void PreStep(const GameState& state) {}

		// Ticks of ball prediction this reward reads from GameState::ballPred (0 = none).
		// EnvSet makes one tracker per arena, shared with every other consumer
		virtual int GetBallPredTicks() { return 0; }

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			throw std::runtime_error("GetReward() is unimplemented");
			return 0;
		}

		// Every player's reward, written into a reused buffer so hot paths don't allocate
		virtual void GetAllRewardsInto(const GameState& state, bool isFinal, std::vector<float>& out) {
			out.resize(state.players.size());
			for (int i = 0; i < state.players.size(); i++) {
				out[i] = GetReward(state.players[i], state, isFinal);
			}
		}

		virtual std::string GetName() {

			if (!_cachedName.empty())
				return _cachedName;

			std::string rewardName = typeid(*this).name();
#ifdef __GNUC__
			// GCC's name() is mangled ("N4RLGC10GoalRewardE"), main.py needs "GoalReward" like on MSVC
			if (char* demangled = abi::__cxa_demangle(rewardName.c_str(), nullptr, nullptr, nullptr)) {
				rewardName = demangled;
				std::free(demangled);
			}
#endif

			// Trim the string to after cetain keys
			{
				constexpr const char* TRIM_KEYS[] = {
					"::", // Namespace separator
					" " // Any spaces
				};
				for (const char* key : TRIM_KEYS) {
					size_t idx = rewardName.rfind(key);
					if (idx == std::string::npos)
						continue;

					rewardName.erase(rewardName.begin(), rewardName.begin() + idx + strlen(key));
				}
			}

			_cachedName = rewardName;
			return rewardName;
		}

		// Optional: append (name, value) debug pairs for the reward visualizer.
		// Only called by the visualization path, never during reward aggregation,
		// so this must not affect reward computation and should only read state
		// that GetReward()/PreStep() already computed.
		virtual void GetDebugInfo(std::vector<std::pair<std::string, float>>& out) {}

		virtual ~Reward() {};
	};

	struct WeightedReward {
		Reward* reward;
		float weight;

		WeightedReward(Reward* reward, float scale) : reward(reward), weight(scale) {}
		WeightedReward(Reward* reward, int scale) : reward(reward), weight(scale) {}
	};
}