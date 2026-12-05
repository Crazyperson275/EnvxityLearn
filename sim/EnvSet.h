#pragma once
#include "state/GameState.h"
#include "state/Action.h"
#include "terminals/TerminalCondition.h"
#include "rewards/Reward.h"
#include "rewards/ZeroSumReward.h"
#include "obs/ObsBuilder.h"
#include "actions/ActionParser.h"
#include "mutators/StateMutator.h"
#include "rocketsim/BallPredTracker.h"
#include "util/ThreadPool.h"
#include <memory>

namespace RLGC {

	struct EnvCreateResult {
		Arena* arena;
		std::vector<WeightedReward> rewards;
		std::vector<TerminalCondition*> terminalConditions;
		ObsBuilder* obsBuilder;
		ActionParser* actionParser;
		StateMutator* stateMutator;
	};
	typedef std::function<EnvCreateResult(int index)> EnvCreateFn;

struct EnvSetConfig {
	EnvCreateFn envCreateFn;
	int numArenas;
	int tickSkip;
	int actionDelay;
	bool saveRewards;
	// Ticks of ball prediction per shared tracker (GameState::ballPred + EnvSet::getBallPred)
	// Fully lazy: nothing is predicted per-step, trackers only update when read
	// (getBallPred() or a reward calling UpdatePredFromArena itself). 0 disables entirely.
	int ballPredTicks = 0;
	// Capture per-reward per-player raw values during StepSecondHalf for the reward
	// visualizer. Costs one small copy per reward per step, nothing when false.
	bool vizRewards = false;
	// Worker threads: 0 = the shared global pool. > 0 = a pool of its own with this
	// many threads. EnvSets stepped from different Python threads at the same time
	// (overlapped collection + skill matches) need their own: WaitUntilDone() waits
	// for every job in a pool, so on a shared one each thread also waits out the
	// other's batches
	int numThreads = 0;
};

	struct EnvState {
		int numPlayers;
		std::vector<GameState> gameStates;
		std::vector<GameState> prevGameStates;
		DimList2<float> obs;
		DimList2<uint8_t> actionMasks;
		std::vector<float> rewards;
		std::vector<std::vector<float>> lastRewards; // Per arena, from one random player
		std::vector<uint8_t> terminals;

		// Per-arena: all obs rows written since the consumer last looked are finite.
		// Written by whichever job last built that arena's obs (step or reset), so
		// no locking needed; Python checks .all() instead of scanning the obs buffer
		std::vector<uint8_t> obsFinite;

		std::vector<int> arenaPlayerStartIdx = {};

		void Resize(std::vector<Arena*>& arenas) {
			numPlayers = 0;
			for (int i = 0; i < arenas.size(); i++) {
				arenaPlayerStartIdx.push_back(numPlayers);
				numPlayers += arenas[i]->_cars.size();
			}

			gameStates.resize(arenas.size());
			prevGameStates.resize(arenas.size());
			rewards.resize(numPlayers);
			lastRewards.resize(arenas.size());
			terminals.resize(arenas.size());
			obsFinite.resize(arenas.size(), 1);
		}
	};

	struct EnvSet {

		struct CallbackUserInfo {
			RLGC::EnvSet* envSet;
			int arenaIdx;
		};

		std::vector<Arena*> arenas;
		std::vector<GameEventTracker*> eventTrackers;
		std::vector<BallPredTracker*> ballPredTrackers;

		std::vector<CallbackUserInfo*> eventCallbackInfos;

		EnvSetConfig config;

		// Identity of the obs layout and action table (see ObsBuilder::GetVersion /
		// ActionParser::GetTableHash), exposed to Python and saved with models so a
		// save is never loaded against a different environment silently
		std::string obsVersion;
		uint64_t actionTableHash = 0;

		std::vector<std::vector<WeightedReward>> rewards;
		// Parallel to rewards: the reward as a ZeroSumReward*, or NULL. Cast once at
		// construction instead of dynamic_cast-ing every reward every step
		std::vector<std::vector<ZeroSumReward*>> zeroSumRewards;
		std::vector<std::vector<TerminalCondition*>> terminalConditions;
		std::vector<ObsBuilder*> obsBuilders;
		std::vector<ActionParser*> actionParsers;
		std::vector<StateMutator*> stateMutators;

		// Raw (unweighted) reward of every player for every reward, captured from the
		// normal evaluation in StepSecondHalf. [arena][rewardIdx * numArenaPlayers + player]
		// Only filled when config.vizRewards is true.
		// vizRewardValues: the values used for aggregation (zero-sum mixing applied)
		// vizRawValues: the reward's own output before any zero-sum mixing (same as
		//   vizRewardValues for rewards that aren't zero-sum wrappers)
		std::vector<std::vector<float>> vizRewardValues;
		std::vector<std::vector<float>> vizRawValues;

		// Second observation for players driven by a model with its own obs layout and
		// decision rate (GalactusV2). Built only for the flagged players, every altPeriod
		// steps of their arena (counted from its last reset). See SetAltObs()
		ObsBuilder* altObsBuilder = NULL; // Not owned, must be stateless (shared by all arenas)
		int altPeriod = 1;
		std::vector<uint8_t> altPlayers;  // Per player
		DimList2<float> altObs;           // [player, altObsSize], only flagged rows are kept current
		std::vector<int> stepsSinceReset; // Per arena, 0 on the first obs after a reset

		EnvState state = {};

		std::unique_ptr<ThreadPool> ownPool;
		ThreadPool* pool = &g_ThreadPool;

		EnvSet(const EnvSetConfig& config);

		RG_NO_COPY(EnvSet);

		~EnvSet() {
			// Async step jobs (stepFirstHalf) may still be running on the pool and
			// touch the arenas deleted below. Errors are irrelevant at this point
			try {
				pool->WaitUntilDone();
			} catch (...) {}
			for (Arena* arena : arenas)
				delete arena;

			for (auto& eventTracker : eventTrackers)
				delete eventTracker;
			for (auto& eventCallbackInfo : eventCallbackInfos)
				delete eventCallbackInfo;
			for (auto& ballPredTracker : ballPredTrackers)
				delete ballPredTracker;
		}

		////////////////////
		
		// Every step is exactly one StepFirstHalf() then one StepSecondHalf(). A missing
		// first half would silently drop actionDelay ticks per step, so both (and Reset())
		// throw when called out of order
		bool firstHalfPending = false;

		void StepFirstHalf(bool async);
		void StepSecondHalf(const IList& actionIndices, bool async);
		void Sync() { pool->WaitUntilDone(); }
		void ResetArena(int index);
		void Reset();

		// Flags the players that need builder's obs (replacing the previous set; empty =
		// none). altObs rows of flagged players are refreshed when their arena's
		// stepsSinceReset is a multiple of period. Not while a step is running
		void SetAltObs(ObsBuilder* builder, const std::vector<int>& players, int period);
		void BuildAltObs(int arenaIdx);
		// Makes sure the arena has a tracker covering numTicks
		void RequireBallPred(int arenaIdx, int numTicks);

		// Sets one reward's weight in every arena (reward lists are index-aligned
		// across arenas, checked at construction). Used by the Python reward scheduler
		void SetRewardWeight(int rewardIdx, float weight) {
			for (auto& arenaRewards : rewards)
				arenaRewards[rewardIdx].weight = weight;
		}

	private:
		// Construction
		void AddArena(int idx);
		void CheckArenasMatch();
		void AllocateBuffers();

		// The stages of StepSecondHalf() for one arena, in the order they run
		void ApplyActions(int arenaIdx, const IList& actionIndices, std::vector<Action>& actions);
		void SimulateSecondHalf(int arenaIdx, const std::vector<Action>& actions);
		uint8_t UpdateTerminal(int arenaIdx);
		void UpdateRewards(int arenaIdx, uint8_t terminalType);
		void CaptureRewardViz(int arenaIdx, int rewardIdx, const FList& output);
		void SaveLastReward(int arenaIdx, int rewardIdx, const FList& output);
		void UpdateObs(int arenaIdx);
		void UpdateActionMasks(int arenaIdx);
	};
}