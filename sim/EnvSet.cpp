#include "EnvSet.h"
#include <cmath>
#include "rewards/ZeroSumReward.h"
#include <algorithm>

template<bool RLGC::PlayerEventState::* DATA_VAR>
void IncPlayerCounter(Car* car, void* userInfoPtr) {
	if (!car)
		return;

	auto userInfo = (RLGC::EnvSet::CallbackUserInfo*)userInfoPtr;

	auto& gs = userInfo->envSet->state.gameStates[userInfo->arenaIdx];
	for (auto& player : gs.players)
		if (player.carId == car->id)
			(player.eventState.*DATA_VAR) = true;
}

void _ShotEventCallback(Arena* arena, Car* shooter, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::shot>(shooter, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::shotPass>(passer, userInfo);
}

void _GoalEventCallback(Arena* arena, Car* scorer, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::goal>(scorer, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::assist>(passer, userInfo);
}

void _SaveEventCallback(Arena* arena, Car* saver, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::save>(saver, userInfo);
}

void _BumpCallback(Arena* arena, Car* bumper, Car* victim, bool isDemo, void* userInfo) {
	if (bumper->team == victim->team)
		return;

	IncPlayerCounter<&RLGC::PlayerEventState::bump>(bumper, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::bumped>(victim, userInfo);

	if (isDemo) {
		IncPlayerCounter<&RLGC::PlayerEventState::demo>(bumper, userInfo);
		IncPlayerCounter<&RLGC::PlayerEventState::demoed>(victim, userInfo);
	}
}

/////////////////////////////

namespace {
	// Builds one player's obs into its row of dst, false if it has a NaN/inf
	bool WriteObsRow(RLGC::ObsBuilder* builder, const RLGC::Player& player, const RLGC::GameState& gs, RLGC::DimList2<float>& dst, int row) {
		// Reused buffer, so per-step obs building doesn't allocate
		thread_local RLGC::FList obsScratch;
		builder->BuildObsInto(player, gs, obsScratch);
		bool finite = true;
		for (float v : obsScratch)
			finite &= std::isfinite(v);
		dst.Set(row, obsScratch);
		return finite;
	}

	void WriteMaskRow(RLGC::ActionParser* parser, const RLGC::Player& player, const RLGC::GameState& gs, RLGC::DimList2<uint8_t>& dst, int row) {
		thread_local std::vector<uint8_t> maskScratch;
		parser->GetActionMaskInto(player, gs, maskScratch);
		dst.Set(row, maskScratch);
	}
}

RLGC::EnvSet::EnvSet(const EnvSetConfig& config) : config(config) {

	RG_ASSERT(config.tickSkip > 0);
	RG_ASSERT(config.actionDelay >= 0 && config.actionDelay <= config.tickSkip);

	if (config.numThreads > 0) {
		ownPool = std::make_unique<ThreadPool>((unsigned int)config.numThreads);
		pool = ownPool.get();
	}

	// In order, so arenas[idx] matches the arenaIdx the event callbacks use
	for (int i = 0; i < config.numArenas; i++)
		AddArena(i);

	CheckArenasMatch();
	AllocateBuffers();

	// Reset all arenas initially
	pool->StartBatchedJobs([this](int i) { ResetArena(i); }, config.numArenas, false);
}

void RLGC::EnvSet::AddArena(int idx) {
	auto createResult = config.envCreateFn(idx);
	auto arena = createResult.arena;
	arenas.push_back(arena);

	auto callbackInfo = new CallbackUserInfo();
	callbackInfo->arenaIdx = idx;
	callbackInfo->envSet = this;
	eventCallbackInfos.push_back(callbackInfo);
	arena->SetCarBumpCallback(_BumpCallback, callbackInfo);

	if (arena->gameMode != GameMode::HEATSEEKER) {
		GameEventTracker* tracker = new GameEventTracker({});
		eventTrackers.push_back(tracker);

		tracker->SetShotCallback(_ShotEventCallback, callbackInfo);
		tracker->SetGoalCallback(_GoalEventCallback, callbackInfo);
		tracker->SetSaveCallback(_SaveEventCallback, callbackInfo);
	} else {
		eventTrackers.push_back(NULL);
	}

	// One tracker per arena, as long as the longest horizon anything reads
	int predTicks = config.ballPredTicks;
	for (auto& weighted : createResult.rewards)
		predTicks = RS_MAX(predTicks, weighted.reward->GetBallPredTicks());
	predTicks = RS_MAX(predTicks, createResult.obsBuilder->GetBallPredTicks());
	ballPredTrackers.push_back(predTicks > 0 ? new BallPredTracker(arena, predTicks) : NULL);

	rewards.push_back(createResult.rewards);
	// Precompute the zero-sum casts used for reward logging every step
	auto& zeroSums = zeroSumRewards.emplace_back();
	zeroSums.reserve(createResult.rewards.size());
	for (auto& weighted : createResult.rewards)
		zeroSums.push_back(dynamic_cast<ZeroSumReward*>(weighted.reward));

	terminalConditions.push_back(createResult.terminalConditions);
	obsBuilders.push_back(createResult.obsBuilder);
	actionParsers.push_back(createResult.actionParser);
	stateMutators.push_back(createResult.stateMutator);
}

void RLGC::EnvSet::CheckArenasMatch() {
	// Reward lists must be index-aligned across arenas (SetRewardWeight and the
	// reward-logging bindings index every arena with one index); a mismatch is
	// a makeEnv bug, so fail here instead of reading out of bounds later
	for (size_t i = 1; i < rewards.size(); i++) {
		if (rewards[i].size() != rewards[0].size()) {
			RG_ERR_CLOSE("EnvSet: every game needs the same number of rewards "
				<< "(game 0 has " << rewards[0].size() << ", game " << i << " has " << rewards[i].size() << ")");
		}
	}

	// Same deal for the obs builder and action parser identity: one version/hash
	// is saved for the whole EnvSet, so every arena must agree on it
	obsVersion = obsBuilders[0]->GetVersion();
	actionTableHash = actionParsers[0]->GetTableHash();
	for (size_t i = 1; i < arenas.size(); i++) {
		if (obsBuilders[i]->GetVersion() != obsVersion || actionParsers[i]->GetTableHash() != actionTableHash) {
			RG_ERR_CLOSE("EnvSet: every game needs the same obs builder and action parser "
				<< "(game 0 has " << obsVersion << "/hash " << actionTableHash << ", game " << i << " differs)");
		}
	}
}

void RLGC::EnvSet::AllocateBuffers() {
	state.Resize(arenas);
	stepsSinceReset.assign(arenas.size(), 0);
	altPlayers.assign(state.numPlayers, 0);

	// Reward viz capture buffers
	if (config.vizRewards) {
		vizRewardValues.resize(arenas.size());
		vizRawValues.resize(arenas.size());
		for (int i = 0; i < arenas.size(); i++) {
			vizRewardValues[i].assign(rewards[i].size() * arenas[i]->_cars.size(), 0);
			vizRawValues[i].assign(rewards[i].size() * arenas[i]->_cars.size(), 0);
		}
	}

	// Determine obs size and action amount from a test reset of arena 0
	stateMutators[0]->ResetArena(arenas[0]);
	GameState testState = GameState(arenas[0]);
	testState.ballPred = ballPredTrackers[0];
	obsBuilders[0]->Reset(testState);
	if (testState.players.empty())
		RG_ERR_CLOSE("EnvSet: arena 0 has no players, playersPerTeam must be >= 1");
	size_t obsSize = obsBuilders[0]->BuildObs(testState.players[0], testState).size();
	state.obs = DimList2<float>(state.numPlayers, obsSize);
	state.actionMasks = DimList2<uint8_t>(state.numPlayers, actionParsers[0]->GetActionAmount());
}

void RLGC::EnvSet::StepFirstHalf(bool async) {
	if (firstHalfPending)
		RG_ERR_CLOSE("stepFirstHalf() called twice without a stepSecondHalf() in between");
	firstHalfPending = true;

	auto fnStepArena = [&](int arenaIdx) {
		Arena* arena = arenas[arenaIdx];
		auto& gs = state.gameStates[arenaIdx];

		{
			// Set previous gamestates
			// Swap instead of copying: prev gets the full pre-reset state either way,
			// and gs's stale contents are fully overwritten by ResetBeforeStep() and
			// UpdateFromArena() below. The fields UpdateFromArena doesn't touch are
			// restored by hand so gs keeps its running values, exactly like the copy did.
			GameState& prev = state.prevGameStates[arenaIdx];
			// The swapped-in prev's lastTickCount is two steps old; diffing against it
			// would double deltaTime (and the touch-detection tick window), so gs keeps
			// its own, which is exactly one step old
			uint64_t curTickCount = gs.lastTickCount;
			std::swap(prev, gs);
			gs.lastTickCount = curTickCount;
			gs.lastTouchCarID = prev.lastTouchCarID;
			gs.ballPred = prev.ballPred;
			if (gs.players.size() < arena->_cars.size()) {
				// Only on the first step after a reset (prev was emptied then): the
				// placeholder rows are fully overwritten by UpdateFromArena() below,
				// they only exist so action parsing has one row per car
				gs.players.resize(arena->_cars.size());
				// Events fire before that overwrite (bumps during this first-half
				// step, goals/demos in the second half), and the event callbacks
				// dispatch by carId (RocketSim ids start at 1, value-init leaves 0),
				// so stamp the identity fields the dispatch needs. Same pairing
				// UpdateFromCar does later; everything else stays placeholder
				for (size_t i = 0; i < gs.players.size(); i++) {
					gs.players[i].carId = arena->_cars[i]->id;
					gs.players[i].team = arena->_cars[i]->team;
				}
			}
			RG_ASSERT(gs.players.size() == arena->_cars.size());
		}

		gs.ResetBeforeStep();

		// Step arena with old actions. No state pull: nothing reads the wrapper state
		// until after the second half's Step(), which pulls fresh (hit events are
		// still processed from the event buffer)
		arena->Step(config.actionDelay, false);
	};

	pool->StartBatchedJobs(fnStepArena, arenas.size(), async);
}

void RLGC::EnvSet::StepSecondHalf(const IList& actionIndices, bool async) {
	if (!firstHalfPending)
		RG_ERR_CLOSE("stepSecondHalf() called without a stepFirstHalf() before it");
	firstHalfPending = false;

	auto fnStepArena = [&](int arenaIdx) {
		// Reused buffer, so per-step action parsing doesn't allocate
		thread_local std::vector<Action> actionsScratch;
		auto& actions = actionsScratch;
		ApplyActions(arenaIdx, actionIndices, actions);
		SimulateSecondHalf(arenaIdx, actions);

		uint8_t terminalType = UpdateTerminal(arenaIdx);
		UpdateRewards(arenaIdx, terminalType);
		UpdateObs(arenaIdx);

		stepsSinceReset[arenaIdx]++;
		BuildAltObs(arenaIdx);

		UpdateActionMasks(arenaIdx);
	};

	pool->StartBatchedJobs(fnStepArena, arenas.size(), async);
}

void RLGC::EnvSet::ApplyActions(int arenaIdx, const IList& actionIndices, std::vector<Action>& actions) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	actions.resize(gs.players.size());
	auto carItr = arena->_cars.begin();
	for (int i = 0; i < gs.players.size(); i++, carItr++) {
		auto& player = gs.players[i];
		Car* car = *carItr;
		Action action = actionParsers[arenaIdx]->ParseAction(actionIndices[playerStartIdx + i], player, gs);
		car->controls = (CarControls)action;
		actions[i] = action;
	}
}

// Steps with the new actions we got from observing the last state, then updates the gamestate
void RLGC::EnvSet::SimulateSecondHalf(int arenaIdx, const std::vector<Action>& actions) {
	Arena* arena = arenas[arenaIdx];
	arena->Step(config.tickSkip - config.actionDelay);

	if (eventTrackers[arenaIdx])
		eventTrackers[arenaIdx]->Update(arena);

	GameState* gsPrev = &state.prevGameStates[arenaIdx];
	if (gsPrev->IsEmpty())
		gsPrev = NULL;

	state.gameStates[arenaIdx].UpdateFromArena(arena, actions, gsPrev);
}

uint8_t RLGC::EnvSet::UpdateTerminal(int arenaIdx) {
	auto& gs = state.gameStates[arenaIdx];

	// Every condition is called exactly once per step, so no early break.
	// Normal terminals take priority over truncations, they're better information
	uint8_t terminalType = TerminalType::NOT_TERMINAL;
	for (auto cond : terminalConditions[arenaIdx]) {
		if (cond->IsTerminal(gs)) {
			uint8_t curTerminalType = cond->IsTruncation() ? TerminalType::TRUNCATED : TerminalType::NORMAL;
			if (terminalType == TerminalType::NOT_TERMINAL || curTerminalType == TerminalType::NORMAL)
				terminalType = curTerminalType;
		}
	}

	state.terminals[arenaIdx] = terminalType;
	return terminalType;
}

void RLGC::EnvSet::UpdateRewards(int arenaIdx, uint8_t terminalType) {
	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	for (auto& weighted : rewards[arenaIdx])
		weighted.reward->PreStep(gs);

	// Reused buffers, so the per-step reward evaluation doesn't allocate
	thread_local FList allRewardsScratch;
	thread_local FList outputScratch;
	auto& allRewards = allRewardsScratch;
	auto& output = outputScratch;
	allRewards.assign(gs.players.size(), 0);

	for (int rewardIdx = 0; rewardIdx < rewards[arenaIdx].size(); rewardIdx++) {
		auto& weightedReward = rewards[arenaIdx][rewardIdx];
		weightedReward.reward->GetAllRewardsInto(gs, terminalType, output);

		if (config.vizRewards)
			CaptureRewardViz(arenaIdx, rewardIdx, output);

		for (int i = 0; i < gs.players.size(); i++)
			allRewards[i] += output[i] * weightedReward.weight;

		if (config.saveRewards)
			SaveLastReward(arenaIdx, rewardIdx, output);
	}

	for (int i = 0; i < gs.players.size(); i++)
		state.rewards[playerStartIdx + i] = allRewards[i];
}

// Captures the values just computed for the reward visualizer
void RLGC::EnvSet::CaptureRewardViz(int arenaIdx, int rewardIdx, const FList& output) {
	size_t offset = rewardIdx * state.gameStates[arenaIdx].players.size();
	std::copy(output.begin(), output.end(), &vizRewardValues[arenaIdx][offset]);

	// Also capture the reward's own output before zero-sum mixing,
	// from the wrapper's logging buffer (no extra evaluation)
	ZeroSumReward* zeroSum = zeroSumRewards[arenaIdx][rewardIdx];
	const FList& raw = zeroSum ? zeroSum->_lastRewards : output;
	std::copy(raw.begin(), raw.end(), &vizRawValues[arenaIdx][offset]);
}

void RLGC::EnvSet::SaveLastReward(int arenaIdx, int rewardIdx, const FList& output) {
	// We will only take the reward from a random player
	int playerSampleIndex = RocketSim::Math::RandInt(0, output.size());
	float rewardToSave = output[playerSampleIndex];

	// If zero-sum, use the inner reward
	ZeroSumReward* zeroSum = zeroSumRewards[arenaIdx][rewardIdx];
	if (zeroSum)
		rewardToSave = zeroSum->_lastRewards[playerSampleIndex];

	// If needed, initialize last rewards
	if (state.lastRewards[arenaIdx].empty())
		state.lastRewards[arenaIdx].resize(rewards[arenaIdx].size());

	state.lastRewards[arenaIdx][rewardIdx] = rewardToSave;
}

void RLGC::EnvSet::UpdateObs(int arenaIdx) {
	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	bool finite = true;
	for (int i = 0; i < gs.players.size(); i++)
		finite &= WriteObsRow(obsBuilders[arenaIdx], gs.players[i], gs, state.obs, playerStartIdx + i);
	state.obsFinite[arenaIdx] = finite;
}

void RLGC::EnvSet::UpdateActionMasks(int arenaIdx) {
	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	for (int i = 0; i < gs.players.size(); i++)
		WriteMaskRow(actionParsers[arenaIdx], gs.players[i], gs, state.actionMasks, playerStartIdx + i);
}

void RLGC::EnvSet::ResetArena(int index) {
	stateMutators[index]->ResetArena(arenas[index]);
	GameState newState = GameState(arenas[index]);
	// The arena's shared ball pred tracker, reachable from gamestates. Not updated here:
	// prediction is lazy, the next UpdatePredFromArena() call refreshes it (mismatch vs
	// the reset ball forces a full repred)
	newState.ballPred = ballPredTrackers[index];
	state.gameStates[index] = newState;

	// Update event tracker
	if (eventTrackers[index])
		eventTrackers[index]->ResetPersistentInfo();

	// Reset all the other stuff
	obsBuilders[index]->Reset(newState);
	for (auto& cond : terminalConditions[index])
		cond->Reset(newState);
	for (auto& weightedReward : rewards[index])
		weightedReward.reward->Reset(newState);

	// Stale values from before the reset shouldn't show up in the visualizer
	if (config.vizRewards) {
		std::fill(vizRewardValues[index].begin(), vizRewardValues[index].end(), 0);
		std::fill(vizRawValues[index].begin(), vizRawValues[index].end(), 0);
	}

	int playerStartIdx = state.arenaPlayerStartIdx[index];
	bool finite = true;
	for (int i = 0; i < newState.players.size(); i++) {
		finite &= WriteObsRow(obsBuilders[index], newState.players[i], newState, state.obs, playerStartIdx + i);
		WriteMaskRow(actionParsers[index], newState.players[i], newState, state.actionMasks, playerStartIdx + i);
	}
	state.obsFinite[index] = finite;

	stepsSinceReset[index] = 0;
	BuildAltObs(index);

	// Remove previous state
	state.prevGameStates[index].MakeEmpty();
}

void RLGC::EnvSet::Reset() {
	if (firstHalfPending)
		RG_ERR_CLOSE("reset() called between stepFirstHalf() and stepSecondHalf()");
	for (int i = 0; i < arenas.size(); i++)
		if (state.terminals[i])
			pool->StartJobAsync([this, i] { ResetArena(i); });
	std::fill(state.terminals.begin(), state.terminals.end(), 0);
	pool->WaitUntilDone();
}

void RLGC::EnvSet::RequireBallPred(int arenaIdx, int numTicks) {
	auto*& tracker = ballPredTrackers[arenaIdx];
	if (!tracker) {
		tracker = new BallPredTracker(arenas[arenaIdx], numTicks);
		state.gameStates[arenaIdx].ballPred = tracker;
		state.prevGameStates[arenaIdx].ballPred = tracker;
	} else if (tracker->numPredTicks < (size_t)numTicks) {
		tracker->numPredTicks = numTicks; // The horizon is simulated lazily, nothing to redo
	}
}

void RLGC::EnvSet::BuildAltObs(int arenaIdx) {
	if (!altObsBuilder || stepsSinceReset[arenaIdx] % altPeriod != 0)
		return;

	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	bool finite = true;
	for (int i = 0; i < gs.players.size(); i++)
		if (altPlayers[playerStartIdx + i])
			finite &= WriteObsRow(altObsBuilder, gs.players[i], gs, altObs, playerStartIdx + i);
	if (!finite)
		state.obsFinite[arenaIdx] = 0;
}

void RLGC::EnvSet::SetAltObs(ObsBuilder* builder, const std::vector<int>& players, int period) {
	RG_ASSERT(builder && period > 0);
	if (firstHalfPending)
		RG_ERR_CLOSE("SetAltObs() called between stepFirstHalf() and stepSecondHalf()");
	pool->WaitUntilDone();

	altPlayers.assign(state.numPlayers, 0);
	for (int player : players) {
		if (player < 0 || player >= state.numPlayers)
			RG_ERR_CLOSE("SetAltObs(): no player " << player);
		altPlayers[player] = 1;
	}
	altPeriod = period;

	std::vector<int> flagged;
	for (int i = 0; i < arenas.size(); i++) {
		int start = state.arenaPlayerStartIdx[i];
		for (int j = 0; j < arenas[i]->_cars.size(); j++)
			if (altPlayers[start + j]) {
				flagged.push_back(i);
				break;
			}
	}

	if (builder->GetBallPredTicks() > 0)
		for (int i : flagged)
			RequireBallPred(i, builder->GetBallPredTicks());

	if (builder != altObsBuilder) {
		// Size the buffer from one build
		if (builder->GetBallPredTicks() > 0)
			RequireBallPred(0, builder->GetBallPredTicks());
		GameState& gs = state.gameStates[0];
		builder->Reset(gs);
		altObs = DimList2<float>(state.numPlayers, builder->BuildObs(gs.players[0], gs).size());
		altObsBuilder = builder;
	}

	// Arenas between decision steps get theirs at their next one
	for (int i : flagged)
		BuildAltObs(i);
}
