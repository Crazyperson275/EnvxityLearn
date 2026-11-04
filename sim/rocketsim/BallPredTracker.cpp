#include "BallPredTracker.h"

RS_NS_START

// Predictions grow in chunks of this many ticks, so small reads don't cause tiny simulations
constexpr size_t PRED_CHUNK_TICKS = 120;

BallPredTracker::BallPredTracker(Arena* arena, size_t numPredTicks, size_t minHorizonTicks)
	: numPredTicks(numPredTicks), minHorizonTicks(RS_MIN(minHorizonTicks, numPredTicks)) {
	// Make ball pred arena (has no cars, only used to roll the ball forward)
	this->ballPredArena = Arena::Create(arena->gameMode);
	lastUpdateTickCount = 0;

	predData.reserve(numPredTicks);
	UpdatePredFromArena(arena);
}

BallPredTracker::~BallPredTracker() {
	delete this->ballPredArena;
}

void BallPredTracker::UpdatePredFromArena(Arena* arena) {
	BallState bs = arena->ball->GetState();

	int ticksSinceLastUpdate = (int)(arena->tickCount - lastUpdateTickCount);
	UpdatePredManual(bs, ticksSinceLastUpdate);
}

void BallPredTracker::UpdatePredManual(const BallState& curBallState, int ticksSinceLastUpdate) {
	// Predict as far ahead as the last step actually read, at least minHorizonTicks
	size_t target = RS_CLAMP((size_t)RS_MAX(demandedTicks, 0), minHorizonTicks, numPredTicks);

	bool reuse = ticksSinceLastUpdate >= 0
		&& (size_t)ticksSinceLastUpdate < predData.size()
		&& predData[ticksSinceLastUpdate].Matches(curBallState);

	if (reuse) {
		// Ball followed the predicted path, the future states are still valid
		numReuseUpdates++;

		if (ticksSinceLastUpdate > 0) {
			// Remove the states from the front that are too old, move the rest to the front
			predData.erase(predData.begin(), predData.begin() + ticksSinceLastUpdate);
			if (predData.size() > target)
				predData.resize(target); // Nobody read this far last step, stop maintaining the extra horizon
		}
	} else {
		// Ball left the predicted path (touch/reset), re-simulate the used horizon in one call
		ballPredArena->ball->SetState(curBallState);
		predData.resize(target);
		predData[0] = curBallState;
		ballPredArena->StepBallTraj((int)target - 1, predData.data() + 1);
		numFullRepreds++;
	}

	// Grow the prediction back out to whatever is being maintained
	ExtendPredTo(target);

	lastUpdateTickCount += ticksSinceLastUpdate;
	demandedTicks = 0;
}

// Grows predData to cover exactly numTicks entries, simulating only the missing tail
void BallPredTracker::ExtendPredTo(size_t numTicks) {
	if (numTicks <= predData.size())
		return;

	BallState lastState = predData.back();
	size_t oldSize = predData.size();
	ballPredArena->ball->SetState(lastState);
	predData.resize(numTicks);
	ballPredArena->StepBallTraj((int)(numTicks - oldSize), predData.data() + oldSize);
}

void BallPredTracker::ForceUpdateAllPred(const BallState& initialBallState) {
	ballPredArena->ball->SetState(initialBallState);
	predData.resize(numPredTicks);
	predData[0] = initialBallState;
	ballPredArena->StepBallTraj((int)numPredTicks - 1, predData.data() + 1);
	demandedTicks = (int)numPredTicks; // Keep the full horizon until the next update says otherwise
	numFullRepreds++;
}

BallState BallPredTracker::GetBallStateForTime(float predTime) {
	if (predData.empty())
		RS_ERR_CLOSE("BallPredTracker::GetBallStateForTime(): Predicted ball data is empty, update prediction before calling");

	int index = (int)RS_CLAMP(predTime / ballPredArena->tickTime, 0.f, (float)(numPredTicks - 1));
	if (index >= (int)predData.size()) {
		// Lazily simulate farther ahead on demand, in chunks so small reads don't cause tiny simulations
		size_t target = RS_MIN(RS_MAX((size_t)index + 1, predData.size() + PRED_CHUNK_TICKS), numPredTicks);
		ExtendPredTo(target);
	}
	demandedTicks = RS_MAX(demandedTicks, index + 1);
	return predData[index];
}

RS_NS_END
