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

	// The tracker is shared by several consumers per step: when it's already current,
	// leave it alone so the earlier readers' demand still sizes the next re-prediction
	if (ticksSinceLastUpdate == 0 && LogicalSize() > 0 && predData[headOffset].Matches(bs))
		return;

	UpdatePredManual(bs, ticksSinceLastUpdate);
}

void BallPredTracker::UpdatePredManual(const BallState& curBallState, int ticksSinceLastUpdate) {
	// Predict as far ahead as the last step actually read, at least minHorizonTicks
	size_t target = RS_CLAMP((size_t)RS_MAX(demandedTicks, 0), minHorizonTicks, numPredTicks);

	bool reuse = ticksSinceLastUpdate >= 0
		&& (size_t)ticksSinceLastUpdate < LogicalSize()
		&& predData[headOffset + ticksSinceLastUpdate].Matches(curBallState);

	if (reuse) {
		// Ball followed the predicted path, the future states are still valid
		numReuseUpdates++;

		headOffset += ticksSinceLastUpdate;

		// Compact the consumed prefix once it grows large, so the shift cost stays
		// amortized O(1) per consumed tick instead of a full memmove every update
		if (headOffset >= 2 * PRED_CHUNK_TICKS || headOffset * 2 >= predData.size()) {
			predData.erase(predData.begin(), predData.begin() + headOffset);
			headOffset = 0;
		}

		// NOTE: no shrink back to target - the tail is already simulated, and keeping it
		// avoids re-simulating it whenever demand grows again (common with min-scans).
		// This also keeps each horizon on one continuous rollout, which stays closer to
		// the true ball path than the old shrink -> chunk-resume pattern (each resume
		// round-trips the state through f32 and drifts slightly in ground contact)
	} else {
		// Ball left the predicted path (touch/reset), re-simulate the used horizon in one call
		numFullRepreds++;
		headOffset = 0;
		ballPredArena->ball->SetState(curBallState);
		predData.resize(target);
		predData[0] = curBallState;
		ballPredArena->StepBallTraj((int)target - 1, predData.data() + 1);
	}

	// Grow the prediction out to whatever is being maintained
	ExtendPredTo(target);

	lastUpdateTickCount += ticksSinceLastUpdate;
	demandedTicks = 0;
}

// Grows the prediction to cover numTicks logical entries, simulating only the missing tail
void BallPredTracker::ExtendPredTo(size_t numTicks) {
	size_t logical = LogicalSize();
	if (numTicks <= logical)
		return;

	ballPredArena->ball->SetState(predData.back());
	size_t oldPhysical = predData.size();
	predData.resize(headOffset + numTicks);
	ballPredArena->StepBallTraj((int)(numTicks - logical), predData.data() + oldPhysical);
}

void BallPredTracker::ForceUpdateAllPred(const BallState& initialBallState) {
	headOffset = 0;
	ballPredArena->ball->SetState(initialBallState);
	predData.resize(numPredTicks);
	predData[0] = initialBallState;
	ballPredArena->StepBallTraj((int)numPredTicks - 1, predData.data() + 1);
	demandedTicks = (int)numPredTicks; // Keep the full horizon until the next update says otherwise
	numFullRepreds++;
}

const BallState& BallPredTracker::GetBallStateForTime(float predTime) {
	if (predData.empty())
		RS_ERR_CLOSE("BallPredTracker::GetBallStateForTime(): Predicted ball data is empty, update prediction before calling");

	return GetBallStateForTick((int)RS_CLAMP(predTime / ballPredArena->tickTime, 0.f, (float)(numPredTicks - 1)));
}

const BallState& BallPredTracker::GetBallStateForTick(int tick) {
	if (predData.empty())
		RS_ERR_CLOSE("BallPredTracker::GetBallStateForTick(): Predicted ball data is empty, update prediction before calling");

	int index = RS_CLAMP(tick, 0, (int)numPredTicks - 1);
	if ((size_t)index >= LogicalSize()) {
		// Lazily simulate farther ahead on demand, in chunks so small reads don't cause tiny simulations
		size_t target = RS_MIN(RS_MAX((size_t)index + 1, LogicalSize() + PRED_CHUNK_TICKS), numPredTicks);
		ExtendPredTo(target);
	}
	demandedTicks = RS_MAX(demandedTicks, index + 1);
	return predData[headOffset + index];
}

RS_NS_END
