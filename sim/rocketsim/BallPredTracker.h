#pragma once
#include "Arena.h"

RS_NS_START

// An external tool struct that predicts the ball of a given arena
// Predicts under the assumption that no car will touch the ball, re-predicts when they do
// The horizon is simulated lazily: GetBallStateForTime() only rolls the trajectory as far
// ahead as it is actually read, so a touch only costs the horizon that gets used
struct BallPredTracker {
	Arena* ballPredArena;

	// Physical prediction buffer; logical tick i (i = 0 is the ball state at the last
	// update) lives at predData[headOffset + i]. Consumed ticks are compacted lazily
	// instead of erased on every update, making the per-step front advance amortized O(1)
	std::vector<BallState> predData;
	size_t headOffset = 0;

	size_t numPredTicks;
	size_t minHorizonTicks; // The prediction never shrinks below this many ticks

	int lastUpdateTickCount;

	// Diagnostic counters for the two update paths, for debugging/testing
	uint64_t numFullRepreds = 0;
	uint64_t numReuseUpdates = 0;

	// arena: The arena you want to predict the ball for (BallPredTracker will make a copy of it without the cars)
	// You do not need to make another arena for BallPredTracker, it does that itself
	BallPredTracker(Arena* arena, size_t numPredTicks, size_t minHorizonTicks = 120);
	~BallPredTracker();

	// No copying
	BallPredTracker(const BallPredTracker& other) = delete;
	BallPredTracker& operator=(const BallPredTracker& other) = delete;

	// Number of predicted ticks available since the last update point
	size_t LogicalSize() const { return predData.size() - headOffset; }

	// Update the prediction data from the arena the ball is in, does not need to be called every tick
	// The arena is needed for the current ball state, as well as the tick count to determine time since last update
	void UpdatePredFromArena(Arena* arena);

	// An alternate version of UpdatePred which doesn't require the arena,
	//	but instead you manually provide the current ball state and the ticks since this tracker was last updated
	void UpdatePredManual(const BallState& curBallState, int ticksSinceLastUpdate);

	// Forcefully re-predicts all ticks
	void ForceUpdateAllPred(const BallState& initialBallState);

	// Get the predicted ball state at a given future time delta
	// May simulate more of the trajectory to cover times nobody has asked for before
	const BallState& GetBallStateForTime(float predTime);

	// Same, indexed by whole ticks after the last update point
	const BallState& GetBallStateForTick(int tick);

private:
	// Highest tick + 1 asked for since the last update, demand has to be re-earned every step
	int demandedTicks = 0;

	// Grows the prediction to cover numTicks logical entries, simulating only the missing tail
	void ExtendPredTo(size_t numTicks);
};

RS_NS_END
