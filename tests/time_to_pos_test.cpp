// Ground-truth validation for RLGC::timeToPos (sim/rewards/TimeToPos.h).
// Drives real RocketSim arenas along the +Y axis and compares the predicted
// arrival times of the old and new estimators against the simulated ones.
//
// Build (from repo root): tests\build_time_to_pos_test.bat
// Run   (from repo root): out\time_to_pos_test.exe

#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rewards/TimeToPos.h"

using namespace RocketSim;
using namespace RLGC;

// ---------------------------------------------------------------------------
// The original (pre-improvement) implementation, kept verbatim for comparison
// ---------------------------------------------------------------------------
static float timeToPosOld(float dist, float vel, float rotTime, int boost) {
	constexpr float STEP_INTERVAL = 1 / 60.f;
	constexpr int DIST_REACH_THRESH = 80;
	constexpr int FLIP_FORCE = 495;
	constexpr int BREAK_ACCEL = 3500;
	constexpr int DRIVE_ACCEL = 800;
	constexpr float BOOST_ACCEL = 991.667f;
	constexpr int MAX_DRIVE_SPEED = 1410;
	constexpr int MAX_TOTAL_SPEED = 2300;
	constexpr float BOOST_PER_SEC = 33.3333f;
	float t = 0;

	for (float curDist = dist, curVel = vel, curBoost = boost;
		curDist > DIST_REACH_THRESH;
		t += STEP_INTERVAL, curDist -= curVel * STEP_INTERVAL) {

		bool hasRotated = t >= rotTime;

		if (curVel < MAX_TOTAL_SPEED && t == 0) {
			curVel += FLIP_FORCE;
		}

		if (curVel < 0) {
			curVel += (BREAK_ACCEL + ((curBoost > 0) ? (BOOST_ACCEL * hasRotated) : 0)) * STEP_INTERVAL;
		}
		else if (curVel < MAX_DRIVE_SPEED) {
			curVel += (DRIVE_ACCEL + ((curBoost > 0) ? (BOOST_ACCEL * hasRotated) : 0)) * STEP_INTERVAL;
		}
		else if (curVel < MAX_TOTAL_SPEED) {
			curVel += ((curBoost > 0) ? (BOOST_ACCEL * hasRotated) : 0) * STEP_INTERVAL;
		}
		else {
			return t + (curDist / curVel);
		}

		curBoost += 15 * STEP_INTERVAL;

		if (curBoost > 0 && hasRotated) {
			curBoost -= BOOST_PER_SEC * STEP_INTERVAL;
			if (curBoost < 0) curBoost = 0;
		}
	}

	return t;
}

// ---------------------------------------------------------------------------
// Rollout harness
// ---------------------------------------------------------------------------

// Spawn is chosen per-case so the car never gets near a wall: enough runway ahead
// for the distance, and (for backward-start velocities) ~2.5k uu of room behind.
static float SpawnYFor(float dist) {
	return std::clamp(5120.f - dist - 150.f, -4608.f, 3000.f);
}

// Pitch sign for a forward dodge, auto-detected at startup
static float forwardDodgePitch = -1;

// Dodge press timing: jump held 3 ticks, then wheels keep suspension contact for
// ~9 more ticks of rise; the dodge only registers once the car is actually airborne
const int DODGE_PRESS_TICK = 10;

// Debug: dump per-tick car state for a dodge attempt, to trace the jump/flip chain
static void DebugDodgeSequence() {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}
	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = { 0, 0, RLConst::CAR_SPAWN_REST_Z };
	st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 });
	st.vel = { 0, 900, 0 };
	st.boost = 100;
	st.isOnGround = true;
	car->SetState(st);

	printf("%4s %8s %8s %6s %4s %5s %5s %5s %5s %5s %5s\n",
		"tick", "vel.y", "vel.z", "z", "gnd", "jmpd", "jmpg", "flip", "flipg", "ctlJ", "ctlP");
	for (int tick = 0; tick < 12; tick++) {
		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.boost = true;
		ctl.jump = false;
		ctl.pitch = 0;
		if (tick >= 0 && tick < 3) ctl.jump = true;
		else if (tick == 10) { ctl.jump = true; ctl.pitch = forwardDodgePitch; }

		arena->Step();
		CarState s = car->GetState();
		printf("%4d %8.0f %8.0f %6.1f %4d %5d %5d %5d %5d %5d %5.0f\n",
			tick, s.vel.y, s.vel.z, s.pos.z,
			s.isOnGround, s.hasJumped, s.isJumping, s.hasFlipped, s.isFlipping,
			(int)ctl.jump, ctl.pitch);
	}
	delete arena;
}

struct Case {
	float dist, vel, rotTime;
	int boost;
	bool useFlip;
};

struct Result {
	float truth; // simulated arrival time, negative if never reached
	float oldPred;
	float newPred;
};

// Simulates the car driving toward spawnY + dist and returns the tick-interpolated
// arrival time. Throttle is held from tick 0 (matching the estimator's semantics);
// boost and the dodge start once rotTime has elapsed.
// If velBefore/velAfter are given, they receive the velocity right before/after the dodge tick.
static Result Rollout(const Case& c, float* velBefore = nullptr, float* velAfter = nullptr) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);

	// Keep the ball out of the lane
	BallState ballState;
	ballState.pos = { 0, -20000, 2000 };
	arena->ball->SetState(ballState);

	// Keep boost pads out of the lane (their 1s cooldown expires, so refresh periodically)
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}

	const float SPAWN_Y = SpawnYFor(c.dist);
	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = { 0, SPAWN_Y, RLConst::CAR_SPAWN_REST_Z };
	st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 });
	st.vel = { 0, c.vel, 0 };
	st.boost = (float)c.boost;
	st.isOnGround = true;
	car->SetState(st);

	const float TARGET_Y = SPAWN_Y + c.dist;
	const float TICK = 1 / 120.f;
	const int FLIP_START_TICK = (int)std::ceil(c.rotTime * 120);
	const int MAX_TICKS = 60 * 120;

	float prevY = SPAWN_Y, y = SPAWN_Y;
	int reachedTick = -1;
	bool flipOK = false; // decided once, at the first rotated tick, like the estimator
	for (int tick = 0; tick < MAX_TICKS; tick++) {
		{
			// Keep pads dead every tick - their 1s cooldown expires between sparser refreshes
			for (BoostPad* pad : arena->GetBoostPads()) {
				if (pad->GetState().isActive) {
					BoostPadState s;
					s.isActive = false;
					s.cooldown = 1;
					pad->SetState(s);
				}
			}
		}

		float t = tick * TICK;
		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.boost = t >= c.rotTime;
		ctl.jump = false;
		ctl.pitch = 0;
		if (c.useFlip && t >= c.rotTime) {
			int ft = tick - FLIP_START_TICK;
			if (ft == 0) {
				// Same policy as the estimator: decide from the speed when facing the target.
				// The whole jump is skipped when it won't pay off - an airborne car can't
				// brake or use wheel throttle, so a doomed flip attempt would poison the run.
				flipOK = RLGC::DriveEstimator::ShouldFlip(car->GetState().vel.y);
			}
			if (flipOK) {
				if (ft >= 0 && ft < 3) {
					ctl.jump = true; // hold the jump
				} else if (ft == DODGE_PRESS_TICK) {
					// Dodge press: only registers once the wheels lose contact (~9 ticks in).
					// Single tick only - holding pitch would flip-cancel and wreck the landing.
					ctl.jump = true;
					ctl.pitch = forwardDodgePitch;
				}
			}
		}

		if (velBefore && c.useFlip && tick == FLIP_START_TICK + DODGE_PRESS_TICK - 2)
			*velBefore = car->GetState().vel.y;
		if (velAfter && c.useFlip && tick == FLIP_START_TICK + DODGE_PRESS_TICK + 2)
			*velAfter = car->GetState().vel.y;

		arena->Step();

		prevY = y;
		y = car->GetState().pos.y;
		if (y >= TARGET_Y) {
			reachedTick = tick + 1;
			break;
		}
	}

	Result r;
	r.oldPred = timeToPosOld(c.dist, c.vel, c.rotTime, c.boost);
	r.newPred = timeToPos(c.dist, c.vel, c.rotTime, c.boost);
	if (reachedTick > 0 && y > prevY)
		r.truth = (reachedTick - 1) * TICK + (TARGET_Y - prevY) / (y - prevY) * TICK;
	else
		r.truth = -1;

	delete arena;
	return r;
}

// ---------------------------------------------------------------------------
// Stats & reporting
// ---------------------------------------------------------------------------
struct Stats {
	std::vector<float> oldErrs, newErrs;
	std::vector<Case> cases; // stored by value: rollouts use loop-local cases
	std::vector<Result> results;

	void Add(const Case& c, const Result& r) {
		if (r.truth < 0) return;
		oldErrs.push_back(std::abs(r.oldPred - r.truth));
		newErrs.push_back(std::abs(r.newPred - r.truth));
		cases.push_back(c);
		results.push_back(r);
	}

	static float Percentile(std::vector<float> v, float p) {
		if (v.empty()) return 0;
		std::sort(v.begin(), v.end());
		size_t idx = (size_t)std::min((float)(v.size() - 1), p * v.size());
		return v[idx];
	}

	float Mean(const std::vector<float>& v) const {
		float sum = 0;
		for (float e : v) sum += e;
		return v.empty() ? 0 : sum / v.size();
	}

	void Report(const char* name) const {
		printf("\n== %s (%zu cases) ==\n", name, oldErrs.size());
		printf("%-6s %10s %10s %10s %10s\n", "", "mean", "p50", "p95", "max");
		printf("%-6s %10.3f %10.3f %10.3f %10.3f\n", "old", Mean(oldErrs), Percentile(oldErrs, 0.5f), Percentile(oldErrs, 0.95f), Percentile(oldErrs, 1.0f));
		printf("%-6s %10.3f %10.3f %10.3f %10.3f\n", "new", Mean(newErrs), Percentile(newErrs, 0.5f), Percentile(newErrs, 0.95f), Percentile(newErrs, 1.0f));
	}

	// Table of individual cases where the old estimate was worst (or new regressed)
	void ReportWorst(int n) const {
		std::vector<size_t> order(oldErrs.size());
		for (size_t i = 0; i < order.size(); i++) order[i] = i;
		std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return newErrs[a] > newErrs[b]; });

		printf("\n  worst %d cases (dist, vel, rotTime, boost -> truth | old err | new err):\n", n);
		for (int i = 0; i < std::min((int)order.size(), n); i++) {
			size_t idx = order[i];
			const Case& c = cases[idx];
			printf("  %6.0f %7.0f %7.2f %5d -> %6.3f | %6.3f | %6.3f\n",
				c.dist, c.vel, c.rotTime, c.boost, results[idx].truth, oldErrs[idx], newErrs[idx]);
		}
	}
};

// ---------------------------------------------------------------------------
// Suites
// ---------------------------------------------------------------------------

static const float DISTS[] = { 200, 500, 1000, 2000, 3000, 5000, 8000 };
static const float VELS[] = { 0, 300, 600, 900, 1200, 1410, 1600, 2000, 2300, -500, -1000 };
static const int BOOSTS[] = { 0, 12, 33, 66, 100 };

int main(int argc, char** argv) {
	RocketSim::Init("collision_meshes", true);
	bool verbose = argc > 1; // pass any arg to dump dodge trace + trajectories

	// --- Sanity checks that don't need rollouts ---
	{
		struct { const char* name; float got, want; } checks[] = {
			{ "t(dist=0)", timeToPos(0, 500, 0, 50), 0 },
			{ "t(dist<0)", timeToPos(-100, 500, 0, 50), 0 },
			{ "t(1000 @ supersonic)", timeToPos(1000, 2300, 0, 0), 1000.f / 2300.f },
			{ "t(500 @ supersonic)", timeToPos(500, 2300, 0, 0), 500.f / 2300.f },
		};
		int failed = 0;
		for (auto& c : checks) {
			bool ok = std::abs(c.got - c.want) < 1e-4f;
			printf("[%s] %s = %.5f (want %.5f)\n", ok ? "ok" : "FAIL", c.name, c.got, c.want);
			failed += !ok;
		}
		// Monotonicity
		bool mono = timeToPos(1000, 600, 0, 50) < timeToPos(2000, 600, 0, 50);
		bool boostHelps = timeToPos(2000, 600, 0, 0) > timeToPos(2000, 600, 0, 100);
		printf("[%s] monotone in dist\n", mono ? "ok" : "FAIL");
		printf("[%s] more boost -> less time\n", boostHelps ? "ok" : "FAIL");
		failed += !mono + !boostHelps;
		if (failed) {
			printf("\n%d sanity checks failed, aborting.\n", failed);
			return 1;
		}
	}

	// --- Debug: trace the jump/flip input chain ---
	if (verbose) DebugDodgeSequence();

	// --- Auto-detect the pitch sign for a forward dodge via the velocity kick ---
	{
		Case probe{ 1000, 900, 0, 100, true };
		float bestPitch = forwardDodgePitch, bestKick = 0;
		for (float pitch : { -1.f, 1.f }) {
			forwardDodgePitch = pitch;
			float velBefore, velAfter;
			Result r = Rollout(probe, &velBefore, &velAfter);
			float kick = velAfter - velBefore;
			printf("  probe pitch=%.0f: vel %.0f -> %.0f (kick %+.0f), t=%.3f\n",
				pitch, velBefore, velAfter, kick, r.truth);
			if (kick > bestKick) {
				bestKick = kick;
				bestPitch = pitch;
			}
		}
		forwardDodgePitch = bestPitch;
		printf("Forward dodge pitch = %.0f (kick %+.0f uu/s)\n", forwardDodgePitch, bestKick);
	}

	// --- Diagnostic: trajectory dump vs model prediction for a few key cases ---
	if (verbose) {
		auto DumpTrajectory = [&](const Case& diag, const char* tag) {
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			for (BoostPad* pad : arena->GetBoostPads()) {
				BoostPadState s;
				s.isActive = false;
				s.cooldown = 1;
				pad->SetState(s);
			}
			Car* car = arena->AddCar(Team::BLUE);
			CarState st;
			st.pos = { 0, SpawnYFor(diag.dist), RLConst::CAR_SPAWN_REST_Z };
			st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 });
			st.vel = { 0, diag.vel, 0 };
			st.boost = (float)diag.boost;
			st.isOnGround = true;
			car->SetState(st);
			Result r = Rollout(diag);
			printf("diag %s (%.0f, %.0f, %.2f, %d): truth=%.3f old=%.3f new=%.3f\n",
				tag, diag.dist, diag.vel, diag.rotTime, diag.boost, r.truth,
				timeToPosOld(diag.dist, diag.vel, diag.rotTime, diag.boost),
				timeToPos(diag.dist, diag.vel, diag.rotTime, diag.boost));
			printf("%5s %9s %8s %5s %5s\n", "tick", "y", "vel.y", "z", "gnd");
			const int FLIP_START_TICK = (int)std::ceil(diag.rotTime * 120);
			for (int tick = 0; tick <= 500; tick++) {
				float t = tick * (1 / 120.f);
				CarControls& ctl = car->controls;
				ctl.throttle = 1;
				ctl.boost = t >= diag.rotTime;
				ctl.jump = false;
				ctl.pitch = 0;
				if (diag.useFlip && t >= diag.rotTime) {
					int ft = tick - FLIP_START_TICK;
					if (ft >= 0 && ft < 3) ctl.jump = true;
					else if (ft == DODGE_PRESS_TICK) { ctl.jump = true; ctl.pitch = forwardDodgePitch; }
				}
				arena->Step();
				if (tick % 50 == 0) {
					CarState s = car->GetState();
					printf("%5d %9.0f %8.0f %5.0f %5d\n", tick, s.pos.y, s.vel.y, s.pos.z, s.isOnGround);
				}
			}
			delete arena;
		};
		DumpTrajectory({ 8000, 1410, 0, 33, true }, "flip v0=1410 b33");
		DumpTrajectory({ 8000, 1410, 0, 0, true }, "flip v0=1410 b0");
	}

	Stats full;

	// --- Suite 1: full grid, straight line from rest/rolling speeds ---
	{
		Stats s;
		for (float dist : DISTS)
			for (float vel : VELS)
				for (int boost : BOOSTS) {
					Case c{ dist, vel, 0, boost, true };
					s.Add(c, Rollout(c));
				}
		s.Report("Suite 1: grid (dist x vel x boost), rotTime=0, with flip");
		s.ReportWorst(10);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	// --- Suite 2: rotation delay ---
	{
		Stats s;
		const float rotTimes[] = { 0.033f, 0.1f, 0.25f, 0.5f };
		for (float rotTime : rotTimes)
			for (float dist : { 1000.f, 3000.f })
				for (float vel : { 0.f, 600.f, 1200.f })
					for (int boost : { 0, 50 }) {
						Case c{ dist, vel, rotTime, boost, true };
						s.Add(c, Rollout(c));
					}
		s.Report("Suite 2: rotation delay (rotTime 0.033-0.5s)");
		s.ReportWorst(8);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	// --- Suite 3: edge cases ---
	{
		Stats s;
		Case edges[] = {
			{ 5, 0, 0, 0, true },        // tiny distance
			{ 50, 0, 0, 0, true },       // sub-threshold distance (old returns 0 here!)
			{ 79, 100, 0, 0, true },     // old threshold boundary
			{ 81, 100, 0, 0, true },
			{ 500, -2000, 0, 100, true },// fast approach from behind
			{ 3000, 2300, 0, 0, true },  // already supersonic
			{ 3000, 0, 0, 1, true },     // nearly empty tank
			{ 3000, 0, 0, 3, true },
			{ 8000, 0, 0, 100, true },   // full runway
			{ 200, 0, 0, 100, false },   // no flip allowed
			{ 2000, 600, 0, 50, false }, // no flip, mid speed
		};
		for (const Case& c : edges)
			s.Add(c, Rollout(c));
		s.Report("Suite 3: edge cases");
		s.ReportWorst(11);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	full.Report("TOTAL");
	full.ReportWorst(15);

	int regressions = 0;
	for (size_t i = 0; i < full.newErrs.size(); i++)
		if (full.newErrs[i] > full.oldErrs[i] + 0.05f) regressions++;
	printf("\nCases where the new estimator got >50ms worse: %d / %zu\n", regressions, full.newErrs.size());

	float oldMean = full.Mean(full.oldErrs), newMean = full.Mean(full.newErrs);
	printf("Mean error: old %.3fs -> new %.3fs (%.0f%% reduction)\n",
		oldMean, newMean, 100 * (1 - newMean / oldMean));

	return 0;
}
