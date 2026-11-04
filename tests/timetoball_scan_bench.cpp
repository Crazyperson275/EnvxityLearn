// Standalone bench + equivalence check for PossessionReward's TimeToBall scan:
// old 20-sample loop vs the optimized pruned scan, plus a randomized brute-force
// equivalence check (pruned scan must return exactly what the full exact scan does).
// Build like tests/build_scan_bench.bat (from the repo root). Run: out\timetoball_scan_bench.exe [--verify]

#include <cstdio>
#include <chrono>
#include <cmath>
#include <random>
#include <algorithm>
#include <string>

#include "../sim/rocketsim/MathTypes.h"
#include "../sim/rewards/TimeToPos.h"

using namespace RocketSim;
using namespace RLGC;
using namespace DriveEstimator;

static constexpr float BALL_TOUCH_REACH = 150;
static constexpr int SAMPLE_TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
static constexpr int NUM_SAMPLES = sizeof(SAMPLE_TICKS) / sizeof(SAMPLE_TICKS[0]);

// The scan as the reward class had it originally: every 30 ticks up to 600, full sim each
static float TimeToBallOld(const EstimateCar& car, Vec ball0, Vec ballVel) {
	const float secondsPerTick = 1.0f / 120.0f;
	float ticks = 0, t = 9999;
	while (t > ticks * secondsPerTick && ticks < 600) {
		Vec ballPos = ball0 + ballVel * (ticks * secondsPerTick);
		t = timeToPos3D(car, ballPos, BALL_TOUCH_REACH);
		ticks += 30;
	}
	return t;
}

// Brute-force reference: every sample exactly, no break, no bounds, no cap
static float TimeToBallBrute(const EstimateCar& car, Vec ball0, Vec ballVel) {
	const float secondsPerTick = 1.0f / 120.0f;
	float best = 9999.f;
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float sampleTime = SAMPLE_TICKS[i] * secondsPerTick;
		Vec ballPos = ball0 + ballVel * sampleTime;
		float time = RS_MAX(timeToPos3D(car, ballPos, BALL_TOUCH_REACH), sampleTime);
		if (time < best) best = time;
	}
	return best;
}

// The optimized scan: sample schedule + early break + bound pruning + best-capped sims
static float TimeToBallNew(const EstimateCar& car, Vec ball0, Vec ballVel) {
	const float secondsPerTick = 1.0f / 120.0f;
	float best = 9999.f;
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float sampleTime = SAMPLE_TICKS[i] * secondsPerTick;
		if (i > 0 && best <= sampleTime)
			break;

		Vec ballPos = ball0 + ballVel * sampleTime;
		Vec toBall = ballPos - car.pos;
		float gap = toBall.Length() - BALL_TOUCH_REACH;

		if (i > 0) {
			float bound = RS_MAX(gap, 0.f) / MAX_SPEED;
			bool groundRouteValid = !car.airborne && toBall.z <= BALL_TOUCH_REACH + 60;
			if (!groundRouteValid) {
				float xy = toBall.Length2D(), z = toBall.z;
				float l3 = std::sqrt(xy * xy + z * z);
				float vxy = 0, vz = car.vel.z;
				if (xy > 1)
					vxy = Vec(toBall.x / xy, toBall.y / xy, 0).Dot(car.vel);
				float v0 = l3 > 1 ? RS_MAX((vxy * xy + vz * z) / l3, 0.f) : 0.f;
				float jumpAllowance = 2.f * JUMP_IMMEDIATE_VEL + JUMP_SUSTAIN_ACCEL * JUMP_SUSTAIN_TICKS / 120.f;
				float tau = RS_MIN(car.boost / BOOST_USED_PER_SEC, AERIAL_MAX_TIME);
				float vEnd = RS_MIN(MAX_SPEED, v0 + jumpAllowance + BOOST_ACCEL * tau);

				float target = l3 - BALL_TOUCH_REACH;
				float coverTau = (v0 + vEnd) * 0.5f * tau;
				if (target <= 0)
					bound = 0.f;
				else if (target > coverTau + vEnd * (AERIAL_MAX_TIME - tau))
					bound = 9999.f;
				else if (target <= coverTau) {
					float b = v0 + jumpAllowance * 0.5f;
					bound = (-b + std::sqrt(b * b + BOOST_ACCEL * target)) / BOOST_ACCEL;
				} else {
					bound = tau + (target - coverTau) / vEnd;
				}
			}
			if (RS_MAX(bound, sampleTime) >= best)
				continue;
		}

		float reach = timeToPos3D(car, ballPos, BALL_TOUCH_REACH, best);
		float time = RS_MAX(reach, sampleTime);
		if (time < best)
			best = time;
	}
	return best;
}

static int runScenarios() {
	struct Scenario { const char* name; Vec ball0, ballVel; EstimateCar car; };
	Scenario scenarios[] = {
		{ "ground ball close",  { 0, 1000, 93 },   { 0, -600, 0 },   { { 0, 0, 17 }, { 0, 1200, 0 }, { 0, 1, 0 }, 33, false, true } },
		{ "ball lifting away",  { 0, 1500, 400 },  { 0, 500, 300 },  { { 0, 0, 17 }, { 0, 900, 0 },  { 0, 1, 0 }, 50, false, true } },
		{ "high lob far",       { 0, 3000, 1200 }, { 0, -200, 100 }, { { 0, 0, 17 }, { 0, 600, 0 },  { 0, 1, 0 }, 10, false, true } },
		{ "unreachable lob",    { 0, 4500, 1500 }, { 0, 800, 200 },  { { 0, 0, 17 }, { 0, 300, 0 },  { 0, 1, 0 }, 0,  false, true } },
		{ "airborne chase",     { 2000, 2500, 900 },{ -300, -400, 200 },{ { 500, 1000, 600 }, { 300, 800, 150 }, { 0, 1, 0 }, 45, true, false } },
		{ "ball toward car",    { 0, 3500, 93 },   { 0, -1200, 0 },  { { 0, 0, 17 }, { 0, 1000, 0 }, { 0, 1, 0 }, 100, false, true } },
	};

	const int REPS = 2000;
	for (const Scenario& sc : scenarios) {
		double sumOld = 0, sumNew = 0;
		auto t0 = std::chrono::steady_clock::now();
		for (int r = 0; r < REPS; r++) sumOld += TimeToBallOld(sc.car, sc.ball0, sc.ballVel);
		auto t1 = std::chrono::steady_clock::now();
		for (int r = 0; r < REPS; r++) sumNew += TimeToBallNew(sc.car, sc.ball0, sc.ballVel);
		auto t2 = std::chrono::steady_clock::now();

		double usOld = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS;
		double usNew = std::chrono::duration<double, std::micro>(t2 - t1).count() / REPS;
		printf("%-18s old %7.1f us  new %7.1f us  (%.1fx)   avg result old %8.3f new %8.3f\n",
			sc.name, usOld, usNew, usOld / RS_MAX(usNew, 1e-9), sumOld / REPS, sumNew / REPS);
	}
	printf("\n(note: 'old' is the original scan, which returns 9999 when the ball escapes\n");
	printf("before convergence - the new min-of-samples scan fixes that, so results differ there)\n");
	return 0;
}

// Randomized: pruned scan must match the brute-force scan exactly on every case
static int runVerify() {
	std::mt19937 rng(12345);
	auto rand = [&](float lo, float hi) { return lo + (hi - lo) * (rng() % 10000) / 10000.f; };

	const int CASES = 3000;
	int mismatches = 0;
	double worstDiff = 0;
	for (int c = 0; c < CASES; c++) {
		EstimateCar car;
		car.pos = { rand(-3000, 3000), rand(-4000, 4000), rand(17, 1200) };
		car.vel = { rand(-2300, 2300), rand(-2300, 2300), rand(-2300, 2300) };
		car.forward = Vec(rand(-1, 1), rand(-1, 1), rand(-0.3f, 0.3f));
		float fl = car.forward.Length();
		if (fl < 0.1f) car.forward = { 0, 1, 0 }; else car.forward /= fl;
		car.boost = rand(0, 100);
		car.airborne = car.pos.z > 20;
		car.canDoubleJump = (rng() % 2) == 0;

		Vec ball0 = { rand(-3500, 3500), rand(-4000, 4000), rand(93, 1800) };
		Vec ballVel = { rand(-4000, 4000), rand(-4000, 4000), rand(-1500, 1500) };

		float brute = TimeToBallBrute(car, ball0, ballVel);
		float fast = TimeToBallNew(car, ball0, ballVel);
		double diff = std::abs((double)brute - fast);
		if (diff > worstDiff) worstDiff = diff;
		if (diff > 0.0001f) mismatches++;
	}
	printf("verify: %d / %d randomized cases mismatched, worst diff %.6f s -> %s\n",
		mismatches, CASES, worstDiff, mismatches == 0 ? "PRUNING IS EXACT" : "BUG!");
	return mismatches == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
	if (argc > 1 && std::string(argv[1]) == "--verify")
		return runVerify();
	return runScenarios();
}
