// Verifies the suspected i=0 bug in PossessionReward::TimeToBall:
// the arrival-lower-bound check was guarded by `if (i > 0)`, so sample 0 (the
// ball's CURRENT position) was fed to timeToPos3D with maxTime = sampleTime = 0.
// timeToPos's loop condition `t < maxTime` then skips the whole simulation and
// returns 0 - a spurious "touch at t=0" for any grounded player / low ball
// beyond the 150uu touch reach. This compares the OLD (buggy) scan verbatim
// against the fixed scan (bound applied at all samples, what
// tests/possession_scan_test.cpp actually validated), plus an end-to-end check
// of the real PossessionReward class through PreStep/GetDebugInfo.
//
// Build (from repo root): tests\build_verify_i0_bug.bat
// Run: out\verify_i0_bug.exe

#include <cstdio>
#include <cmath>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rocketsim/BallPredTracker.h"
#include "../sim/rewards/TimeToPos.h"
#include "../sim/rewards/CommonRewards.h"

using namespace RocketSim;
using namespace RLGC;

static constexpr float BALL_TOUCH_REACH = 150;
static constexpr int SAMPLE_TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
static constexpr int NUM_SAMPLES = sizeof(SAMPLE_TICKS) / sizeof(SAMPLE_TICKS[0]);

// Arrival-time lower bound, copied from PossessionReward::TimeToBall
static float ArrivalLowerBound(const EstimateCar& car, Vec ballPos) {
	Vec toBall = ballPos - car.pos;
	float gap = toBall.Length() - BALL_TOUCH_REACH;

	float bound = RS_MAX(gap, 0.f) / DriveEstimator::MAX_SPEED;
	bool groundRouteValid = !car.airborne && toBall.z <= BALL_TOUCH_REACH + 60;
	if (!groundRouteValid) {
		float xy = toBall.Length2D(), z = toBall.z;
		float l3 = std::sqrt(xy * xy + z * z);
		float vxy = 0, vz = car.vel.z;
		if (xy > 1)
			vxy = Vec(toBall.x / xy, toBall.y / xy, 0).Dot(car.vel);
		float v0 = l3 > 1 ? RS_MAX((vxy * xy + vz * z) / l3, 0.f) : 0.f;
		float jumpAllowance = 2.f * DriveEstimator::JUMP_IMMEDIATE_VEL
			+ DriveEstimator::JUMP_SUSTAIN_ACCEL * DriveEstimator::JUMP_SUSTAIN_TICKS / 120.f;
		float tau = RS_MIN(car.boost / DriveEstimator::BOOST_USED_PER_SEC, DriveEstimator::AERIAL_MAX_TIME);
		float vEnd = RS_MIN(DriveEstimator::MAX_SPEED, v0 + jumpAllowance + DriveEstimator::BOOST_ACCEL * tau);

		float target = l3 - BALL_TOUCH_REACH;
		float coverTau = (v0 + vEnd) * 0.5f * tau;
		if (target <= 0)
			bound = 0.f;
		else if (target > coverTau + vEnd * (DriveEstimator::AERIAL_MAX_TIME - tau))
			bound = 9999.f;
		else if (target <= coverTau) {
			float b = v0 + jumpAllowance * 0.5f;
			bound = (-b + std::sqrt(b * b + DriveEstimator::BOOST_ACCEL * target))
				/ DriveEstimator::BOOST_ACCEL;
		} else {
			bound = tau + (target - coverTau) / vEnd;
		}
	}
	return bound;
}

// The OLD (pre-fix) TimeToBall scan, kept verbatim to demonstrate the bug (bound guarded by i > 0)
static float OldBuggyScan(const EstimateCar& car, BallPredTracker* bpt, float cap = 9999.f) {
	const float secondsPerTick = 1.0f / 120.0f;

	float best = RS_MIN(9999.f, cap);
	float prevSampleTime = 0.f;
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float sampleTime = SAMPLE_TICKS[i] * secondsPerTick;
		if (i > 0 && best <= prevSampleTime)
			break;

		const BallState& ballPredState = bpt->GetBallStateForTime(SAMPLE_TICKS[i] * secondsPerTick);

		if (i > 0) {
			Vec toBall = ballPredState.pos - car.pos;
			float gap = toBall.Length() - BALL_TOUCH_REACH;

			float bound = RS_MAX(gap, 0.f) / DriveEstimator::MAX_SPEED;
			bool groundRouteValid = !car.airborne && toBall.z <= BALL_TOUCH_REACH + 60;
			if (!groundRouteValid) {
				float xy = toBall.Length2D(), z = toBall.z;
				float l3 = std::sqrt(xy * xy + z * z);
				float vxy = 0, vz = car.vel.z;
				if (xy > 1)
					vxy = Vec(toBall.x / xy, toBall.y / xy, 0).Dot(car.vel);
				float v0 = l3 > 1 ? RS_MAX((vxy * xy + vz * z) / l3, 0.f) : 0.f;
				float jumpAllowance = 2.f * DriveEstimator::JUMP_IMMEDIATE_VEL
					+ DriveEstimator::JUMP_SUSTAIN_ACCEL * DriveEstimator::JUMP_SUSTAIN_TICKS / 120.f;
				float tau = RS_MIN(car.boost / DriveEstimator::BOOST_USED_PER_SEC, DriveEstimator::AERIAL_MAX_TIME);
				float vEnd = RS_MIN(DriveEstimator::MAX_SPEED, v0 + jumpAllowance + DriveEstimator::BOOST_ACCEL * tau);

				float target = l3 - BALL_TOUCH_REACH;
				float coverTau = (v0 + vEnd) * 0.5f * tau;
				if (target <= 0)
					bound = 0.f;
				else if (target > coverTau + vEnd * (DriveEstimator::AERIAL_MAX_TIME - tau))
					bound = 9999.f;
				else if (target <= coverTau) {
					float b = v0 + jumpAllowance * 0.5f;
					bound = (-b + std::sqrt(b * b + DriveEstimator::BOOST_ACCEL * target))
						/ DriveEstimator::BOOST_ACCEL;
				} else {
					bound = tau + (target - coverTau) / vEnd;
				}
			}

			if (bound > sampleTime) {
				prevSampleTime = sampleTime;
				continue;
			}
		}

		float reach = timeToPos3D(car, ballPredState.pos, BALL_TOUCH_REACH, sampleTime);
		if (reach <= sampleTime) {
			float lo = (reach <= prevSampleTime) ? 0.f : prevSampleTime;
			float hi = sampleTime;
			while (hi - lo > 2.f / 120.f) {
				float mid = 0.5f * (lo + hi);
				Vec midPos = bpt->GetBallStateForTime(mid).pos;
				float r = timeToPos3D(car, midPos, BALL_TOUCH_REACH, mid);
				if (r <= mid) hi = mid; else lo = mid;
			}
			best = RS_MIN(best, hi);
			break;
		}
		prevSampleTime = sampleTime;
	}

	return best;
}

// Same scan with the bound applied at every sample (what the validated test ran)
static float FixedScan(const EstimateCar& car, BallPredTracker* bpt, float cap = 9999.f) {
	const float secondsPerTick = 1.0f / 120.0f;
	float best = RS_MIN(9999.f, cap);
	float prevSampleTime = 0.f;
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float sampleTime = SAMPLE_TICKS[i] * secondsPerTick;
		if (i > 0 && best <= prevSampleTime)
			break;

		const BallState& ballPredState = bpt->GetBallStateForTime(SAMPLE_TICKS[i] * secondsPerTick);

		float bound = ArrivalLowerBound(car, ballPredState.pos);
		if (bound > sampleTime) {
			prevSampleTime = sampleTime;
			continue;
		}

		float reach = timeToPos3D(car, ballPredState.pos, BALL_TOUCH_REACH, sampleTime);
		if (reach <= sampleTime) {
			float lo = (reach <= prevSampleTime) ? 0.f : prevSampleTime;
			float hi = sampleTime;
			while (hi - lo > 2.f / 120.f) {
				float mid = 0.5f * (lo + hi);
				Vec midPos = bpt->GetBallStateForTime(mid).pos;
				float r = timeToPos3D(car, midPos, BALL_TOUCH_REACH, mid);
				if (r <= mid) hi = mid; else lo = mid;
			}
			best = RS_MIN(best, hi);
			break;
		}
		prevSampleTime = sampleTime;
	}
	return best;
}

int main() {
	RocketSim::Init("collision_meshes", true);

	printf("Direct check of timeToPos3D(car, ballPos, 150, maxTime=0):\n");
	{
		EstimateCar car;
		car.pos = { 0, 0, 17 };
		car.vel = { 0, 600, 0 };
		car.forward = { 0, 1, 0 };
		car.boost = 33;
		car.airborne = false;
		car.canDoubleJump = true;
		Vec ballPos = { 0, 1000, 93 }; // low ball, 1000uu ahead
		float t0 = timeToPos3D(car, ballPos, BALL_TOUCH_REACH, 0.f);
		float tUnbounded = timeToPos3D(car, ballPos, BALL_TOUCH_REACH);
		printf("  maxTime=0 -> %.4f   maxTime=inf -> %.4f   %s\n",
			t0, tUnbounded, t0 == 0.f && tUnbounded > 0.1f ? "<-- BUG: 0 returned for a ball 1000uu away" : "(ok)");
	}

	struct Scen { const char* name; Vec ballPos, ballVel; float carVelY; int boost; };
	Scen scens[] = {
		{ "rolling ball ahead 1000", { 0, 1000, 93 },  { 0, 0, 0 },     600, 33 },
		{ "ball toward car 1500",   { 0, 1500, 93 },  { 0, -600, 0 },    0, 33 },
		{ "ball away 800",          { 0, 800, 93 },   { 0, 400, 0 },     0, 66 },
		{ "high lob 1200",          { 0, 1200, 800 }, { 0, -300, 150 },  0, 100 },
	};

	printf("\n%-24s %12s %12s\n", "scenario", "old (buggy)", "fixed");
	int prodZeros = 0, fixedZeros = 0;
	for (const Scen& sc : scens) {
		Vec carPos = { 0, -2000, RLConst::CAR_SPAWN_REST_Z };

		EstimateCar car;
		car.pos = carPos;
		car.forward = { 0, 1, 0 };
		car.vel = { 0, sc.carVelY, 0 };
		car.boost = (float)sc.boost;
		car.airborne = false;
		car.canDoubleJump = true;

		Arena* seedArena = Arena::Create(GameMode::SOCCAR);
		BallState seedBall;
		seedBall.pos = sc.ballPos + carPos;
		seedBall.vel = sc.ballVel;
		seedArena->ball->SetState(seedBall);
		BallPredTracker tracker(seedArena, 600);
		delete seedArena;

		float prod = OldBuggyScan(car, &tracker);
		float fixed = FixedScan(car, &tracker);
		printf("%-24s %12.3f %12.3f\n", sc.name, prod, fixed);
		prodZeros += prod < 0.001f;
		fixedZeros += fixed < 0.001f;
	}

	printf("\nold scan returned 0 (instant touch) on %d/%d ground scenarios; fixed: %d/%d\n",
		prodZeros, (int)(sizeof(scens) / sizeof(scens[0])), fixedZeros, (int)(sizeof(scens) / sizeof(scens[0])));

	// --- End-to-end through the REAL PossessionReward class ---
	// Blue car 1000uu behind a rolling ground ball, orange car 3000uu past it.
	// Expect real (non-zero) minimums with blue winning; the pre-fix class read
	// minOrange = 0 / minBlue = 9999 on any ground-ball step
	printf("\nEnd-to-end PossessionReward::PreStep (rolling ground ball, blue closer):\n");
	{
		Arena* arena = Arena::Create(GameMode::SOCCAR);
		Car* blue = arena->AddCar(Team::BLUE);
		Car* orange = arena->AddCar(Team::ORANGE);
		CarState bs, os;
		bs.pos = { 0, -2000, RLConst::CAR_SPAWN_REST_Z };
		bs.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 });
		bs.vel = { 0, 600, 0 };
		bs.boost = 33;
		bs.isOnGround = true;
		blue->SetState(bs);
		os.pos = { 0, 2000, RLConst::CAR_SPAWN_REST_Z };
		os.rotMat = RotMat::LookAt({ 0, -1, 0 }, { 0, 0, 1 });
		os.vel = { 0, 0, 0 };
		os.boost = 33;
		os.isOnGround = true;
		orange->SetState(os);
		BallState ball;
		ball.pos = { 0, -1000, 93 };
		ball.vel = { 0, 300, 0 };
		arena->ball->SetState(ball);

		GameState gs(arena);
		PossessionReward rew;
		rew.Reset(gs);
		rew.PreStep(gs);
		std::vector<std::pair<std::string, float>> dbg;
		rew.GetDebugInfo(dbg);
		for (auto& d : dbg)
			printf("  %s = %.3f %s\n", d.first.c_str(), d.second,
				d.second < 0.001f ? "<-- SPURIOUS ZERO" : "");
		float rBlue = rew.GetReward(gs.players[0], gs, false);
		float rOrange = rew.GetReward(gs.players[1], gs, false);
		printf("  rewards: blue %.1f, orange %.1f (blue should win)\n", rBlue, rOrange);
		delete arena;
	}

	// Exit 0 iff the FIXED scan never reports a spurious instant touch
	return fixedZeros > 0 ? 1 : 0;
}
