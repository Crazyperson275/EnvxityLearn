// Ground-truth validation for PossessionReward::TimeToBall's sample scan.
// Truth = a real RocketSim chase: the car pure-pursues the predicted ball path at
// 120 Hz (drive + jump/aerial) and we measure first contact (<= 150 uu).
// Compared against: the current min-of-max scan (old) and a crossing+refinement
// scan (new). The ball follows its prediction until contact, so both scans see
// exactly the trajectory the chaser faces.
//
// Build (from repo root): tests\build_possession_scan_test.bat
// Run   (from repo root): out\possession_scan_test.exe

#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rocketsim/BallPredTracker.h"
#include "../sim/rewards/TimeToPos.h"

using namespace RocketSim;
using namespace RLGC;

constexpr float BALL_TOUCH_REACH = 150;
constexpr float TICK_TIME = 1 / 120.f;
constexpr float HORIZON = 5.f; // 600 ticks, matches the reward

// The reward's sample schedule (ticks)
static const int SAMPLE_TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
static const int NUM_SAMPLES = sizeof(SAMPLE_TICKS) / sizeof(SAMPLE_TICKS[0]);

// ---------------------------------------------------------------------------
// Arrival-time lower bound at a static point (copied from PossessionReward)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// OLD scan: verbatim semantics of the current PossessionReward::TimeToBall
// (min over samples of max(arrival, sampleTime), early break on best <= sampleTime)
// ---------------------------------------------------------------------------
static float OldScan(const EstimateCar& car, BallPredTracker* bpt, float cap) {
	float best = RS_MIN(9999.f, cap);
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float sampleTime = SAMPLE_TICKS[i] * TICK_TIME;
		if (i > 0 && best <= sampleTime)
			break;

		const BallState& ball = bpt->GetBallStateForTime(SAMPLE_TICKS[i] * TICK_TIME);

		if (i > 0) {
			float bound = ArrivalLowerBound(car, ball.pos);
			if (RS_MAX(bound, sampleTime) >= best)
				continue;
		}

		float reach = timeToPos3D(car, ball.pos, BALL_TOUCH_REACH, best);
		float time = RS_MAX(reach, sampleTime);
		if (time < best)
			best = time;
	}
	return best;
}

// ---------------------------------------------------------------------------
// NEW scan: first sample the car beats the ball to, then refine the crossing
// ---------------------------------------------------------------------------
static float NewScan(const EstimateCar& car, BallPredTracker* bpt, float cap, bool trace = false) {
	float best = RS_MIN(9999.f, cap);
	float prevT = 0.f;
	for (int i = 0; i < NUM_SAMPLES; i++) {
		float T = SAMPLE_TICKS[i] * TICK_TIME;
		// Any later touch is inside (prevT, ...]: once the cap is at or below prevT,
		// nothing further can beat it
		if (i > 0 && best <= prevT)
			break;

		const BallState& ball = bpt->GetBallStateForTime(SAMPLE_TICKS[i] * TICK_TIME);

		// A touch at T requires arriving by T; even the optimistic bound arriving
		// later means the ball is gone by then
		float bound = ArrivalLowerBound(car, ball.pos);
		if (trace) printf("    sample %d T=%.3f bound=%.3f ball=(%.0f %.0f %.0f) d=%.0f",
			i, T, bound, ball.pos.x, ball.pos.y, ball.pos.z, car.pos.Dist(ball.pos));
		if (bound > T) {
			if (trace) printf(" -> pruned\n");
			prevT = T;
			continue;
		}

		float reach = timeToPos3D(car, ball.pos, BALL_TOUCH_REACH, T);
		if (trace) {
			Vec toB = ball.pos - car.pos;
			float gT = timeToPos(toB.Length2D(), car.vel.Dot(toB.To2D().Normalized()), 0.f, (int)car.boost);
			printf(" -> reach=%.3f (groundNoRot=%.3f) valid=%d\n", reach, gT, reach <= T);
		}
		if (reach <= T) {
			// The car beats the ball here: the true meeting is at or before T.
			// If it could even beat the previous sample's point, widen the bracket
			float lo = (reach <= prevT) ? 0.f : prevT;
			float hi = T;
			while (hi - lo > 2.f * TICK_TIME) {
				float mid = 0.5f * (lo + hi);
				// mid is already in seconds - GetBallStateForTime takes seconds
				Vec bp = bpt->GetBallStateForTime(mid).pos;
				float r = timeToPos3D(car, bp, BALL_TOUCH_REACH, mid);
				if (trace) printf("    refine mid=%.3f r=%.3f\n", mid, r);
				if (r <= mid) hi = mid; else lo = mid;
			}
			best = RS_MIN(best, hi);
			break;
		}
		prevT = T;
	}
	return best;
}

// ---------------------------------------------------------------------------
// Truth: pure-pursuit chase in a real arena (drive + jump/aerial)
// ---------------------------------------------------------------------------
static float ChaseTruth(const EstimateCar& start, Vec ballPos, Vec ballVel, bool trace = false) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState bs;
	bs.pos = ballPos;
	bs.vel = ballVel;
	arena->ball->SetState(bs);
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}

	// Predict the untouched ball path; contact = the ball leaving this path.
	// NOTE: StepBallTraj advances the arena's internal ball state, so it must be
	// re-set afterwards or the chase starts 5s into the ball's future
	std::vector<BallState> pred(601);
	arena->ball->SetState(bs);
	arena->StepBallTraj(600, pred.data() + 1);
	pred[0] = bs;
	arena->ball->SetState(bs);

	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = start.pos;
	st.rotMat = RotMat::LookAt(start.forward, { 0, 0, 1 });
	st.vel = start.vel;
	st.boost = start.boost;
	st.isOnGround = !start.airborne;
	car->SetState(st);

	float contact = -1;
	bool jumpStarted = false;
	int jumpHoldLeft = 0;
	bool doubleArmed = false;
	bool doubleUsed = false;
	int dodgeCooldown = 0;
	float prevDist = start.pos.Dist(ballPos);

	const int MAX_TICKS = (int)(HORIZON * 120);
	for (int tick = 0; tick < MAX_TICKS; tick++) {
		for (BoostPad* pad : arena->GetBoostPads()) {
			if (pad->GetState().isActive) {
				BoostPadState s;
				s.isActive = false;
				s.cooldown = 1;
				pad->SetState(s);
			}
		}

		CarState cs = car->GetState();
		BallState ball = arena->ball->GetState();
		Vec toBall = ball.pos - cs.pos;
		float dist = toBall.Length();

		// The untouched prediction is exact until the car's first touch: any
		// deviation means contact happened (interpolate within the tick)
		float dev = ball.pos.Dist(pred[RS_MIN(tick, 600)].pos);
		if (trace && tick < 2)
			printf("    tick %d: ball (%.1f %.1f %.1f) pred (%.1f %.1f %.1f) dev %.2f\n",
				tick, ball.pos.x, ball.pos.y, ball.pos.z,
				pred[RS_MIN(tick, 600)].pos.x, pred[RS_MIN(tick, 600)].pos.y, pred[RS_MIN(tick, 600)].pos.z, dev);
		if (dev > 30.f) {
			if (trace && contact < 0)
				printf("    dev-break tick %d dev %.1f ball (%.0f %.0f %.0f) pred (%.0f %.0f %.0f)\n",
					tick, dev, ball.pos.x, ball.pos.y, ball.pos.z,
					pred[RS_MIN(tick, 600)].pos.x, pred[RS_MIN(tick, 600)].pos.y, pred[RS_MIN(tick, 600)].pos.z);
			contact = (tick - 1) * TICK_TIME;
			break;
		}
		if (tick >= 1 && cs.pos.Dist(pred[RS_MIN(tick - 1, 600)].pos) <= BALL_TOUCH_REACH) {
			// Car reached the predicted ball position: touch
			printf("    reach-break tick %d\n", tick);
			contact = (tick - 1) * TICK_TIME;
			break;
		}
		prevDist = dist;

		// Lead pursuit: aim at where the ball will be in ~0.25s (closer to how a
		// real player intercepts, instead of curving after the ball's current spot)
		Vec aimPos = pred[RS_MIN(tick + 30, 600)].pos;
		Vec toAim = aimPos - cs.pos;
		Vec dir = toAim * (1.f / (toAim.Length() + FLT_EPSILON));
		float ly = dir.Dot(cs.rotMat.forward);
		float lx = dir.Dot(cs.rotMat.right);
		float lz = dir.Dot(cs.rotMat.up);
		float pitchErr = std::atan2(lz, std::sqrt(ly * ly + lx * lx) + FLT_EPSILON);
		float yawErr = std::atan2(lx, ly + FLT_EPSILON);

		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(2.f * yawErr, -1.f, 1.f);
		ctl.yaw = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.pitch = 0;
		ctl.roll = 0;
		ctl.jump = false;
		ctl.boost = false;

		bool wantAerial = ball.pos.z > 260.f;
		if (dodgeCooldown > 0) dodgeCooldown--;

		if (!wantAerial) {
			// No dodges: a mid-range dodge tumbles the car past the ball. Pure pursuit
			// drives through it; slightly pessimistic on long chases (safe direction)
			ctl.boost = ly > 0.7f && cs.boost > 0;
		} else if (!jumpStarted) {
			ctl.boost = cs.boost > 0;
			if (cs.isOnGround) {
				jumpStarted = true;
				jumpHoldLeft = 20; // hold for the aerial sustain
			}
		} else {
			if (jumpHoldLeft > 0) {
				ctl.jump = true;
				jumpHoldLeft--;
				if (jumpHoldLeft == 0 && !doubleUsed && ball.pos.z - cs.pos.z > 200) {
					doubleArmed = true; // release, then press for the double jump
				}
			} else if (doubleArmed) {
				ctl.jump = true;
				doubleArmed = false;
				doubleUsed = true;
			} else {
				ctl.pitch = std::clamp(3.f * pitchErr, -1.f, 1.f);
			}
			// Same approach control as the estimator: coast when overshooting
			float vAlong = cs.vel.Dot(dir);
			ctl.boost = ly > 0.85f && cs.boost > 0 && vAlong < std::sqrt(2.f * 650.f * dist);
		}

		arena->Step();
		if (trace && tick % 20 == 0) {
			CarState cs2 = car->GetState();
			printf("    t=%.2f dist=%.0f carVel=%.0f onGround=%d boost=%.0f ball=(%.0f %.0f %.0f)\n",
				tick * TICK_TIME, cs2.pos.Dist(arena->ball->GetState().pos),
				cs2.vel.Length(), cs2.isOnGround, cs2.boost,
				arena->ball->GetState().pos.x, arena->ball->GetState().pos.y, arena->ball->GetState().pos.z);
		}
	}

	delete arena;
	return contact;
}

// ---------------------------------------------------------------------------
// Scenario grid
// ---------------------------------------------------------------------------
struct Scenario {
	const char* name;
	Vec ballPos, ballVel;
	float carVelY;
	int boost;
	bool aerialCar; // start the car airborne (rare, skip for now)
};

int main() {
	RocketSim::Init("collision_meshes", true);

	// Car spawns at y=-2000 facing +Y; ball offsets are relative to the car (+Y = ahead).
	// "approaching" = ball velocity toward the car (-Y), "receding" = away (+Y)
	Scenario scenarios[] = {
		{ "static ball, mid gap      ", { 0, 1000, 93 }, { 0, 0, 0 }, 0, 33, false },
		{ "static ball, close        ", { 0, 300, 93 }, { 0, 0, 0 }, 300, 33, false },
		{ "approaching, slow         ", { 0, 1500, 93 }, { 0, -600, 0 }, 0, 33, false },
		{ "approaching, fast         ", { 0, 2000, 93 }, { 0, -1100, 0 }, 600, 50, false },
		{ "receding, slow            ", { 0, 500, 93 }, { 0, 300, 0 }, 0, 33, false },
		{ "receding, medium          ", { 0, 800, 93 }, { 0, 500, 0 }, 600, 66, false },
		{ "receding, fast (catchable)", { 0, 2000, 93 }, { 0, 700, 0 }, 1000, 100, false },
		{ "receding, outrun          ", { 0, 2000, 93 }, { 0, 1450, 0 }, 0, 0, false },
		{ "lateral pass              ", { 800, 1500, 93 }, { 600, 300, 0 }, 600, 66, false },
		{ "high lob toward car       ", { 0, 1200, 800 }, { 0, -300, 150 }, 0, 100, false },
		{ "high lob, static          ", { 0, 1500, 1100 }, { 0, 100, 60 }, 300, 100, false },
		{ "bouncing ball away        ", { 0, 2200, 500 }, { 0, 600, 400 }, 600, 50, false },
	};

	printf("%-28s %9s %9s %9s | %8s %8s\n", "scenario", "truth", "old", "new", "old err", "new err");
	struct Stats { float oldSum = 0, newSum = 0; int n = 0, oldBetter = 0; } agg;
	int failed = 0;
	int i = 0;
	for (const Scenario& sc : scenarios) {
		// Car 25uu behind y=-2000 facing +Y; ball pos given relative to the car
		Vec carPos = { 0, -2000, RLConst::CAR_SPAWN_REST_Z };
		Vec ballPos = sc.ballPos + carPos;

		EstimateCar car;
		car.pos = carPos;
		car.forward = { 0, 1, 0 };
		car.vel = { 0, sc.carVelY, 0 };
		car.boost = (float)sc.boost;
		car.airborne = false;
		car.canDoubleJump = true;

		// Seed a tracker with the ball, then rewind the arena ball (the tracker
		// made its own arena, so the sim arena's ball state is untouched)
		Arena* seedArena = Arena::Create(GameMode::SOCCAR);
		BallState seedBall;
		seedBall.pos = ballPos;
		seedBall.vel = sc.ballVel;
		seedArena->ball->SetState(seedBall);
		BallPredTracker tracker(seedArena, 600);
		delete seedArena;

		float truth = ChaseTruth(car, ballPos, sc.ballVel, true);
		float oldT = OldScan(car, &tracker, 9999.f);
		printf("  scan trace (%s):\n", sc.name);
		float newT = NewScan(car, &tracker, 9999.f, true);

		float oldErr = truth >= 0 ? std::abs(oldT - truth) : -1;
		float newErr = truth >= 0 ? std::abs(newT - truth) : -1;
		// For unreachable truths, "9999" is correct and any finite value is wrong
		if (truth < 0) {
			oldErr = oldT >= 9998.f ? 0 : oldT;
			newErr = newT >= 9998.f ? 0 : newT;
		}

		printf("%-28s %9.3f %9.3f %9.3f | %8.3f %8.3f\n",
			sc.name, truth, oldT, newT, oldErr, newErr);
		agg.oldSum += oldErr; agg.newSum += newErr; agg.n++;
		i++;
		if (newErr < oldErr - 0.01f) agg.oldBetter++;
		if (newErr > oldErr + 0.05f) failed++;
	}

	printf("\nmean |err|: old %.3fs -> new %.3fs | new better on %d/%d\n",
		agg.oldSum / agg.n, agg.newSum / agg.n, agg.oldBetter, agg.n);
	printf(failed ? "SOME CASES REGRESSED\n" : "no case regressed >50ms\n");
	return failed;
}
