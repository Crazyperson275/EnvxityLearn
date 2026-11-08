// Ground-truth validation for RLGC::timeToPos (sim/rewards/TimeToPos.h).
// Drives real RocketSim arenas along the +Y axis and compares the predicted
// arrival times of the old and new estimators against the simulated ones.
//
// Build (from repo root): tests\build_time_to_pos_test.bat
// Run   (from repo root): out\time_to_pos_test.exe

#include <cstdio>
#include <chrono>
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

// ---------------------------------------------------------------------------
// 3D/aerial harness: drives or aerials to a point (d, targetZ) up the +Y axis
// ---------------------------------------------------------------------------

struct Case3D {
	float dist, targetZ, vel;
	int boost;
	float yawDeg = 0; // spawn facing yawed off the target direction (0 = facing it)
};

// Ball-radius + car-nose contact distance, same as TimeToBall uses
constexpr float BALL_TOUCH_REACH = 150;

// Shared input policy constants (mirror DriveEstimator)
constexpr int AERIAL_JUMP_DELAY = 10;
constexpr int JUMP_SUSTAIN_TICKS = 20;
constexpr float DOUBLE_JUMP_MIN_HEIGHT = 200;

// Aerial cases get extra runway past the target: the scripted controller can
// overshoot horizontally, and a far wall would turn the truth into a wall climb
static float SpawnYFor3D(float dist) {
	return std::clamp(5120.f - dist - 2500.f, -4608.f, 3000.f);
}

// Runs a straight aerial: drive toward the target, jump after a short run,
// pitch/yaw feedback to keep the nose on it, boost while aligned, double jump
// when still far below. Returns the interpolated tick the car first comes
// within BALL_TOUCH_REACH of the target, or -1 if it never does.
static float Rollout3D(const Case3D& c, bool aerial, bool trace = false) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState ballState;
	ballState.pos = { 0, -20000, 2000 };
	arena->ball->SetState(ballState);
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}

	const float SPAWN_Y = SpawnYFor3D(c.dist);
	const float YAW = c.yawDeg * (3.14159265f / 180.f);
	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = { 0, SPAWN_Y, RLConst::CAR_SPAWN_REST_Z };
	st.rotMat = RotMat::LookAt(Vec(std::sin(YAW), std::cos(YAW), 0), { 0, 0, 1 });
	st.vel = { 0, c.vel, 0 };
	st.boost = (float)c.boost;
	st.isOnGround = true;
	car->SetState(st);

	const Vec TARGET{ 0, SPAWN_Y + c.dist, c.targetZ };
	const float TICK = 1 / 120.f;
	const int MAX_TICKS = 60 * 120;

	bool jumpStarted = false;
	int jumpHoldLeft = 0;
	bool doublePending = false;
	bool doubleArmed = false;
	bool doubleUsed = false;
	float prevL3 = TARGET.Dist(st.pos);
	float arrival = -1;

	for (int tick = 0; tick < MAX_TICKS; tick++) {
		for (BoostPad* pad : arena->GetBoostPads()) {
			if (pad->GetState().isActive) {
				BoostPadState s;
				s.isActive = false;
				s.cooldown = 1;
				pad->SetState(s);
			}
		}

		CarState s = car->GetState();
		Vec toT = TARGET - s.pos;
		float l3 = toT.Length();
		if (l3 <= BALL_TOUCH_REACH && l3 < prevL3) {
			float frac = (prevL3 - BALL_TOUCH_REACH) / (prevL3 - l3);
			arrival = tick * TICK - TICK + TICK * frac;
			break;
		}
		prevL3 = l3;

		Vec dir = toT * (1.f / (l3 + FLT_EPSILON));
		float ly = dir.Dot(s.rotMat.forward);
		float lx = dir.Dot(s.rotMat.right);
		float lz = dir.Dot(s.rotMat.up);
		float pitchErr = std::atan2(lz, std::sqrt(ly * ly + lx * lx) + FLT_EPSILON);
		float yawErr = std::atan2(lx, ly + FLT_EPSILON);

		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(2.f * yawErr, -1.f, 1.f);
		ctl.yaw = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.pitch = 0;
		ctl.jump = false;
		ctl.boost = false;

		if (!aerial) {
			// Drive route: just throttle + boost toward the floor projection
			ctl.boost = s.boost > 0;
		} else if (!jumpStarted) {
			// Ground run: full send, jump after the shared delay once roughly facing
			// (mirrors the estimator's yaw-extended run for off-facing cars)
			ctl.boost = s.boost > 0;
			if (tick >= AERIAL_JUMP_DELAY && std::abs(yawErr) < 0.26f) {
				jumpStarted = true;
				jumpHoldLeft = JUMP_SUSTAIN_TICKS;
			}
		} else {
			if (jumpHoldLeft > 0) {
				ctl.jump = true; // hold the jump sustain
				jumpHoldLeft--;
				if (jumpHoldLeft == 0 && !doubleUsed && TARGET.z - s.pos.z > DOUBLE_JUMP_MIN_HEIGHT)
					doublePending = true;
			} else if (doublePending) {
				// Release first: RocketSim needs a jump edge, a held jump just sustains
				doublePending = false;
				doubleArmed = true;
			} else if (doubleArmed) {
				// Second jump press: no pitch/yaw this tick or it dodges instead
				ctl.jump = true;
				doubleArmed = false;
				doubleUsed = true;
			} else {
				// Keep the nose on the target (pitch +1 raises the nose)
				ctl.pitch = std::clamp(3.f * pitchErr, -1.f, 1.f);
			}
			// Same approach control as the estimator: stop boosting when coasting
			// alone already overshoots the target
			float vAlong = s.vel.Dot(dir);
			ctl.boost = ly > 0.85f && s.boost > 0 && vAlong < std::sqrt(2.f * 650.f * l3);
		}

		arena->Step();
		if (trace && tick % 12 == 0) {
			CarState ps = car->GetState();
			printf("    real  t=%5.3f y=%7.1f z=%7.1f vy=%7.0f vz=%6.0f boost=%5.1f\n",
				tick * TICK, ps.pos.y - SPAWN_Y, ps.pos.z, ps.vel.y, ps.vel.z, ps.boost);
		}
	}

	delete arena;
	return arrival;
}

// What the old PossessionReward::TimeToBall computed: ground model over the raw 3D distance
static float OldTimeToBallEstimate(const CarState& st, const Vec& ballPos) {
	Vec dirToBall = (ballPos - st.pos).Normalized();
	float dist = st.pos.Dist(ballPos);
	float vel = st.vel.Dot(dirToBall);
	float turnRate = computeTurningRate(st.vel.Length());
	float radTurn = st.rotMat.forward.Dot(dirToBall);
	float rotTime = std::abs(std::acos(std::clamp(radTurn, -1.f, 1.f))) / turnRate;
	return timeToPosOld(dist, vel, rotTime, (int)st.boost);
}

static float NewTimeToBallEstimate(const CarState& st, const Vec& ballPos) {
	EstimateCar car;
	car.pos = st.pos;
	car.vel = st.vel;
	car.forward = st.rotMat.forward;
	car.boost = st.boost;
	car.airborne = !st.isOnGround;
	car.canDoubleJump = st.HasFlipOrJump();
	return timeToPos3D(car, ballPos, BALL_TOUCH_REACH);
}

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

	// Within-reach truth: the estimator counts a target as reached when the car gets
	// within BALL_TOUCH_REACH (150) of it. For a ground-level ball that's a horizontal
	// distance of sqrt(150^2 - 76^2) ~ 129 (ball center at z~93, car center at z~17)
	const float GROUND_REACH = std::sqrt(150.f * 150.f - 76.f * 76.f);
	const float TARGET_Y = SPAWN_Y + c.dist - GROUND_REACH;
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
					flipOK = RLGC::DriveEstimator::ShouldFlip(car->GetState().vel.y, car->GetState().boost);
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
// Suite 5 harness: off-facing ground chase. The car spawns yawed off the target
// direction and must turn before it can boost/dodge. Truth policy mirrors the
// estimator: steer to face, throttle along the nose (brake only once facing and
// moving away), boost/dodge only once facing
// ---------------------------------------------------------------------------
struct Case5 {
	float dist, vel, yawDeg;
	int boost;
	bool useFlip;
};

static float RolloutOffFacing(const Case5& c) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState ballState;
	ballState.pos = { 0, -20000, 2000 };
	arena->ball->SetState(ballState);
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}

	const float SPAWN_Y = SpawnYFor(c.dist);
	const float YAW = c.yawDeg * (3.14159265f / 180.f);
	Vec fwd = Vec(std::sin(YAW), std::cos(YAW), 0);
	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = { 0, SPAWN_Y, RLConst::CAR_SPAWN_REST_Z };
	st.rotMat = RotMat::LookAt(fwd, { 0, 0, 1 });
	st.vel = fwd * c.vel;
	st.boost = (float)c.boost;
	st.isOnGround = true;
	car->SetState(st);

	const Vec TARGET{ 0, SPAWN_Y + c.dist, RLConst::CAR_SPAWN_REST_Z };
	const float TICK = 1 / 120.f;
	const int MAX_TICKS = 60 * 120;

	float prevDist = TARGET.Dist(st.pos);
	float arrival = -1;
	int flipTick = -1;

	for (int tick = 0; tick < MAX_TICKS; tick++) {
		for (BoostPad* pad : arena->GetBoostPads()) {
			if (pad->GetState().isActive) {
				BoostPadState s;
				s.isActive = false;
				s.cooldown = 1;
				pad->SetState(s);
			}
		}

		CarState s = car->GetState();
		Vec toT = TARGET - s.pos;
		float l3 = toT.Length();
		if (l3 <= 150 && l3 < prevDist) {
			float frac = (prevDist - 150) / (prevDist - l3);
			arrival = tick * TICK - TICK + TICK * frac;
			break;
		}
		prevDist = l3;

		Vec dir = toT * (1.f / (l3 + FLT_EPSILON));
		float yawErr = std::atan2(dir.Dot(s.rotMat.right), dir.Dot(s.rotMat.forward) + FLT_EPSILON);

		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.yaw = 0;
		ctl.pitch = 0;
		ctl.jump = false;
		ctl.boost = false;

		if (std::abs(yawErr) < 0.15f) {
			ctl.boost = s.boost > 0;
			if (Vec(s.vel.x, s.vel.y, 0).Dot(dir) < -10)
				ctl.throttle = -1; // facing and moving away: brake, like the model
			if (c.useFlip && flipTick < 0 && DriveEstimator::ShouldFlip(s.vel.Length(), s.boost))
				flipTick = tick;
			if (flipTick >= 0) {
				int ft = tick - flipTick;
				if (ft >= 0 && ft < 3)
					ctl.jump = true;
				else if (ft == DODGE_PRESS_TICK) {
					ctl.jump = true;
					ctl.pitch = forwardDodgePitch;
				}
			}
		}

		arena->Step();
	}

	delete arena;
	return arrival;
}

// Prediction for Suite 5. oldStyle reproduces the pre-fix rotation formula
// (rotTime = ang / (v*k(v)), infinite as v -> 0) on the same engine
static float PredOffFacing(const Case5& c, bool oldStyle) {
	const float YAW = c.yawDeg * (3.14159265f / 180.f);
	Vec fwd = Vec(std::sin(YAW), std::cos(YAW), 0);
	EstimateCar car;
	car.pos = { 0, SpawnYFor(c.dist), RLConst::CAR_SPAWN_REST_Z };
	car.vel = fwd * c.vel;
	car.forward = fwd;
	car.boost = (float)c.boost;
	car.airborne = false;
	car.canDoubleJump = true;
	Vec target{ 0, SpawnYFor(c.dist) + c.dist, RLConst::CAR_SPAWN_REST_Z };
	if (oldStyle) {
		Vec toT = target - car.pos;
		Vec flatDir = toT.To2D();
		flatDir /= flatDir.Length2D();
		float velToward = car.vel.Dot(flatDir);
		float ang = std::abs(std::acos(std::clamp(fwd.Dot(flatDir), -1.f, 1.f)));
		float rotTime = ang / (computeTurningRate(car.vel.Length()) + FLT_EPSILON);
		return timeToPos(RS_MAX(toT.Length2D() - 150.f, 0.f), velToward, rotTime, c.boost);
	}
	return timeToPos3D(car, target, 150);
}

// ---------------------------------------------------------------------------
// Suite 6 harness: spawned airborne (post-dodge style). Falls ballistically -
// no input, matching the estimator's land-then-drive assumption - then drives,
// boosts and dodges to the ball like the ground policy
// ---------------------------------------------------------------------------
struct Case6 {
	float dist, spawnZ, vz, vel;
	int boost;
};

static float RolloutAirborne(const Case6& c) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState ballState;
	ballState.pos = { 0, -20000, 2000 };
	arena->ball->SetState(ballState);
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1;
		pad->SetState(s);
	}

	const float SPAWN_Y = SpawnYFor3D(c.dist);
	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = { 0, SPAWN_Y, c.spawnZ };
	st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 });
	st.vel = { 0, c.vel, c.vz };
	st.boost = (float)c.boost;
	st.isOnGround = false;
	car->SetState(st);

	const Vec TARGET{ 0, SPAWN_Y + c.dist, 93 }; // rolling-ball height
	const float TICK = 1 / 120.f;
	const int MAX_TICKS = 60 * 120;

	float prevDist = TARGET.Dist(st.pos);
	float arrival = -1;
	bool landed = false;
	int flipTick = -1;

	for (int tick = 0; tick < MAX_TICKS; tick++) {
		for (BoostPad* pad : arena->GetBoostPads()) {
			if (pad->GetState().isActive) {
				BoostPadState s;
				s.isActive = false;
				s.cooldown = 1;
				pad->SetState(s);
			}
		}

		CarState s = car->GetState();
		Vec toT = TARGET - s.pos;
		float l3 = toT.Length();
		if (l3 <= 150 && l3 < prevDist) {
			float frac = (prevDist - 150) / (prevDist - l3);
			arrival = tick * TICK - TICK + TICK * frac;
			break;
		}
		prevDist = l3;

		if (!landed) {
			// Ballistic fall: no input until the wheels touch
			if (s.isOnGround)
				landed = true;
			arena->Step();
			continue;
		}

		Vec dir = toT * (1.f / (l3 + FLT_EPSILON));
		float yawErr = std::atan2(dir.Dot(s.rotMat.right), dir.Dot(s.rotMat.forward) + FLT_EPSILON);

		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.yaw = 0;
		ctl.pitch = 0;
		ctl.jump = false;
		ctl.boost = false;

		if (std::abs(yawErr) < 0.15f) {
			ctl.boost = s.boost > 0;
			if (Vec(s.vel.x, s.vel.y, 0).Dot(dir) < -10)
				ctl.throttle = -1;
			if (flipTick < 0 && DriveEstimator::ShouldFlip(s.vel.Length(), s.boost))
				flipTick = tick;
			if (flipTick >= 0) {
				int ft = tick - flipTick;
				if (ft >= 0 && ft < 3)
					ctl.jump = true;
				else if (ft == DODGE_PRESS_TICK) {
					ctl.jump = true;
					ctl.pitch = forwardDodgePitch;
				}
			}
		}

		arena->Step();
	}

	delete arena;
	return arrival;
}

static float PredAirborne(const Case6& c) {
	EstimateCar car;
	car.pos = { 0, SpawnYFor3D(c.dist), c.spawnZ };
	car.vel = { 0, c.vel, c.vz };
	car.forward = { 0, 1, 0 };
	car.boost = (float)c.boost;
	car.airborne = true;
	car.canDoubleJump = true;
	Vec target{ 0, SpawnYFor3D(c.dist) + c.dist, 93 };
	return timeToPos3D(car, target, 150);
}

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

	// --- Suite 4: airborne targets (aerial route) ---
	// Truth = whichever route (drive-only or scripted straight aerial) reaches first.
	// The "rotTime" column of the worst-case tables here is actually targetZ.
	{
		Stats s;
		int estReachableTruthMiss = 0, bothUnreachable = 0;
		for (float dist : { 300.f, 800.f, 1500.f, 2500.f })
			for (float targetZ : { 250.f, 500.f, 900.f, 1400.f })
				for (float vel : { 0.f, 600.f })
					for (int boost : { 0, 33, 100 }) {
						Case3D c3{ dist, targetZ, vel, boost };
						bool trace = false; // flip to true to dump rollout/model trajectories
						if (trace) printf("\n  case d=%.0f z=%.0f v=%.0f b=%d ROLLOUT (aerial route):\n", dist, targetZ, vel, boost);
						float tAerial = Rollout3D(c3, true, trace);
						if (trace) {
							printf("  MODEL:\n");
							aerialTrace = true;
						}
						CarState stDbg;
						float tDrive = Rollout3D(c3, false);
						float truth = -1;
						if (tAerial >= 0 && tDrive >= 0) truth = std::min(tAerial, tDrive);
						else if (tAerial >= 0) truth = tAerial;
						else truth = tDrive;

						// Predictions, mirroring PossessionReward::TimeToBall's per-ball call
						CarState st;
						float spawnY = SpawnYFor3D(dist);
						(void)stDbg;
						st.pos = { 0, spawnY, RLConst::CAR_SPAWN_REST_Z };
						{
							float predYaw = c3.yawDeg * (3.14159265f / 180.f);
							st.rotMat = RotMat::LookAt(Vec(std::sin(predYaw), std::cos(predYaw), 0), { 0, 0, 1 });
						}
						st.vel = { 0, vel, 0 };
						st.boost = (float)boost;
						st.isOnGround = true;
						Vec ballPos{ 0, spawnY + dist, targetZ };
						float oldPred = OldTimeToBallEstimate(st, ballPos);
						float newPred = NewTimeToBallEstimate(st, ballPos);

						Case label{ dist, vel, targetZ, boost, true };
						if (truth < 0) {
							// Neither route reached it: the estimator should also say unreachable
							if (newPred < 9998) {
								estReachableTruthMiss++;
								printf("  MISMATCH: unreachable in sim but new pred %.2fs (d=%.0f z=%.0f v=%.0f b=%d)\n",
									newPred, dist, targetZ, vel, boost);
							} else {
								bothUnreachable++;
							}
							continue;
						}
						Result r{ truth, oldPred, newPred };
						s.Add(label, r);
					}
		printf("\n  reachability agreement: %d cases unreachable in both, %d sim-unreachable but predicted reachable",
			bothUnreachable, estReachableTruthMiss);
		s.Report("Suite 4: airborne targets (dist x targetZ x vel x boost)");
		s.ReportWorst(10);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	// --- Suite 4b: off-facing aerial targets (yaw-extended ground run) ---
	{
		Stats s;
		printf("\nSuite 4b: off-facing aerials (yaw 90deg):\n");
		for (float dist : { 800.f, 1500.f })
			for (float targetZ : { 500.f, 900.f })
				for (int boost : { 33, 100 }) {
					Case3D c3{ dist, targetZ, 0.f, boost, 90.f };
					float tAerial = Rollout3D(c3, true);
					float tDrive = Rollout3D(c3, false);
					float truth = -1;
					if (tAerial >= 0 && tDrive >= 0) truth = std::min(tAerial, tDrive);
					else if (tAerial >= 0) truth = tAerial;
					else truth = tDrive;

					CarState st;
					float spawnY = SpawnYFor3D(dist);
					st.pos = { 0, spawnY, RLConst::CAR_SPAWN_REST_Z };
					st.rotMat = RotMat::LookAt(Vec(std::sin(1.5707963f), std::cos(1.5707963f), 0), { 0, 0, 1 });
					st.vel = { 0, 0, 0 };
					st.boost = (float)boost;
					st.isOnGround = true;
					Vec ballPos{ 0, spawnY + dist, targetZ };
					float oldPred = OldTimeToBallEstimate(st, ballPos);
					float newPred = NewTimeToBallEstimate(st, ballPos);

					Case label{ dist, 90.f, targetZ, boost, true };
					if (truth < 0) {
						printf("  d=%.0f z=%.0f b=%d: unreachable in sim, pred %.2f%s\n",
							dist, targetZ, boost, newPred, newPred < 9998 ? "  <-- sim disagrees" : "");
						continue;
					}
					Result r{ truth, oldPred, newPred };
					s.Add(label, r);
				}
		s.Report("Suite 4b: off-facing aerials (yaw 90deg)");
		s.ReportWorst(8);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	// --- Suite 5: off-facing ground targets (arc rotTime + rotation progress) ---
	// The "rotTime" column of the report is actually the spawn yaw in degrees
	{
		Stats s;
		for (float yawDeg : { 45.f, 90.f, 180.f })
			for (float dist : { 1000.f, 3000.f })
				for (float vel : { 0.f, 600.f })
					for (int boost : { 0, 100 }) {
						Case5 c5{ dist, vel, yawDeg, boost, true };
						float truth = RolloutOffFacing(c5);
						if (truth < 0) continue;
						Result r{ truth, PredOffFacing(c5, true), PredOffFacing(c5, false) };
						s.Add(Case{ dist, vel, yawDeg, boost, true }, r);
					}
		s.Report("Suite 5: off-facing ground (yawDeg x dist x vel x boost)");
		s.ReportWorst(10);
		for (size_t i = 0; i < s.oldErrs.size(); i++) full.Add(s.cases[i], s.results[i]);
	}

	// --- Suite 6: spawned airborne, land-then-drive route ---
	{
		Stats s;
		int modelBetter = 0; // truth unreachable but the model found a route
		for (float dist : { 800.f, 2000.f })
			for (float spawnZ : { 150.f, 400.f })
				for (float vz : { -200.f, 0.f })
					for (float vel : { 0.f, 600.f })
						for (int boost : { 0, 33 }) {
							Case6 c6{ dist, spawnZ, vz, vel, boost };
							float truth = RolloutAirborne(c6);
							float pred = PredAirborne(c6);
							if (truth < 0) {
								if (pred < 9998) {
									modelBetter++;
									printf("  MISMATCH: sim never reached it, pred %.2fs (d=%.0f z=%.0f vz=%.0f v=%.0f b=%d)\n",
										pred, dist, spawnZ, vz, vel, boost);
								}
								continue;
							}
							Result r{ truth, pred, pred };
							s.Add(Case{ dist, vel, spawnZ, boost, true }, r);
						}
		s.oldErrs = s.newErrs; // no legacy comparator here; report pred-vs-truth on both lines
		s.Report("Suite 6: airborne land-then-drive (dist x spawnZ x vz x vel x boost)");
		s.ReportWorst(10);
		printf("  airborne reachability: %d cases sim-unreachable but predicted reachable\n", modelBetter);
		// not fed into `full`: the old estimator had no land-then-drive route at all,
		// so there is no honest old-vs-new comparison for these cases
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

	// --- Benchmark: realistic PossessionReward::PreStep workload ---
	// 20 ball-prediction samples per player per step, across the typical target mix:
	// rolling ground ball, ball lifting away, high lob, far/unreachable lob
	{
		using namespace std::chrono;
		struct Scenario { const char* name; Vec ball0, ballVel; float carSpeed; int boost; };
		Scenario scenarios[] = {
			{ "ground ball close", { 0, 1000, 93 }, { 0, -600, 0 }, 1200, 33 },
			{ "ball lifting away", { 0, 1500, 400 }, { 0, 500, 300 }, 900, 50 },
			{ "high lob far", { 0, 3000, 1200 }, { 0, -200, 100 }, 600, 10 },
			{ "unreachable lob", { 0, 4500, 1500 }, { 0, 800, 200 }, 300, 0 },
		};
		const int REPS = 3000;
		const int TICK_INTERVAL = 30;
		const float SECONDS_PER_TICK = 1 / 120.f;
		const int MAX_TICKS = 600;

		for (const Scenario& sc : scenarios) {
			EstimateCar car;
			car.pos = { 0, 0, RLConst::CAR_SPAWN_REST_Z };
			car.forward = { 0, 1, 0 };
			car.vel = { 0, sc.carSpeed, 0 };
			car.boost = (float)sc.boost;
			car.airborne = false;
			car.canDoubleJump = true;

			auto start = steady_clock::now();
			double checksum = 0;
			for (int rep = 0; rep < REPS; rep++) {
				float ticks = 0, t = 9999;
				while (t > ticks * SECONDS_PER_TICK && ticks < MAX_TICKS) {
					Vec ballPos = sc.ball0 + sc.ballVel * (ticks * SECONDS_PER_TICK);
					t = timeToPos3D(car, ballPos, BALL_TOUCH_REACH);
					ticks += TICK_INTERVAL;
				}
				checksum += t;
			}
			double ms = duration_cast<microseconds>(steady_clock::now() - start).count() / 1000.0;
			printf("bench %-18s %8.1f ms / %d TimeToBall calls (%.1f us each) [checksum %.1f]\n",
				sc.name, ms, REPS, ms * 1000 / REPS, checksum);
		}
	}

	return 0;
}
