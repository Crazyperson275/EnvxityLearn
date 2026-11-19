// TimeToPos / possession accuracy + speed benchmark.
// Compares the frozen baseline estimators (bench/legacy/TimeToPos_v0.h, namespace
// RLGC_v0; bench/legacy/TimeToPos_v1.h = "pre", commit d8c1662 before the aerial rework,
// namespace RLGC_v1) against the current one (sim/rewards/TimeToPos.h, namespace RLGC)
// on the SAME scenarios, scored against REAL RocketSim rollouts.
//
// Truth for static-target suites = earliest arrival of a scripted car under the best of
// several policies (dodge / no dodge x boost-while-turning variants), so the estimate is
// graded as "optimal-ish time", independent of whatever policy an estimator models.
// Suite E (end to end) uses real ball physics: truth is a lead-pursuit chase's first
// contact; also scores the 1v1 possession decision (who touches first).
//
// Suite X (suite_x.inc) is the aerial benchmark: strong arrival-time aerial policies
// searched per scenario, truth cached in out/ttp_cache_X_*.bin. H is the old scripted
// aerial suite, kept for history only: its controller reaches few targets (see
// docs/aerial_timetopos_plan.md), so its numbers don't grade aerials.
//
// Build (repo root): bench\build_ttp_bench.bat      Run: out\ttp_bench.exe [suite letters]
// Suites: G ground-facing, O off-facing ground, A airborne spawn, H old aerial suite,
//         E end-to-end random states + scan speed + pruning soundness, R reward parity,
//         X aerial truth (TTP_XN = scenarios per category).
// Tools:  Y trace one X case (TTP_XI index, TTP_XBEST=1 replays the best truth policy),
//         J jump profile probe, Q air rotation probe, C air-control sign probe.
// Build with `set CL=/DTTP_COUNT` to print the aerial route's gap evaluations per call.

#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <algorithm>
#include <string>
#include <vector>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rocketsim/BallPredTracker.h"
#include "legacy/TimeToPos_v0.h"
#include "legacy/TimeToPos_v1.h"
#include "../sim/rewards/TimeToPos.h"
#include "../sim/rewards/CommonRewards.h"

using namespace RocketSim;

static constexpr float REACH = 150.f;
static constexpr float TICK = 1 / 120.f;
static constexpr float PI_F = 3.14159265f;

// ---------------------------------------------------------------------------
// Estimator adapters: identical interface over the two namespaces
// ---------------------------------------------------------------------------
#define DEFINE_EST(NAME, NS) \
struct NAME { \
	using Car = NS::EstimateCar; \
	static constexpr const char* name = #NAME; \
	static float pos3D(const Car& c, Vec t, float reach, float maxT) { return NS::timeToPos3D(c, t, reach, maxT); } \
	template <class P> static float scan(const Car& c, P& p, const int* ticks, int n, float cap) { return NS::timeToBallScan(c, p, ticks, n, cap); } \
	static float bound(const Car& c, Vec t, float reach, float h) { return NS::arrivalLowerBound(c, t, reach, h); } \
};
DEFINE_EST(V0, RLGC_v0)
DEFINE_EST(VP, RLGC_v1) // "pre": d8c1662, before the aerial-model rework
DEFINE_EST(V1, RLGC)

template <class E>
typename E::Car ToEst(const Vec& pos, const Vec& vel, const Vec& fwd, float boost, bool air, bool dj) {
	typename E::Car c;
	c.pos = pos; c.vel = vel; c.forward = fwd; c.boost = boost; c.airborne = air; c.canDoubleJump = dj;
	return c;
}

// ---------------------------------------------------------------------------
// Rollout truth
// ---------------------------------------------------------------------------
static float forwardDodgePitch = -1;
constexpr int DODGE_PRESS_TICK = 10;

// RocketSim converts a pad cooldown into "picked up just now", so a dead pad re-arms
// after its normal 4s/10s cooldown: long rollouts call this again every 3s
static void KillPads(Arena* arena) {
	for (BoostPad* pad : arena->GetBoostPads()) {
		BoostPadState s;
		s.isActive = false;
		s.cooldown = 1e9f;
		pad->SetState(s);
	}
}

struct Scn {
	Vec pos, vel, fwd, target;
	float boost = 0;
	bool airborne = false;
	bool aerial = false; // target needs an aerial (else ground route)
};

struct Policy {
	bool flip;
	float boostYaw; // boost once |yawErr| below this (ground)
	bool brakeAny;  // brake while moving away even before facing the target
	bool cutoff = true; // aerial: stop boosting once coasting alone would reach the target
	bool brakeTurn = false; // ground: brake while the target sits inside the current turn circle
	bool gravComp = false; // aerial: aim above the target to cancel gravity over the time to go
};

// Returns arrival time at REACH of the target, or -1 if never within maxT
static float Rollout(const Scn& sc, const Policy& pol, float maxT) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState bs;
	bs.pos = { 0, -20000, 2000 };
	arena->ball->SetState(bs);
	KillPads(arena);

	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = sc.pos;
	st.rotMat = RotMat::LookAt(sc.fwd, { 0, 0, 1 });
	st.vel = sc.vel;
	st.boost = sc.boost;
	st.isOnGround = !sc.airborne;
	st.flipTime = 10; // SetState leaves flipTime = 0, which pitch-locks air control for 0.3s
	car->SetState(st);

	const int MAX_TICKS = (int)(maxT * 120);
	float prevL3 = sc.target.Dist(st.pos);
	float arrival = -1;
	bool landed = !sc.airborne;
	int flipTick = -1;
	bool jumpStarted = false, doubleArmed = false, doubleUsed = false;
	int jumpHold = 0;

	for (int tick = 0; tick < MAX_TICKS; tick++) {
		if (tick > 0 && tick % 360 == 0) KillPads(arena); // pads re-arm after their normal 4s/10s cooldown
		CarState s = car->GetState();
		Vec toT = sc.target - s.pos;
		float l3 = toT.Length();
		if (l3 <= REACH && l3 < prevL3) {
			float frac = (prevL3 - REACH) / (prevL3 - l3);
			arrival = tick * TICK - TICK + TICK * frac;
			break;
		}
		if (l3 <= REACH && tick == 0) { arrival = 0; break; }
		prevL3 = l3;

		if (!landed) { // ballistic fall: no input until wheels touch
			if (s.isOnGround) landed = true;
			arena->Step();
			continue;
		}

		Vec dir = toT * (1.f / (l3 + FLT_EPSILON));
		if (sc.aerial && pol.gravComp && jumpStarted) {
			float closing = std::max(s.vel.Dot(dir), 0.f);
			float tgo = l3 / std::max(closing + 300.f, 700.f);
			float raise = std::min(0.5f * 650.f * tgo * tgo, 0.7f * l3);
			Vec aim = toT + Vec(0, 0, raise);
			dir = aim * (1.f / (aim.Length() + FLT_EPSILON));
		}
		float ly = dir.Dot(s.rotMat.forward);
		float lx = dir.Dot(s.rotMat.right);
		float lz = dir.Dot(s.rotMat.up);
		float pitchErr = std::atan2(lz, std::sqrt(ly * ly + lx * lx) + FLT_EPSILON);
		float yawErr = std::atan2(lx, ly + FLT_EPSILON);

		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.yaw = 0; ctl.pitch = 0; ctl.roll = 0;
		ctl.jump = false; ctl.boost = false;

		if (!sc.aerial) {
			{
				// Moving away from the target: throttle opposite to the motion along the nose
				float away = Vec(s.vel.x, s.vel.y, 0).Dot(Vec(dir.x, dir.y, 0).Normalized());
				float fwdSpeed = s.vel.Dot(s.rotMat.forward);
				if (away < -10 && (pol.brakeAny || std::abs(yawErr) < pol.boostYaw) && std::abs(fwdSpeed) > 10)
					ctl.throttle = fwdSpeed > 0 ? -1.f : 1.f;
			}
			if (pol.brakeTurn && s.isOnGround) {
				// Target inside the turn circle at this speed: brake to tighten the radius
				float fs = s.vel.Dot(s.rotMat.forward);
				if (fs > 150.f) {
					Vec rel = sc.target - s.pos;
					float ty = rel.Dot(s.rotMat.forward), tx = std::abs(rel.Dot(s.rotMat.right));
					float R = 1.f / RLGC::interpolateCurvature(fs);
					if (std::hypot(tx - R, ty) < R * 0.98f) ctl.throttle = -1.f;
				}
			}
			if (std::abs(yawErr) < pol.boostYaw && ctl.throttle > 0) {
				ctl.boost = s.boost > 0;
				if (pol.flip && flipTick < 0 && s.isOnGround && std::abs(yawErr) < 0.15f &&
					RLGC::DriveEstimator::ShouldFlip(s.vel.Length() + 8.f, s.boost))
					flipTick = tick;
			}
			if (flipTick >= 0 && tick - flipTick > 30 && s.isOnGround) flipTick = -1; // landed: free to dodge again
			if (flipTick >= 0) {
				int ft = tick - flipTick;
				if (ft >= 0 && ft < 3) ctl.jump = true;
				else if (ft == DODGE_PRESS_TICK) { ctl.jump = true; ctl.pitch = forwardDodgePitch; }
			}
		} else {
			ctl.yaw = std::clamp(3.f * yawErr, -1.f, 1.f);
			if (!jumpStarted) {
				ctl.boost = s.boost > 0;
				if (s.isOnGround && tick >= 10 && std::abs(yawErr) < 0.26f) {
					jumpStarted = true;
					jumpHold = 20;
				}
			} else {
				if (jumpHold > 0) {
					ctl.jump = true;
					if (--jumpHold == 0 && !doubleUsed && sc.target.z - s.pos.z > 200)
						doubleArmed = true;
				} else if (doubleArmed) {
					ctl.jump = true; doubleArmed = false; doubleUsed = true;
				} else {
					ctl.pitch = std::clamp(3.f * pitchErr, -1.f, 1.f);
				}
				float vAlong = s.vel.Dot(dir);
				ctl.boost = ly > 0.85f && s.boost > 0 && (!pol.cutoff || vAlong < std::sqrt(2.f * 650.f * l3));
			}
		}
		arena->Step();
		static bool trace = getenv("TTP_TRACE") != nullptr;
		if (trace && tick % 12 == 0) {
			CarState ps = car->GetState();
			printf("    t=%5.3f pos=(%6.0f,%6.0f,%6.0f) vel=(%5.0f,%5.0f,%5.0f) l3=%6.0f boost=%4.0f gnd=%d\n", tick * TICK, ps.pos.x, ps.pos.y, ps.pos.z, ps.vel.x, ps.vel.y, ps.vel.z, l3, ps.boost, ps.isOnGround);
		}
	}
	delete arena;
	return arrival;
}

// Best arrival over the policy set (min of the reached ones), -1 if none reached
static float BestTruth(const Scn& sc, float maxT) {
	std::vector<Policy> pols;
	if (sc.aerial) pols = { {false, 0.15f, false, true, false}, {false, 0.15f, false, false, false}, {false, 0.15f, false, false, true} };
	else for (bool flip : { false, true }) for (float by : { 0.15f, 0.5f }) for (bool ba : { false, true }) for (bool bt : { false, true }) {
		Policy p{ flip, by, ba }; p.brakeTurn = bt;
		pols.push_back(p);
	}
	float best = -1;
	for (const Policy& p : pols) {
		float t = Rollout(sc, p, maxT);
		if (t >= 0 && (best < 0 || t < best)) best = t;
	}
	return best;
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------
struct Stats {
	std::vector<float> errs, signedE;
	int miss = 0, over = 0, agreeUnreach = 0;
	void Add(float pred, float truth) {
		bool pu = pred >= 9998.f;
		if (truth < 0) { pu ? agreeUnreach++ : over++; return; }
		if (pu) { miss++; return; }
		errs.push_back(std::abs(pred - truth));
		signedE.push_back(pred - truth);
	}
	float Mean() const { double s = 0; for (float e : errs) s += e; return errs.empty() ? 0.f : (float)(s / errs.size()); }
	float SMean() const { double s = 0; for (float e : signedE) s += e; return signedE.empty() ? 0.f : (float)(s / signedE.size()); }
	float P(float p) const {
		if (errs.empty()) return 0;
		std::vector<float> v = errs; std::sort(v.begin(), v.end());
		return v[std::min((size_t)(p * v.size()), v.size() - 1)];
	}
	float Rmse() const { double s = 0; for (float e : errs) s += (double)e * e; return errs.empty() ? 0.f : (float)std::sqrt(s / errs.size()); }
};

static void PrintStatsHeader() {
	printf("  %-4s %5s %8s %8s %8s %8s %8s %6s %6s %10s\n", "ver", "n", "mean|e|", "signed", "p50", "p95", "max", "miss", "over", "ns/call");
}
static void PrintStats(const char* name, const Stats& s, double nsPerCall) {
	printf("  %-4s %5d %8.4f %+8.4f %8.4f %8.4f %8.4f %6d %6d %10.0f\n", name, (int)s.errs.size(), s.Mean(), s.SMean(),
		s.P(0.5f), s.P(0.95f), s.P(1.0f), s.miss, s.over, nsPerCall);
}

// ---------------------------------------------------------------------------
// Static-target suites
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

struct Case { Scn sc; float truth; };

template <class E>
static void RunStatic(const std::vector<Case>& cases, Stats& st, double& ns, int reps) {
	std::vector<typename E::Car> cars;
	for (const Case& c : cases)
		cars.push_back(ToEst<E>(c.sc.pos, c.sc.vel, c.sc.fwd, c.sc.boost, c.sc.airborne, true));
	volatile float sink = 0;
	for (size_t i = 0; i < cases.size(); i++)
		st.Add(E::pos3D(cars[i], cases[i].sc.target, REACH, FLT_MAX), cases[i].truth);
	double best = 1e18;
	for (int r = 0; r < reps; r++) {
		auto t0 = Clock::now();
		for (size_t i = 0; i < cases.size(); i++)
			sink = E::pos3D(cars[i], cases[i].sc.target, REACH, FLT_MAX);
		double d = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / cases.size();
		best = std::min(best, d);
	}
	ns = best;
}

static unsigned g_seed = 1337;
static std::mt19937 rng(1337);
static float Rand(float lo, float hi) { return lo + (hi - lo) * (rng() % 100000) / 100000.f; }

// Builds a scenario: car at pos spawn, target `dist` away along heading hdg (world yaw),
// facing yaw offset `yawDeg` from the target direction. Rejects scenarios whose path
// would leave a safe interior box so wall impacts don't pollute the truth.
static bool MakeScn(Scn& sc, float dist, float targetZ, float vTow, float yawDeg, float boost, bool air, float spawnZ, float vz) {
	float hdg = Rand(0, 2 * PI_F);
	Vec dir(std::sin(hdg), std::cos(hdg), 0);
	Vec pos(Rand(-2500, 2500), Rand(-3500, 3500), air ? spawnZ : RLConst::CAR_SPAWN_REST_Z);
	Vec tgt = pos + dir * dist;
	if (std::abs(tgt.x) > 3300 || std::abs(tgt.y) > 4300) return false;
	float yaw = yawDeg * PI_F / 180.f * (rng() & 1 ? 1.f : -1.f);
	float fa = hdg + yaw;
	sc.fwd = Vec(std::sin(fa), std::cos(fa), 0);
	sc.vel = sc.fwd * vTow; // speed along the nose (negative = reversing)
	sc.vel.z = vz;
	sc.pos = pos;
	sc.target = Vec(tgt.x, tgt.y, targetZ);
	sc.boost = boost;
	sc.airborne = air;
	return true;
}

static void RunSuite(const char* title, std::vector<Case>& cases, int reps) {
	printf("\n== %s (%zu scenarios) ==\n", title, cases.size());
	Stats s0, sp, s1; double n0, np, n1;
	RunStatic<V0>(cases, s0, n0, reps);
	RunStatic<VP>(cases, sp, np, reps);
	RunStatic<V1>(cases, s1, n1, reps);
	PrintStatsHeader();
	PrintStats("v0", s0, n0);
	PrintStats("pre", sp, np);
	PrintStats("v1", s1, n1);
	if (getenv("TTP_DUMP")) {
		for (const Case& c : cases) {
			auto car = ToEst<V0>(c.sc.pos, c.sc.vel, c.sc.fwd, c.sc.boost, c.sc.airborne, true);
			auto carP = ToEst<VP>(c.sc.pos, c.sc.vel, c.sc.fwd, c.sc.boost, c.sc.airborne, true);
			auto car1 = ToEst<V1>(c.sc.pos, c.sc.vel, c.sc.fwd, c.sc.boost, c.sc.airborne, true);
			Vec d = c.sc.target - c.sc.pos;
			float yawA = std::acos(std::clamp(c.sc.fwd.To2D().Normalized().Dot(d.To2D().Normalized()), -1.f, 1.f)) * 180.f / PI_F;
			printf("   dist %6.0f dz %5.0f yaw %4.0f vN %6.0f vz %5.0f boost %5.1f air %d  truth %7.3f  v0 %7.3f  pre %7.3f  v1 %7.3f\n", d.Length2D(), d.z, yawA,
				c.sc.vel.Dot(c.sc.fwd), c.sc.vel.z, c.sc.boost, c.sc.airborne, c.truth, V0::pos3D(car, c.sc.target, REACH, FLT_MAX),
				VP::pos3D(carP, c.sc.target, REACH, FLT_MAX), V1::pos3D(car1, c.sc.target, REACH, FLT_MAX));
		}
	}
}

static std::vector<Case> Build(int N, float maxT, bool aerialSuite, auto gen) {
	rng.seed(g_seed); // every suite is reproducible on its own (TTP_SEED to vary)
	std::vector<Case> out;
	int tries = 0;
	while ((int)out.size() < N && tries++ < N * 20) {
		Scn sc;
		if (!gen(sc)) continue;
		sc.aerial = aerialSuite;
		Case c{ sc, BestTruth(sc, maxT) };
		out.push_back(c);
	}
	return out;
}

static std::vector<Case> SuiteG() {
	return Build(160, 15.f, false, [](Scn& sc) {
		static const float D[] = { 400, 800, 1500, 2500, 3500, 5000, 6500 };
		static const float V[] = { -900, 0, 400, 900, 1300, 1600, 2000, 2250 };
		static const float B[] = { 0, 8, 25, 50, 100 };
		return MakeScn(sc, D[rng() % 7], 93, V[rng() % 8], 0, B[rng() % 5], false, 17, 0);
	});
}
static std::vector<Case> SuiteO() {
	return Build(160, 15.f, false, [](Scn& sc) {
		static const float D[] = { 800, 1500, 2500, 4000, 5500 };
		static const float V[] = { 0, 300, 800, 1400, 1900 };
		static const float Y[] = { 30, 60, 90, 120, 150, 180 };
		static const float B[] = { 0, 20, 60, 100 };
		return MakeScn(sc, D[rng() % 5], 93, V[rng() % 5], Y[rng() % 6], B[rng() % 4], false, 17, 0);
	});
}
static std::vector<Case> SuiteA() {
	return Build(160, 15.f, false, [](Scn& sc) {
		static const float D[] = { 600, 1500, 2500, 4000 };
		static const float V[] = { 0, 800, 1400, 1900 };
		static const float Z[] = { 120, 300, 600, 900 };
		static const float VZ[] = { -500, -100, 200, 500 };
		static const float B[] = { 0, 30, 100 };
		float vz = VZ[rng() % 4];
		float yaw = (rng() % 3) * 60.f;
		return MakeScn(sc, D[rng() % 4], 93, V[rng() % 4], yaw, B[rng() % 3], true, Z[rng() % 4], vz);
	});
}
static std::vector<Case> SuiteH() {
	return Build(120, 8.f, true, [](Scn& sc) {
		static const float D[] = { 800, 1800, 3000, 4200 };
		static const float V[] = { 0, 700, 1300, 1800 };
		static const float Z[] = { 300, 450, 700, 1000, 1400 };
		static const float Y[] = { 0, 0, 60, 120 };
		static const float B[] = { 25, 50, 75, 100 };
		return MakeScn(sc, D[rng() % 4], Z[rng() % 5], V[rng() % 4], Y[rng() % 4], B[rng() % 4], false, 17, 0);
	});
}

// ---------------------------------------------------------------------------
// Suite E: end-to-end random states (real ball physics) + scan speed
// ---------------------------------------------------------------------------
static float ChaseTruth(const Vec& cpos, const Vec& cvel, const Vec& cfwd, float cboost, bool cair, Vec ballPos, Vec ballVel) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState bs; bs.pos = ballPos; bs.vel = ballVel;
	arena->ball->SetState(bs);
	KillPads(arena);
	std::vector<BallState> pred(601);
	arena->StepBallTraj(600, pred.data() + 1);
	pred[0] = bs;
	arena->ball->SetState(bs);

	Car* car = arena->AddCar(Team::BLUE);
	CarState st;
	st.pos = cpos; st.rotMat = RotMat::LookAt(cfwd, { 0, 0, 1 });
	st.vel = cvel; st.boost = cboost; st.isOnGround = !cair;
	st.flipTime = 10; // no artificial 0.3s pitch lock after SetState
	car->SetState(st);

	float contact = -1;
	bool landed = !cair, jumpStarted = false, doubleArmed = false, doubleUsed = false;
	int jumpHold = 0, flipTick = -1;
	for (int tick = 0; tick < 600; tick++) {
		if (tick > 0 && tick % 360 == 0) KillPads(arena);
		CarState cs = car->GetState();
		BallState ball = arena->ball->GetState();
		float dev = ball.pos.Dist(pred[tick].pos);
		float dist = cs.pos.Dist(ball.pos);
		if (dist <= REACH || dev > 30.f) { contact = RS_MAX(tick - 1, 0) * TICK; break; }
		if (!landed) { if (cs.isOnGround) landed = true; arena->Step(); continue; }

		Vec aim = pred[RS_MIN(tick + 30, 600)].pos;
		Vec toAim = aim - cs.pos;
		Vec dir = toAim * (1.f / (toAim.Length() + FLT_EPSILON));
		float ly = dir.Dot(cs.rotMat.forward), lx = dir.Dot(cs.rotMat.right), lz = dir.Dot(cs.rotMat.up);
		float pitchErr = std::atan2(lz, std::sqrt(ly * ly + lx * lx) + FLT_EPSILON);
		float yawErr = std::atan2(lx, ly + FLT_EPSILON);
		CarControls& ctl = car->controls;
		ctl.throttle = 1;
		ctl.steer = std::clamp(2.f * yawErr, -1.f, 1.f);
		ctl.yaw = std::clamp(3.f * yawErr, -1.f, 1.f);
		ctl.pitch = 0; ctl.roll = 0; ctl.jump = false; ctl.boost = false;
		if (ball.pos.z <= 260.f) {
			Vec fv(cs.vel.x, cs.vel.y, 0), fd(dir.x, dir.y, 0);
			float fl = fd.Length();
			if (fl > 1 && fv.Dot(fd) / fl < -10) ctl.throttle = -1;
			ctl.boost = ly > 0.7f && cs.boost > 0;
			// Dodge like a player: chain forward flips while it pays and the ball is far off
			if (flipTick >= 0 && tick - flipTick > 30 && cs.isOnGround) flipTick = -1;
			if (flipTick < 0 && cs.isOnGround && ly > 0.97f && dist > 1500.f &&
				RLGC::DriveEstimator::ShouldFlip(cs.vel.Length() + 8.f, cs.boost))
				flipTick = tick;
			if (flipTick >= 0) {
				int ft = tick - flipTick;
				if (ft < 3) ctl.jump = true;
				else if (ft == DODGE_PRESS_TICK) { ctl.jump = true; ctl.pitch = forwardDodgePitch; }
			}
		} else if (!jumpStarted) {
			ctl.boost = cs.boost > 0;
			if (cs.isOnGround) { jumpStarted = true; jumpHold = 20; }
		} else {
			if (jumpHold > 0) {
				ctl.jump = true;
				if (--jumpHold == 0 && !doubleUsed && ball.pos.z - cs.pos.z > 200) doubleArmed = true;
			} else if (doubleArmed) {
				ctl.jump = true; doubleArmed = false; doubleUsed = true;
			} else ctl.pitch = std::clamp(3.f * pitchErr, -1.f, 1.f);
			ctl.boost = ly > 0.85f && cs.boost > 0 && cs.vel.Dot(dir) < std::sqrt(2.f * 650.f * cs.pos.Dist(ball.pos));
		}
		arena->Step();
	}
	delete arena;
	return contact;
}

struct TrackerPred {
	BallPredTracker* bpt;
	const int* ticks;
	Vec cache[16]; bool have[16];
	void Reset() { memset(have, 0, sizeof(have)); }
	Vec SamplePos(int i) {
		if (!have[i]) { cache[i] = bpt->GetBallStateForTime(ticks[i] * TICK).pos; have[i] = true; }
		return cache[i];
	}
	Vec PosAtTime(float t) { return bpt->GetBallStateForTime(t).pos; }
};

struct StateE {
	Vec ballPos, ballVel;
	Vec pos[2], vel[2], fwd[2];
	float boost[2];
	bool air[2];
	float truth[2];
};

static void SuiteE() {
	static const int TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
	const int NS = sizeof(TICKS) / sizeof(TICKS[0]);
	std::vector<StateE> states;
	int N = 260;
	while ((int)states.size() < N) {
		StateE s;
		s.ballPos = { Rand(-2800, 2800), Rand(-3800, 3800), Rand(93, 1500) };
		s.ballVel = { Rand(-1400, 1400), Rand(-1400, 1400), Rand(-500, 500) };
		for (int c = 0; c < 2; c++) {
			float yaw = Rand(0, 2 * PI_F);
			s.fwd[c] = Vec(std::sin(yaw), std::cos(yaw), 0);
			bool air = Rand(0, 1) < 0.35f;
			s.pos[c] = Vec(Rand(-2800, 2800), Rand(-3800, 3800), air ? Rand(100, 600) : 17.f);
			s.vel[c] = Vec(Rand(-1200, 1200), Rand(-1200, 1200), air ? Rand(-500, 200) : 0.f);
			s.boost[c] = Rand(0, 100);
			s.air[c] = air;
		}
		if (s.pos[0].Dist(s.ballPos) < 200 || s.pos[1].Dist(s.ballPos) < 200) continue;
		for (int c = 0; c < 2; c++)
			s.truth[c] = ChaseTruth(s.pos[c], s.vel[c], s.fwd[c], s.boost[c], s.air[c], s.ballPos, s.ballVel);
		states.push_back(s);
	}

	// Ball prediction per state (shared by both versions)
	std::vector<BallPredTracker*> trackers;
	for (const StateE& s : states) {
		Arena* a = Arena::Create(GameMode::SOCCAR);
		BallState bs; bs.pos = s.ballPos; bs.vel = s.ballVel;
		a->ball->SetState(bs);
		trackers.push_back(new BallPredTracker(a, 600));
		delete a;
	}

	auto runVer = [&](auto tag, const char* name, Stats& st, Stats& low, double& ns, int& agree, int& decided, int reps, std::vector<float>& predOut) {
		using E = decltype(tag);
		std::vector<float> pred(states.size() * 2);
		auto once = [&](bool record) {
			for (size_t i = 0; i < states.size(); i++) {
				TrackerPred tp{ trackers[i], TICKS };
				for (int c = 0; c < 2; c++) {
					tp.Reset();
					auto car = ToEst<E>(states[i].pos[c], states[i].vel[c], states[i].fwd[c], states[i].boost[c], states[i].air[c], true);
					pred[i * 2 + c] = E::scan(car, tp, TICKS, NS, 9999.f);
				}
			}
		};
		once(true);
		predOut = pred;
		for (size_t i = 0; i < states.size(); i++) {
			for (int c = 0; c < 2; c++) {
				st.Add(pred[i * 2 + c], states[i].truth[c]);
				if (!states[i].air[c] && states[i].ballPos.z <= 227.f)
					low.Add(pred[i * 2 + c], states[i].truth[c]);
			}
			float t0 = states[i].truth[0], t1 = states[i].truth[1];
			if (t0 >= 0 || t1 >= 0) {
				decided++;
				bool trueOrange = t1 >= 0 && (t0 < 0 || t1 < t0);
				bool estOrange = pred[i * 2 + 1] < pred[i * 2];
				agree += (estOrange == trueOrange);
			}
		}
		double best = 1e18;
		for (int r = 0; r < reps; r++) {
			auto t0 = Clock::now();
			once(false);
			best = std::min(best, std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / (states.size() * 2));
		}
		ns = best;
	};

	printf("\n== E: end-to-end random states, real ball + chase truth (%zu states, 2 cars each) ==\n", states.size());
	Stats a, p, b, la, lp, lb; double na, np, nb; int ag0 = 0, dc0 = 0, agp = 0, dcp = 0, ag1 = 0, dc1 = 0;
	std::vector<float> pv0, pvp, pv1;
	runVer(V0{}, "v0", a, la, na, ag0, dc0, 20, pv0);
	runVer(VP{}, "pre", p, lp, np, agp, dcp, 20, pvp);
	runVer(V1{}, "v1", b, lb, nb, ag1, dc1, 20, pv1);
	PrintStatsHeader();
	PrintStats("v0", a, na);
	PrintStats("pre", p, np);
	PrintStats("v1", b, nb);
	printf("  -- subset: grounded car, ball low (z<=227) --\n");
	PrintStats("v0", la, 0);
	PrintStats("pre", lp, 0);
	PrintStats("v1", lb, 0);
	printf("  decision agreement vs true first contact: v0 %d/%d (%.1f%%)   pre %d/%d (%.1f%%)   v1 %d/%d (%.1f%%)\n",
		ag0, dc0, 100.0 * ag0 / std::max(dc0, 1), agp, dcp, 100.0 * agp / std::max(dcp, 1), ag1, dc1, 100.0 * ag1 / std::max(dc1, 1));
	{
		int flips = 0, both = 0;
		for (size_t i = 0; i < states.size(); i++) {
			bool o0 = pv0[i * 2 + 1] < pv0[i * 2], o1 = pv1[i * 2 + 1] < pv1[i * 2];
			flips += (o0 != o1);
			both += (pv0[i * 2] >= 9998.f && pv0[i * 2 + 1] >= 9998.f) != (pv1[i * 2] >= 9998.f && pv1[i * 2 + 1] >= 9998.f);
		}
		printf("  possession label (orange<blue) differs v0 vs v1 in %d/%zu states; both-unreachable status differs in %d\n", flips, states.size(), both);
	}
	printf("  (ns/call here = one full TimeToBall scan, uncapped, per car)\n");
	{
		// Pruning soundness: the scan skips a sample when arrivalLowerBound exceeds its time.
		// Unsound = the bound says "can't arrive by st" but timeToPos3D arrives strictly
		// before st (r == st is the estimator's "stopped at maxTime" return, not an arrival)
		auto check = [&](auto tag, const char* name) {
			using E = decltype(tag);
			int bad[2] = { 0, 0 }, n[2] = { 0, 0 };
			for (size_t i = 0; i < states.size(); i++) {
				for (int c = 0; c < 2; c++) {
					TrackerPred tp{ trackers[i], TICKS };
					tp.Reset();
					auto car = ToEst<E>(states[i].pos[c], states[i].vel[c], states[i].fwd[c], states[i].boost[c], states[i].air[c], true);
					for (int k = 0; k < NS; k++) {
						float st = TICKS[k] * TICK;
						Vec bp = tp.SamplePos(k);
						bool ground = !car.airborne && (bp.z - car.pos.z) <= REACH + 60;
						float lbv = E::bound(car, bp, REACH, st), r = E::pos3D(car, bp, REACH, st);
						n[ground]++;
						if (lbv > st && r < st - 1e-4f) {
							bad[ground]++;
							if (getenv("TTP_PRUNE_DBG"))
								printf("    %s unsound: car %zu/%d sample %d st %.3f bound %.3f r %.3f air %d z %.0f\n", name, i, c, k, st, lbv, r, (int)car.airborne, bp.z);
						}
					}
				}
			}
			printf("  pruning check %-3s: unsound samples aerial/land routes %d/%d, ground route %d/%d\n", name, bad[0], n[0], bad[1], n[1]);
		};
		check(VP{}, "pre");
		check(V1{}, "v1");
	}
	for (auto* t : trackers) delete t;
}

#include "suite_r.inc"
#include "suite_x.inc"

int main(int argc, char** argv) {
	RocketSim::Init("collision_meshes", true);
	if (getenv("TTP_SEED")) { g_seed = (unsigned)atoi(getenv("TTP_SEED")); rng.seed(g_seed); }
	printf("seed %u\n", g_seed);
	std::string which = argc > 1 ? argv[1] : "GOAHER";
	auto has = [&](char c) { return which.find(c) != std::string::npos || which.find(c + 32) != std::string::npos; };

	if (has('G')) { auto c = SuiteG(); RunSuite("G: ground, facing target", c, 30); }
	if (has('O')) { auto c = SuiteO(); RunSuite("O: ground, off-facing", c, 30); }
	if (has('A')) { auto c = SuiteA(); RunSuite("A: airborne spawn, low target (land then drive)", c, 30); }
	if (has('H')) { auto c = SuiteH(); RunSuite("H: aerial heights", c, 30); }
	if (has('P')) { // per-policy truth for one ground case
		Scn sc; sc.pos = Vec(0, -3500, 17); sc.fwd = Vec(0, 1, 0); sc.vel = Vec(0, 1300, 0); sc.boost = 0;
		sc.target = Vec(0, 3000, 93);
		for (bool flip : { false, true }) for (float by : { 0.15f, 0.5f }) {
			Policy p{ flip, by, false }; printf("flip %d by %.2f -> %.3f\n", flip, by, Rollout(sc, p, 15.f)); }
		printf("v0 %.3f v1 %.3f\n", V0::pos3D(ToEst<V0>(sc.pos, sc.vel, sc.fwd, 0, false, true), sc.target, REACH, FLT_MAX), V1::pos3D(ToEst<V1>(sc.pos, sc.vel, sc.fwd, 0, false, true), sc.target, REACH, FLT_MAX));
	}
	if (has('F')) { // flip landing speed study: kick speed, airtime, landing speed
		for (float v0 : { 1410.f, 1500.f, 1600.f, 1700.f }) {
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			BallState bs; bs.pos = { 0, -20000, 2000 }; arena->ball->SetState(bs); KillPads(arena);
			Car* car = arena->AddCar(Team::BLUE);
			CarState st; st.pos = { 0, -4000, 17 }; st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 }); st.vel = { 0, v0, 0 }; st.isOnGround = true;
			car->SetState(st);
			float kick = 0, land = 0; int airTicks = 0; bool wasAir = false, done = false;
			for (int tick = 0; tick < 600 && !done; tick++) {
				CarControls& ctl = car->controls; ctl.throttle = 1; ctl.boost = false; ctl.jump = false; ctl.pitch = 0;
				if (tick < 3) ctl.jump = true; else if (tick == 10) { ctl.jump = true; ctl.pitch = forwardDodgePitch; }
				arena->Step();
				CarState cs = car->GetState();
				if (tick == 14) kick = cs.vel.y;
				if (!cs.isOnGround) { wasAir = true; airTicks++; }
				if (wasAir && cs.isOnGround && tick > 20) { land = cs.vel.y; for (int k = 0; k < 24; k++) { car->controls.throttle = 1; arena->Step(); } land = car->GetState().vel.y; done = true; }
			}
			printf("v0 %.0f kick %.0f air %.2fs landed+0.2s %.0f ratio %.3f\n", v0, kick, airTicks / 120.f, land, land / kick);
			delete arena;
		}
	}
	if (has('T')) { // trace one aerial scenario
		Scn sc; sc.pos = Vec(0, -2000, 17); sc.fwd = Vec(0, 1, 0); sc.vel = Vec(0, 0, 0); sc.boost = 75;
		sc.target = Vec(0, -200, 300); sc.aerial = true;
		float t = Rollout(sc, { false, 0.15f, false, false, true }, 8.f);
		auto car = ToEst<V1>(sc.pos, sc.vel, sc.fwd, sc.boost, false, true);
		printf("truth %.3f  v0 %.3f\n", t, V0::pos3D(ToEst<V0>(sc.pos, sc.vel, sc.fwd, sc.boost, false, true), sc.target, REACH, FLT_MAX));
	}
	if (has('C')) { // control sign calibration: hold one air input from rest, report orientation change
		const char* names[] = { "pitch", "yaw", "roll" };
		for (int ax = 0; ax < 3; ax++) {
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			Car* car = arena->AddCar(Team::BLUE);
			CarState st; st.pos = { 0, 0, 1000 }; st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 }); st.isOnGround = false; st.flipTime = 10;
			car->SetState(st);
			for (int t = 0; t < 12; t++) {
				CarControls& c = car->controls; c = CarControls();
				(ax == 0 ? c.pitch : ax == 1 ? c.yaw : c.roll) = 1;
				arena->Step();
			}
			CarState s = car->GetState();
			printf("%s=+1: fwd=(%.2f,%.2f,%.2f) right=(%.2f,%.2f,%.2f) up=(%.2f,%.2f,%.2f) angVel=(%.2f,%.2f,%.2f) w.right=%.2f w.up=%.2f w.fwd=%.2f\n", names[ax],
				s.rotMat.forward.x, s.rotMat.forward.y, s.rotMat.forward.z, s.rotMat.right.x, s.rotMat.right.y, s.rotMat.right.z,
				s.rotMat.up.x, s.rotMat.up.y, s.rotMat.up.z, s.angVel.x, s.angVel.y, s.angVel.z,
				s.angVel.Dot(s.rotMat.right), s.angVel.Dot(s.rotMat.up), s.angVel.Dot(s.rotMat.forward));
			delete arena;
		}
	}
	if (has('E')) SuiteE();
	if (has('R')) SuiteR();
	if (has('X')) SuiteX();
	if (has('Y')) SuiteXTrace();
	if (has('J')) ProbeJump();
	if (has('Q')) ProbeRotate();
	return 0;
}
