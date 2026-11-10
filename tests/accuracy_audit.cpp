// Randomized end-to-end accuracy audit for PossessionReward's TimeToBall scan.
// For N seeded random 1v1 states:
//   - each car's scan time comes from the REAL PossessionReward (single-car GameState
//     per car so the value is uncapped, plus a combined state for the decision check)
//   - each car's truth comes from a real RocketSim lead-pursuit chase (same controller
//     family as tests/possession_scan_test.cpp: aim at the ball ~0.25s ahead, aerial
//     branch for high balls, no ground dodges - pessimistic-safe like the scan test)
// Reports per-regime signed errors (pred - truth; negative = model too fast), the
// possession-decision agreement vs the true first-contact winner, reachability
// mismatches, hard-landing tumble suspects, and the (150,210] ground-gate band
// prevalence. Also times the PreStep sweeps.
//
// Measurement only - no estimator changes.
//
// Build (from repo root): tests\build_accuracy_audit.bat
// Run: out\accuracy_audit.exe

#include <cstdio>
#include <cmath>
#include <chrono>
#include <random>
#include <algorithm>
#include <string>
#include <vector>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rocketsim/BallPredTracker.h"
#include "../sim/rewards/CommonRewards.h"

using namespace RocketSim;
using namespace RLGC;

static constexpr float BALL_TOUCH_REACH = 150;
static constexpr float TICK_TIME = 1 / 120.f;

// ---------------------------------------------------------------------------
// Truth: lead-pursuit chase in a real arena (copied from possession_scan_test)
// ---------------------------------------------------------------------------
static float ChaseTruth(const EstimateCar& start, Vec ballPos, Vec ballVel) {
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
	bool landed = !start.airborne;
	bool jumpStarted = false;
	int jumpHoldLeft = 0;
	bool doubleArmed = false;
	bool doubleUsed = false;

	for (int tick = 0; tick < 600; tick++) {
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

		// Contact: within reach of the ball, or the ball left its untouched path
		float dev = ball.pos.Dist(pred[RS_MIN(tick, 600)].pos);
		float dist = cs.pos.Dist(ball.pos);
		if (dist <= BALL_TOUCH_REACH || dev > 30.f) {
			contact = RS_MAX(tick - 1, 0) * TICK_TIME;
			break;
		}

		if (!landed) {
			if (cs.isOnGround)
				landed = true;
			arena->Step();
			continue;
		}

		// Lead pursuit: aim where the ball will be in ~0.25s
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
		if (!wantAerial) {
			// Ground: horizontal brake mirror (never key it on the 3D dot - the
			// vertical fall velocity latches the car in reverse)
			Vec flatVel = Vec(cs.vel.x, cs.vel.y, 0);
			Vec flatDir = Vec(dir.x, dir.y, 0);
			float fl = flatDir.Length();
			if (fl > 1 && (flatVel.Dot(flatDir) / fl) < -10)
				ctl.throttle = -1;
			ctl.boost = ly > 0.7f && cs.boost > 0;
		} else if (!jumpStarted) {
			ctl.boost = cs.boost > 0;
			if (cs.isOnGround) {
				jumpStarted = true;
				jumpHoldLeft = 20;
			}
		} else {
			if (jumpHoldLeft > 0) {
				ctl.jump = true;
				jumpHoldLeft--;
				if (jumpHoldLeft == 0 && !doubleUsed && ball.pos.z - cs.pos.z > 200)
					doubleArmed = true;
			} else if (doubleArmed) {
				ctl.jump = true;
				doubleArmed = false;
				doubleUsed = true;
			} else {
				ctl.pitch = std::clamp(3.f * pitchErr, -1.f, 1.f);
			}
			float vAlong = cs.vel.Dot(dir);
			ctl.boost = ly > 0.85f && cs.boost > 0 && vAlong < std::sqrt(2.f * 650.f * cs.pos.Dist(ball.pos));
		}

		arena->Step();
	}

	delete arena;
	return contact;
}

// ---------------------------------------------------------------------------
struct Stats {
	std::vector<float> errs;   // |pred - truth| where both finite
	std::vector<float> signed_; // pred - truth
	void Add(float pred, float truth) {
		errs.push_back(std::abs(pred - truth));
		signed_.push_back(pred - truth);
	}
	size_t n() const { return errs.size(); }
	float Mean() const { float s = 0; for (float e : errs) s += e; return n() ? s / n() : 0; }
	float SignedMean() const { float s = 0; for (float e : signed_) s += e; return n() ? s / n() : 0; }
	float P(float p) const {
		if (!n()) return 0;
		std::vector<float> v = errs;
		std::sort(v.begin(), v.end());
		return v[RS_MIN((size_t)(p * v.size()), v.size() - 1)];
	}
	float Max() const { float m = 0; for (float e : errs) m = RS_MAX(m, e); return m; }
};

struct Regime {
	const char* name;
	Stats stats;
	int missed = 0;   // pred 9999, truth reached
	int overclaimed = 0; // pred finite, truth never reached
	int count = 0;
};

static void Report(const char* title, const std::vector<Regime>& regs) {
	printf("\n== %s ==\n", title);
	printf("%-28s %5s %7s %7s %7s %7s %7s %6s %6s\n", "regime", "n", "mean", "signed", "p50", "p95", "max", "miss", "over");
	for (const Regime& r : regs) {
		printf("%-28s %5d %7.3f %+7.3f %7.3f %7.3f %7.3f %6d %6d\n",
			r.name, (int)r.stats.n(), r.stats.Mean(), r.stats.SignedMean(), r.stats.P(0.5f), r.stats.P(0.95f), r.stats.Max(), r.missed, r.overclaimed);
	}
}

int main() {
	RocketSim::Init("collision_meshes", true);

	std::mt19937 rng(4242);
	auto rand = [&](float lo, float hi) { return lo + (hi - lo) * (rng() % 100000) / 100000.f; };

	const int STATES = 300;
	const double PI = 3.14159265358979;

	Regime grounded = { "car grounded" }, airborne = { "car airborne" };
	Regime face0 = { "facing 0-30deg" }, face30 = { "facing 30-90deg" };
	Regime face90 = { "facing 90-150deg" }, face150 = { "facing 150-180deg" };
	Regime ballLow = { "ball low (z<=227)" }, ballMid = { "ball mid (227-800)" }, ballHigh = { "ball high (>800)" };
	Regime tumble = { "hard landing (tumble?)" }, cleanAir = { "soft landing airborne" };
	Stats all;
	int missed = 0, overclaimed = 0, bothUnreachableTrue = 0;
	int decisionAgree = 0, decisionDecided = 0;
	int bandHits = 0;
	int tumbleCount = 0;

	double preStepUsTotal = 0;
	long preStepCount = 0;

	for (int s = 0; s < STATES; s++) {
		Vec ballPos = { rand(-2800, 2800), rand(-3800, 3800), rand(93, 1500) };
		Vec ballVel = { rand(-1400, 1400), rand(-1400, 1400), rand(-500, 500) };

		EstimateCar cars[2];
		for (int c = 0; c < 2; c++) {
			EstimateCar& car = cars[c];
			float yaw = (float)(rand(0, 2 * PI));
			car.forward = Vec((float)std::sin(yaw), (float)std::cos(yaw), 0);
			bool air = rand(0, 1) < 0.35f;
			car.pos = Vec(rand(-2800, 2800), rand(-3800, 3800), air ? rand(100, 600) : 17);
			car.vel = Vec(rand(-1200, 1200), rand(-1200, 1200), air ? rand(-500, 200) : 0);
			car.boost = rand(0, 100);
			car.airborne = air;
			car.canDoubleJump = true;
			// skip degenerate: ball already within reach of the car
		}
		if (cars[0].pos.Dist(ballPos) < 200 || cars[1].pos.Dist(ballPos) < 200)
			continue;

		// --- Predictions: single-car states (uncapped) via the real reward class ---
		float predTimes[2];
		for (int c = 0; c < 2; c++) {
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			Car* car = arena->AddCar(Team::BLUE);
			CarState st;
			st.pos = cars[c].pos;
			st.rotMat = RotMat::LookAt(cars[c].forward, { 0, 0, 1 });
			st.vel = cars[c].vel;
			st.boost = cars[c].boost;
			st.isOnGround = !cars[c].airborne;
			car->SetState(st);
			BallState bs;
			bs.pos = ballPos;
			bs.vel = ballVel;
			arena->ball->SetState(bs);

			GameState gs(arena);
			PossessionReward rew;
			rew.Reset(gs);
			auto tp0 = std::chrono::steady_clock::now();
			rew.PreStep(gs);
			preStepUsTotal += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count();
			preStepCount++;
			std::vector<std::pair<std::string, float>> dbg;
			rew.GetDebugInfo(dbg);
			predTimes[c] = dbg[0].second; // MinTimeToBall Blue = this car's uncapped scan time
			delete arena;
		}

		// Combined state for the decision check (the exact thing the reward outputs)
		{
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			Car* blue = arena->AddCar(Team::BLUE);
			Car* orange = arena->AddCar(Team::ORANGE);
			for (int c = 0; c < 2; c++) {
				CarState st;
				st.pos = cars[c].pos;
				st.rotMat = RotMat::LookAt(cars[c].forward, { 0, 0, 1 });
				st.vel = cars[c].vel;
				st.boost = cars[c].boost;
				st.isOnGround = !cars[c].airborne;
				(c ? orange : blue)->SetState(st);
			}
			BallState bs;
			bs.pos = ballPos;
			bs.vel = ballVel;
			arena->ball->SetState(bs);
			GameState gs(arena);
			PossessionReward rew;
			rew.Reset(gs);
			auto tp0 = std::chrono::steady_clock::now();
			rew.PreStep(gs);
			preStepUsTotal += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count();
			preStepCount++;
			std::vector<std::pair<std::string, float>> dbg;
			rew.GetDebugInfo(dbg);
			float minBlue = dbg[0].second, minOrange = dbg[1].second;
			bool estOrangeWins = minOrange < minBlue;

			// --- Truth chases ---
			float truth[2];
			for (int c = 0; c < 2; c++)
				truth[c] = ChaseTruth(cars[c], ballPos, ballVel);

			bool trueOrangeWins = truth[1] >= 0 && (truth[0] < 0 || truth[1] < truth[0]);
			bool decided = truth[0] >= 0 || truth[1] >= 0;
			if (decided) {
				decisionDecided++;
				decisionAgree += (estOrangeWins == trueOrangeWins);
			} else {
				bothUnreachableTrue++;
			}

			for (int c = 0; c < 2; c++) {
				const EstimateCar& car = cars[c];
				float pred = predTimes[c], tr = truth[c];

				// regime tagging
				Regime* reg = car.airborne ? &airborne : &grounded;
				float ang = 0;
				{
					Vec toB = ballPos - car.pos;
					Vec flatDir = toB.To2D();
					float fl = flatDir.Length2D();
					if (fl > 1) {
						flatDir /= fl;
						Vec f2 = car.forward.To2D();
						float f2l = f2.Length2D();
						if (f2l > FLT_EPSILON)
							ang = std::abs(std::acos(std::clamp(f2.Normalized().Dot(flatDir), -1.f, 1.f))) * 180.f / (float)PI;
					}
				}
				Regime* frec = ang < 30 ? &face0 : ang < 90 ? &face30 : ang < 150 ? &face90 : &face150;
				Regime* breg = ballPos.z <= 227 ? &ballLow : ballPos.z <= 800 ? &ballMid : &ballHigh;

				reg->count++; frec->count++; breg->count++;
				if (tr < 0 && pred >= 9998) continue;       // both unreachable: agree
				if (tr < 0) { overclaimed++; reg->overclaimed++; frec->overclaimed++; breg->overclaimed++; continue; }
				if (pred >= 9998) { missed++; reg->missed++; frec->missed++; breg->missed++; continue; }

				all.Add(pred, tr);
				reg->stats.Add(pred, tr);
				frec->stats.Add(pred, tr);
				breg->stats.Add(pred, tr);

				if (car.airborne) {
					float dz = car.pos.z - 17;
					float impact = std::sqrt(car.vel.z * car.vel.z + 2.f * 650.f * RS_MAX(dz, 0.f));
					if (impact > 450 && pred - tr < -1.5f) {
						tumbleCount++;
						tumble.stats.Add(pred, tr);
					} else {
						cleanAir.stats.Add(pred, tr);
					}
				}
			}
		}

		// Height-band prevalence: does any early sample put the ball in the
		// (150, 210] relative-height ground-gate band for either car?
		{
			Arena* seed = Arena::Create(GameMode::SOCCAR);
			BallState bs;
			bs.pos = ballPos;
			bs.vel = ballVel;
			seed->ball->SetState(bs);
			BallPredTracker tracker(seed, 600);
			delete seed;
			for (int c = 0; c < 2; c++) {
				for (int t : { 30, 60, 90, 120, 180, 240 }) {
					float h = tracker.GetBallStateForTime(t * TICK_TIME).pos.z - cars[c].pos.z;
					if (h > 150 && h <= 210) { bandHits++; break; }
				}
			}
		}
	}

	Report("Per-car accuracy by car state", { grounded, airborne });
	Report("Per-car accuracy by facing angle", { face0, face30, face90, face150 });
	Report("Per-car accuracy by ball height", { ballLow, ballMid, ballHigh });
	Report("Airborne landing split", { tumble, cleanAir });

	printf("\nOverall: %d comparable cases, mean %.3fs, signed mean %+.3fs, p50 %.3f, p95 %.3f, max %.3f\n",
		(int)all.n(), all.Mean(), all.SignedMean(), all.P(0.5f), all.P(0.95f), all.Max());
	printf("Reachability: %d missed (pred 9999, reachable), %d overclaimed (pred finite, unreachable)\n", missed, overclaimed);
	printf("Decision agreement (est winner == true first-contact): %d/%d decided states (%.1f%%), %d truly-unreachable\n",
		decisionAgree, decisionDecided, decisionDecided ? 100.0 * decisionAgree / decisionDecided : 0, bothUnreachableTrue);
	printf("Ground-gate band (rel height 150-210] hit states: %d (of %d cars sampled)\n", bandHits, STATES * 2);
	printf("Hard-landing tumble suspects (impact>450, pred-truth < -1.5s): %d\n", tumbleCount);
	printf("PreStep (2 cars, 11 samples, interval 1): %.1f us per call over %d calls\n",
		preStepUsTotal / RS_MAX(preStepCount, 1), (int)preStepCount);
	return 0;
}
