// Unit tests for AerialDistanceReward (sim/rewards/CommonRewards.h)
// Build + run from repo root: bench\build_aerial_test.bat  ->  out\aerial_distance_test.exe
// Uses hand-built GameStates (no arena), so every case is exact and deterministic.
// Set AERIAL_TEST_RECORD=<file> to also write every step of every test as JSON lines, which
// bench/aerial_test_viz.py replays into RocketSimVis.
#include "../sim/rewards/CommonRewards.h"
#include "../sim/rewards/ZeroSumReward.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>

using namespace RLGC;

static int g_fails = 0, g_checks = 0;

// Frame recorder for the visualizer
static FILE* g_rec = nullptr;
static const char* g_testName = "";
static int g_simCounter = 0;

static void WriteVec(FILE* f, const Vec& v) { fprintf(f, "[%.2f,%.2f,%.2f]", v.x, v.y, v.z); }

#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fails++; \
	printf("  FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); printf(__VA_ARGS__); printf("\n"); } } while (0)

static bool Near(float a, float b, float eps = 1e-3f) { return fabsf(a - b) <= eps * RS_MAX(1.f, fabsf(b)); }

constexpr float DT = 4 / 120.f; // tickSkip 4
constexpr float HS = 1, DS = 1;  // unit scales so expected values are easy to write down
constexpr float RAMP = CommonValues::RAMP_HEIGHT;
constexpr float NORM = CommonValues::BACK_WALL_Y;

// Small harness: a GameState we mutate step by step
struct Sim {
	GameState gs;
	AerialDistanceReward rew;
	int simId = g_simCounter++;

	Sim(int numPlayers, float minGap = 0.3f, float minSep = 250.f) : rew(HS, DS, minGap, minSep) {
		gs.players.resize(numPlayers);
		for (int i = 0; i < numPlayers; i++) {
			auto& p = gs.players[i];
			p.index = i;
			p.carId = 10 + i;
			p.team = (i % 2 == 0) ? Team::BLUE : Team::ORANGE;
			p.pos = Vec(i * 1000.f, 0, 17);
		}
		gs.ball.pos = Vec(0, 0, 93);
		gs.deltaTime = DT;
		rew.Reset(gs);
	}

	Player& P(int i) { return gs.players[i]; }

	// Advance one step: caller has already set positions; touched = which players touched this step
	std::vector<float> Step(std::vector<int> touched = {}) {
		for (auto& p : gs.players) p.ballTouchedStep = false;
		for (int i : touched) gs.players[i].ballTouchedStep = true;
		rew.PreStep(gs);
		std::vector<float> out;
		rew.GetAllRewardsInto(gs, false, out);
		Record(out);
		return out;
	}

	// One JSON line per step: positions, touches, chain state and rewards
	void Record(const std::vector<float>& out) {
		if (!g_rec) return;
		FILE* f = g_rec;
		fprintf(f, "{\"test\":\"%s\",\"sim\":%d,\"dt\":%.5f,\"minGap\":%.3f,\"minSep\":%.1f,\"ball\":",
			g_testName, simId, gs.deltaTime, rew.minTouchGap, rew.minSeparation);
		WriteVec(f, gs.ball.pos);
		fprintf(f, ",\"cars\":[");
		for (size_t i = 0; i < gs.players.size(); i++) {
			auto& p = gs.players[i];
			auto& c = rew.GetChain((int)i);
			fprintf(f, "%s{\"id\":%u,\"team\":%d,\"pos\":", i ? "," : "", p.carId, (int)p.team);
			WriteVec(f, p.pos);
			fprintf(f, ",\"touched\":%s,\"active\":%s,\"segStart\":", p.ballTouchedStep ? "true" : "false", c.active ? "true" : "false");
			WriteVec(f, c.lastTouchBallPos);
			fprintf(f, ",\"gap\":%.4f,\"sep\":%.1f,\"lastGap\":%.4f,\"lastSep\":%.1f,\"reward\":%.6f}",
				c.timeSinceTouch, c.maxSeparation, c.lastGap, c.lastSeparation, out[i]);
		}
		fprintf(f, "]}\n");
	}
};

// Expected direction factor for a ball move from `from` by `move`, for a team
static float Direction(Team team, Vec from, Vec move) {
	Vec opp = team == Team::BLUE ? CommonValues::ORANGE_GOAL_BACK : CommonValues::BLUE_GOAL_BACK;
	Vec own = team == Team::BLUE ? CommonValues::BLUE_GOAL_BACK : CommonValues::ORANGE_GOAL_BACK;
	return 0.5f + 0.25f * ((opp - from).Normalized().Dot(move.Normalized()) - (own - from).Normalized().Dot(move.Normalized()));
}

// Puts player 0 in the air at `carPos` with the ball just above its nose and touches it (chain start)
static float StartChain(Sim& s, Vec carPos, int player = 0) {
	s.P(player).pos = carPos;
	s.gs.ball.pos = carPos + Vec(0, 0, 150);
	return s.Step({ player })[player];
}

// Simulates a bounce: ball flies away from the car for `steps` steps (car and ball moving with
// constant velocities), then the car touches it again. Returns the reward of the final touch.
static float Bounce(Sim& s, int steps, Vec carVel, Vec ballVel, int player = 0) {
	for (int k = 0; k < steps; k++) {
		s.P(player).pos += carVel * DT;
		s.gs.ball.pos += ballVel * DT;
		s.Step();
	}
	s.P(player).pos += carVel * DT;
	s.gs.ball.pos += ballVel * DT;
	return s.Step({ player })[player];
}

// Showcase scenarios with believable motion (ball on gravity arcs), mostly for watching in the visualizer.
// The blue car flies up the field toward the orange goal at a steady speed, slowly climbing.
static const Vec DRIBBLE_CAR_VEL(0, 900, 60);
static const Vec DRIBBLE_START(0, -3500, 400);
constexpr float BALL_ON_ROOF = 150;

// Bouncy dribble: each touch pops the ball up so it arcs above the car and drops back onto it
static void TestShowcaseBouncyDribble() {
	Sim s(1);
	s.P(0).pos = DRIBBLE_START;
	s.gs.ball.pos = DRIBBLE_START + Vec(0, 0, BALL_ON_ROOF);
	float chainStart = s.Step({ 0 })[0];
	float total = chainStart;

	const float popZ = 520; // Vertical pop speed relative to the car
	Vec ballVel = DRIBBLE_CAR_VEL + Vec(0, 0, popZ);
	int payouts = 0, touches = 0;
	for (int k = 0; k < 240 && s.P(0).pos.y < 4200; k++) { // Up to 8s
		s.P(0).pos += DRIBBLE_CAR_VEL * DT;
		ballVel.z += CommonValues::GRAVITY_Z * DT;
		s.gs.ball.pos += ballVel * DT;

		bool touch = false;
		float roofZ = s.P(0).pos.z + BALL_ON_ROOF;
		if (s.gs.ball.pos.z <= roofZ && ballVel.z < DRIBBLE_CAR_VEL.z) {
			// Ball came back down onto the car: touch it and pop it up again
			s.gs.ball.pos.z = roofZ;
			ballVel = DRIBBLE_CAR_VEL + Vec(0, 0, popZ);
			touch = true;
			touches++;
		}
		float r = s.Step(touch ? std::vector<int>{ 0 } : std::vector<int>{})[0];
		total += r;
		if (touch) {
			CHECK(r > 0, "bounce %d paid nothing (gap %.2f sep %.0f)", touches, s.rew.GetChain(0).lastGap, s.rew.GetChain(0).lastSeparation);
			payouts += r > 0;
		}
	}
	CHECK(touches >= 3, "only %d bounces", touches);
	CHECK(payouts == touches, "%d of %d bounces paid", payouts, touches);
	CHECK(total > chainStart * 3, "bounces should pay well past the chain start: %f vs %f", total, chainStart);
}

// Glue dribble along the same path: the ball stays on the roof and is touched every step
static void TestShowcaseGlueDribble() {
	Sim s(1);
	s.P(0).pos = DRIBBLE_START;
	s.gs.ball.pos = DRIBBLE_START + Vec(0, 0, BALL_ON_ROOF);
	float chainStart = s.Step({ 0 })[0];
	float after = 0;
	for (int k = 0; k < 240 && s.P(0).pos.y < 4200; k++) {
		s.P(0).pos += DRIBBLE_CAR_VEL * DT;
		s.gs.ball.pos = s.P(0).pos + Vec(0, 0, BALL_ON_ROOF);
		after += s.Step({ 0 })[0];
	}
	CHECK(chainStart > 0, "chain start should pay");
	CHECK(after == 0, "glue dribble paid %f after the chain start", after);
}

static void TestGroundTouchPaysNothing() {
	Sim s(1);
	s.P(0).pos = Vec(0, 0, 17);
	s.gs.ball.pos = Vec(0, 100, 93);
	float r = s.Step({ 0 })[0];
	CHECK(r == 0, "ground touch paid %f", r);
	CHECK(!s.rew.GetChain(0).active, "chain started from the ground");
}

static void TestChainStartPaysHeight() {
	Sim s(1);
	Vec car(0, 0, 800);
	float r = StartChain(s, car);
	float expected = HS * (800 + 950 - 2 * RAMP) / NORM;
	CHECK(Near(r, expected), "got %f expected %f", r, expected);
	CHECK(s.rew.GetChain(0).active, "chain not active after first air touch");

	// Low air touch: height term clamps to 0 but the chain still starts
	Sim s2(1);
	s2.P(0).pos = Vec(0, 0, RAMP + 1);
	s2.gs.ball.pos = Vec(0, 0, 100);
	float r2 = s2.Step({ 0 })[0];
	CHECK(r2 == 0, "clamped height paid %f", r2);
	CHECK(s2.rew.GetChain(0).active, "low air touch should still start a chain");
}

static void TestBouncyTouchPays() {
	Sim s(1);
	Vec car(0, 0, 800);
	StartChain(s, car);
	Vec from = s.gs.ball.pos;

	// Ball flies toward the orange goal (+y) faster than the car: separates, then the car catches it
	Vec carVel(0, 1000, 0), ballVel(0, 1600, 0);
	int steps = 15; // 0.5s free
	float r = Bounce(s, steps, carVel, ballVel);

	float carDist = carVel.Length() * DT * (steps + 1);
	float ballDist = ballVel.Length() * DT * (steps + 1);
	float dir = Direction(Team::BLUE, from, ballVel);
	float expected = DS * (carDist + ballDist) * dir / NORM;
	CHECK(r > 0, "bouncy touch paid nothing");
	CHECK(Near(r, expected), "got %f expected %f (dir %f)", r, expected, dir);
	CHECK(dir > 0.9f, "straight-at-goal direction factor too low: %f", dir);
}

static void TestGlueNeverPays() {
	Sim s(1);
	Vec car(0, -2000, 800);
	StartChain(s, car);

	// Ball glued to the nose: car and ball move together toward the goal, touching every step
	float total = 0;
	for (int k = 0; k < 120; k++) { // 4 seconds
		s.P(0).pos += Vec(0, 1200, 0) * DT;
		s.gs.ball.pos = s.P(0).pos + Vec(0, 0, 150);
		total += s.Step({ 0 })[0];
	}
	CHECK(total == 0, "glue dribble paid %f", total);
	CHECK(s.rew.GetChain(0).active, "glue chain should still be alive (car never landed)");

	// Glue with tiny gaps (contact flickers off for a few steps) also never pays
	float flicker = 0;
	for (int k = 0; k < 120; k++) {
		s.P(0).pos += Vec(0, 1200, 0) * DT;
		s.gs.ball.pos = s.P(0).pos + Vec(0, 0, 150);
		bool touch = (k % 4) == 0; // 3 untouched steps = 0.1s gaps, ball still on the nose
		flicker += s.Step(touch ? std::vector<int>{ 0 } : std::vector<int>{})[0];
	}
	CHECK(flicker == 0, "flickering glue paid %f", flicker);
}

static void TestGapTooShortForfeitsSegment() {
	Sim s(1);
	StartChain(s, Vec(0, 0, 800));

	// Ball pops away hard but the car re-touches after only 0.1s: no pay
	float r1 = Bounce(s, 3, Vec(0, 500, 0), Vec(0, 4000, 0));
	CHECK(r1 == 0, "touch after 0.1s paid %f", r1);

	// A proper bounce after that only pays for its own segment, not the forfeited one
	Vec from = s.gs.ball.pos;
	Vec carVel(0, 1000, 0), ballVel(0, 1600, 0);
	int steps = 12;
	float r2 = Bounce(s, steps, carVel, ballVel);
	float expected = DS * (carVel.Length() + ballVel.Length()) * DT * (steps + 1) * Direction(Team::BLUE, from, ballVel) / NORM;
	CHECK(Near(r2, expected), "got %f expected %f (segment should restart at the short touch)", r2, expected);
}

static void TestNoSeparationNoPay() {
	// Long gap but the ball never leaves the nose (balanced, untouched): not a bounce
	Sim s(1);
	StartChain(s, Vec(0, 0, 800));
	float r = Bounce(s, 30, Vec(0, 1000, 0), Vec(0, 1000, 0)); // ball stays 150uu above the car
	CHECK(r == 0, "touch without separation paid %f", r);

	// Same gap with separation disabled pays
	Sim s2(1, 0.3f, 0.f);
	StartChain(s2, Vec(0, 0, 800));
	float r2 = Bounce(s2, 30, Vec(0, 1000, 0), Vec(0, 1000, 0));
	CHECK(r2 > 0, "minSeparation = 0 should pay a long-gap touch");
}

static void TestDirection() {
	auto run = [](Team team, Vec ballVel) {
		Sim s(2);
		int pi = team == Team::BLUE ? 0 : 1;
		s.P(1 - pi).pos = Vec(3000, 0, 17); // other car parked on the ground, never touches
		StartChain(s, Vec(0, 0, 800), pi);
		return Bounce(s, 15, ballVel * 0.6f, ballVel, pi);
	};
	float toward = run(Team::BLUE, Vec(0, 1500, 0));
	float side = run(Team::BLUE, Vec(1500, 0, 0));
	float away = run(Team::BLUE, Vec(0, -1500, 0));
	CHECK(toward > side && side > away, "blue ordering wrong: toward %f side %f away %f", toward, side, away);
	CHECK(away < 0.05f * toward, "toward own goal should pay ~0: %f vs %f", away, toward);
	CHECK(away >= 0, "reward went negative: %f", away);

	// Orange attacks -y: mirrored
	float oToward = run(Team::ORANGE, Vec(0, -1500, 0));
	float oAway = run(Team::ORANGE, Vec(0, 1500, 0));
	CHECK(Near(oToward, toward), "orange toward %f != blue toward %f", oToward, toward);
	CHECK(Near(oAway, away), "orange away %f != blue away %f", oAway, away);
}

static void TestLandingEndsChain() {
	Sim s(1);
	StartChain(s, Vec(0, 0, 800));
	s.P(0).pos = Vec(0, 0, 17);
	s.Step();
	CHECK(!s.rew.GetChain(0).active, "chain survived landing");

	// Back in the air: next touch is a chain start (height reward), not a distance cash-out
	float r = StartChain(s, Vec(0, 0, 600));
	float expected = HS * (600 + 750 - 2 * RAMP) / NORM;
	CHECK(Near(r, expected), "got %f expected chain-start %f", r, expected);
}

static void TestTakeoverStartsNewChain() {
	Sim s(2);
	s.P(1).pos = Vec(0, 3000, 900);
	StartChain(s, Vec(0, 0, 800), 0);
	CHECK(s.rew.GetChain(0).active, "A's chain not started");

	// Ball flies to B (airborne), B touches it: B gets a chain start, A's chain ends
	for (int k = 0; k < 15; k++) { s.gs.ball.pos += Vec(0, 1500, 0) * DT; s.Step(); }
	s.gs.ball.pos = s.P(1).pos + Vec(0, -150, 0);
	auto r = s.Step({ 1 });
	float expectedB = HS * (900 + s.gs.ball.pos.z - 2 * RAMP) / NORM;
	CHECK(Near(r[1], expectedB), "B got %f expected chain-start %f", r[1], expectedB);
	CHECK(r[0] == 0, "A paid %f on B's touch", r[0]);
	CHECK(!s.rew.GetChain(0).active, "A's chain survived B's touch");
	CHECK(s.rew.GetChain(1).active, "B's chain not started");

	// A touches again later: A starts fresh (height reward), B's chain ends
	for (int k = 0; k < 15; k++) { s.gs.ball.pos += Vec(0, -1500, 0) * DT; s.Step(); }
	s.P(0).pos = s.gs.ball.pos + Vec(0, -150, -100);
	auto r2 = s.Step({ 0 });
	float expectedA = HS * (s.P(0).pos.z + s.gs.ball.pos.z - 2 * RAMP) / NORM;
	CHECK(Near(r2[0], expectedA), "A got %f expected chain-start %f", r2[0], expectedA);
	CHECK(!s.rew.GetChain(1).active, "B's chain survived A's touch");

	// A teammate's touch breaks the chain too
	Sim t(3); // players 0 and 2 are both blue
	t.P(1).pos = Vec(4000, 0, 17);
	t.P(2).pos = Vec(0, 1000, 800);
	StartChain(t, Vec(0, 0, 800), 0);
	t.gs.ball.pos = t.P(2).pos + Vec(0, 0, 150);
	t.Step({ 2 });
	CHECK(!t.rew.GetChain(0).active, "teammate touch should end the chain");
	CHECK(t.rew.GetChain(2).active, "teammate should start its own chain");
}

static void TestSimultaneousTouchRestartsBoth() {
	Sim s(2);
	s.P(1).pos = Vec(0, 300, 800);
	StartChain(s, Vec(0, 0, 800), 0);
	for (int k = 0; k < 15; k++) { s.gs.ball.pos += Vec(0, 1500, 0) * DT; s.P(0).pos += Vec(0, 900, 0) * DT; s.Step(); }
	auto r = s.Step({ 0, 1 });
	float expected0 = HS * (s.P(0).pos.z + s.gs.ball.pos.z - 2 * RAMP) / NORM;
	CHECK(Near(r[0], expected0), "shared touch: A got %f, expected chain-start %f (no distance cash-out)", r[0], expected0);
	CHECK(s.rew.GetChain(0).active && s.rew.GetChain(1).active, "both cars should have new chains");
}

static void TestOrderIndependent() {
	// Same scenario with the players listed in opposite order gives the same per-car rewards
	auto run = [](bool swap) {
		Sim s(2);
		int a = swap ? 1 : 0, b = swap ? 0 : 1;
		s.P(a).team = Team::BLUE; s.P(b).team = Team::ORANGE;
		s.P(b).pos = Vec(0, 2500, 900);
		std::vector<float> out;
		out.push_back(StartChain(s, Vec(0, 0, 800), a));
		out.push_back(Bounce(s, 15, Vec(0, 600, 0), Vec(0, 1400, 0), a));
		s.gs.ball.pos = s.P(b).pos + Vec(0, -150, 0);
		auto r = s.Step({ b });
		out.push_back(r[a]); out.push_back(r[b]);
		return out;
	};
	auto x = run(false), y = run(true);
	for (size_t i = 0; i < x.size(); i++)
		CHECK(Near(x[i], y[i]), "step %zu: %f vs %f", i, x[i], y[i]);
}

static void TestResetClearsChains() {
	Sim s(1);
	StartChain(s, Vec(0, 0, 800));
	s.rew.Reset(s.gs);
	CHECK(!s.rew.GetChain(0).active, "chain survived Reset");
	float r = StartChain(s, Vec(0, 0, 800));
	CHECK(Near(r, HS * (800 + 950 - 2 * RAMP) / NORM), "first touch after reset should be a chain start, got %f", r);
}

static void TestZeroSumWrapper() {
	// PreStep is forwarded through ZeroSumReward, so the wrapped reward still works
	Sim s(2);
	s.P(1).pos = Vec(3000, 0, 17);
	ZeroSumReward zs(new AerialDistanceReward(HS, DS), 0, 1);
	Reward& base = zs;
	base.Reset(s.gs);
	s.P(0).pos = Vec(0, 0, 800);
	s.gs.ball.pos = Vec(0, 0, 950);
	s.P(0).ballTouchedStep = true;
	base.PreStep(s.gs);
	std::vector<float> out;
	base.GetAllRewardsInto(s.gs, false, out);
	float expected = HS * (800 + 950 - 2 * RAMP) / NORM;
	CHECK(Near(out[0], expected), "zero-sum blue got %f expected %f", out[0], expected);
	CHECK(Near(out[1], -expected), "zero-sum orange got %f expected %f", out[1], -expected);
}

int main() {
	if (const char* path = getenv("AERIAL_TEST_RECORD")) {
		g_rec = fopen(path, "w");
		if (!g_rec) { printf("can't open %s\n", path); return 2; }
	}

	struct { const char* name; void (*fn)(); } tests[] = {
		{ "showcase: bouncy air dribble", TestShowcaseBouncyDribble },
		{ "showcase: glue air dribble", TestShowcaseGlueDribble },
		{ "ground touch pays nothing", TestGroundTouchPaysNothing },
		{ "chain start pays height", TestChainStartPaysHeight },
		{ "bouncy touch pays distance", TestBouncyTouchPays },
		{ "glue dribble never pays", TestGlueNeverPays },
		{ "short gap forfeits segment", TestGapTooShortForfeitsSegment },
		{ "no separation, no pay", TestNoSeparationNoPay },
		{ "direction factor", TestDirection },
		{ "landing ends chain", TestLandingEndsChain },
		{ "takeover starts a new chain", TestTakeoverStartsNewChain },
		{ "simultaneous touch restarts both", TestSimultaneousTouchRestartsBoth },
		{ "player order independent", TestOrderIndependent },
		{ "reset clears chains", TestResetClearsChains },
		{ "works under ZeroSumReward", TestZeroSumWrapper },
	};
	for (auto& t : tests) {
		int before = g_fails;
		g_testName = t.name;
		t.fn();
		printf("%s %s\n", g_fails == before ? "PASS" : "FAIL", t.name);
	}
	printf("\n%d/%d checks passed\n", g_checks - g_fails, g_checks);
	if (g_rec) fclose(g_rec);
	return g_fails ? 1 : 0;
}
