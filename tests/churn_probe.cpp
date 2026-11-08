// Measures how many possession labels flip when the estimator changes.
// Builds N seeded random 1v1-ish states (2 cars + ball), runs the REAL
// PossessionReward through Reset/PreStep, and prints one line per state:
//   idx orangeWins minBlue minOrange
// Run it on the pre-change source, save the output, then re-run on the new
// source and diff: every line where orangeWins flipped is a reward-label
// change caused by the estimator edits.
//
// Build (from repo root): tests\build_churn_probe.bat
// Run: out\churn_probe.exe > out\churn_before.txt

#include <cstdio>
#include <random>

#include "../sim/rocketsim/RocketSim.h"
#include "../sim/rewards/CommonRewards.h"

using namespace RocketSim;
using namespace RLGC;

int main() {
	RocketSim::Init("collision_meshes", true);

	std::mt19937 rng(999);
	auto rand = [&](float lo, float hi) { return lo + (hi - lo) * (rng() % 10000) / 10000.f; };

	const int STATES = 1500;
	int orangeWins = 0, bothUnreachable = 0;

	for (int s = 0; s < STATES; s++) {
		Arena* arena = Arena::Create(GameMode::SOCCAR);
		Car* blue = arena->AddCar(Team::BLUE);
		Car* orange = arena->AddCar(Team::ORANGE);

		auto mk = [&](float boost, Vec forward) {
			CarState st;
			st.pos = { rand(-3000, 3000), rand(-3500, 3500), rand(17, 600) };
			st.vel = { rand(-1600, 1600), rand(-1600, 1600), rand(-600, 600) };
			st.rotMat = RotMat::LookAt(forward, { 0, 0, 1 });
			st.boost = boost;
			st.isOnGround = st.pos.z < 20;
			return st;
		};
		float fl1 = 0;
		Vec fwd1 = Vec(rand(-1, 1), rand(-1, 1), 0);
		fl1 = fwd1.Length();
		if (fl1 < 0.1f) fwd1 = { 0, 1, 0 }; else fwd1 = fwd1 * (1.f / fl1);
		Vec fwd2 = Vec(rand(-1, 1), rand(-1, 1), 0);
		fl1 = fwd2.Length();
		if (fl1 < 0.1f) fwd2 = { 0, -1, 0 }; else fwd2 = fwd2 * (1.f / fl1);

		blue->SetState(mk(rand(0, 100), fwd1));
		orange->SetState(mk(rand(0, 100), fwd2));

		BallState ball;
		ball.pos = { rand(-3000, 3000), rand(-3500, 3500), rand(93, 1400) };
		ball.vel = { rand(-1200, 1200), rand(-1200, 1200), rand(-400, 500) };
		arena->ball->SetState(ball);

		GameState gs(arena);
		PossessionReward rew;
		rew.Reset(gs);
		rew.PreStep(gs);

		std::vector<std::pair<std::string, float>> dbg;
		rew.GetDebugInfo(dbg);
		// dbg order: MinTimeToBall Blue, then MinTimeToBall Orange
		float minBlue = dbg[0].second, minOrange = dbg[1].second;
		// minOrange < minBlue means orange wins possession (same compare GetReward uses)
		bool orangeW = minOrange < minBlue;
		printf("%d %d %.3f %.3f\n", s, (int)orangeW, minBlue, minOrange);
		orangeWins += orangeW;
		bothUnreachable += (minBlue >= 9998.f && minOrange >= 9998.f);
		delete arena;
	}

	printf("summary: orange wins %d/%d, both-unreachable %d/%d\n",
		orangeWins, STATES, bothUnreachable, STATES);
	return 0;
}
