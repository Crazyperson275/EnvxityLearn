// Probe: is rs_arena_ball_traj horizon-invariant? traj(N) vs traj(600) sliced.
#include <cstdio>
#include <vector>
#include "../sim/rocketsim/RocketSim.h"
using namespace RocketSim;

int main() {
	RocketSim::Init("collision_meshes", true);
	Arena* arena = Arena::Create(GameMode::SOCCAR);

	BallState start;
	start.pos = { 0, 0, 1500 };
	start.vel = { 400, 600, -300 };
	start.angVel = { 1, -2, 0.5f };

	std::vector<BallState> short120(121), short331(332), cont(601);

	arena->ball->SetState(start);
	arena->StepBallTraj(600, cont.data() + 1);

	arena->ball->SetState(start);
	arena->StepBallTraj(120, short120.data() + 1);
	arena->ball->SetState(start);
	arena->StepBallTraj(331, short331.data() + 1);

	float maxD120 = 0, maxD331 = 0;
	for (int i = 0; i <= 120; i++) {
		float d = cont[i].pos.Dist(short120[i].pos);
		if (d > maxD120) maxD120 = d;
	}
	for (int i = 0; i <= 331; i++) {
		float d = cont[i].pos.Dist(short331[i].pos);
		if (d > maxD331) maxD331 = d;
	}
	printf("traj(120) vs traj(600) sliced: max diff %.6f uu\n", maxD120);
	printf("traj(331) vs traj(600) sliced: max diff %.6f uu\n", maxD331);

	// Also: same rollout twice in a row - deterministic?
	std::vector<BallState> again(601);
	arena->ball->SetState(start);
	arena->StepBallTraj(600, again.data() + 1);
	float maxD2 = 0;
	for (int i = 0; i <= 600; i++) {
		float d = cont[i].pos.Dist(again[i].pos);
		if (d > maxD2) maxD2 = d;
	}
	printf("traj(600) repeated: max diff %.6f uu\n", maxD2);
	delete arena;
	return 0;
}
