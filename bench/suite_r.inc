
// ---------------------------------------------------------------------------
// Suite R: the production PossessionReward must decide possession exactly as the shared
// scan does (it is the same code path; this guards the wiring). The teams take turns
// sweeping first, so each state is computed twice. A tie gives neither team possession
// ---------------------------------------------------------------------------
static void SuiteR() {
	static const int TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
	int bad = 0, n = 0, capQuirk = 0;
	for (int i = 0; i < 80; i++) {
		Vec ballPos(Rand(-2800, 2800), Rand(-3800, 3800), Rand(93, 1500)), ballVel(Rand(-1400, 1400), Rand(-1400, 1400), Rand(-500, 500));
		Vec pos[2], vel[2], fwd[2]; float boost[2]; bool air[2];
		for (int c = 0; c < 2; c++) {
			float yaw = Rand(0, 2 * PI_F); fwd[c] = Vec(std::sin(yaw), std::cos(yaw), 0);
			air[c] = Rand(0, 1) < 0.35f;
			pos[c] = Vec(Rand(-2800, 2800), Rand(-3800, 3800), air[c] ? Rand(100, 600) : 17.f);
			vel[c] = Vec(Rand(-1200, 1200), Rand(-1200, 1200), air[c] ? Rand(-500, 200) : 0.f);
			boost[c] = Rand(0, 100);
		}
		if (pos[0].Dist(ballPos) < 200 || pos[1].Dist(ballPos) < 200) continue;
		Arena* arena = Arena::Create(GameMode::SOCCAR);
		Car* cars[2] = { arena->AddCar(Team::BLUE), arena->AddCar(Team::ORANGE) };
		for (int c = 0; c < 2; c++) {
			CarState st; st.pos = pos[c]; st.rotMat = RotMat::LookAt(fwd[c], { 0, 0, 1 }); st.vel = vel[c]; st.boost = boost[c]; st.isOnGround = !air[c];
			cars[c]->SetState(st);
		}
		BallState bs; bs.pos = ballPos; bs.vel = ballVel; arena->ball->SetState(bs);
		RLGC::GameState gs(arena);
		RLGC::PossessionReward rew; rew.Reset(gs);
		float minBlue[2], minOrange[2]; // [0] = orange swept first, [1] = blue
		for (int pass = 0; pass < 2; pass++) {
			rew.PreStep(gs);
			std::vector<std::pair<std::string, float>> dbg; rew.GetDebugInfo(dbg);
			minBlue[pass] = dbg[0].second; minOrange[pass] = dbg[1].second;
		}

		BallPredTracker tracker(arena, 600);
		TrackerPred tp{ &tracker, TICKS };
		float t[2];
		for (int c = 0; c < 2; c++) {
			tp.Reset();
			const auto& pl = gs.players[c];
			t[c] = V1::scan(ToEst<V1>(pl.pos, pl.vel, pl.rotMat.forward, pl.boost, !pl.isOnGround, pl.HasFlipOrJump()), tp, TICKS, 11, 9999.f);
		}
		n++;
		bool mis = false, quirk = false;
		for (int pass = 0; pass < 2; pass++) {
			const int first = pass == 0 ? 1 : 0, second = 1 - first; // 0 = blue, 1 = orange
			tp.Reset();
			const auto& pl = gs.players[second];
			float capped = V1::scan(ToEst<V1>(pl.pos, pl.vel, pl.rotMat.forward, pl.boost, !pl.isOnGround, pl.HasFlipOrJump()), tp, TICKS, 11,
				std::nextafter(t[first], 10000.f));
			float got[2] = { minBlue[pass], minOrange[pass] };
			bool secondWins = capped < t[first], tie = capped == t[first];
			// The first team's minimum is exact. The second's is exact on a tie, an upper bound
			// on its arrival (still below the first's) when it wins, and 9999 when it loses
			bool ok = std::abs(got[first] - t[first]) <= 1e-4f
				&& (got[second] < got[first]) == secondWins
				&& (got[first] < got[second]) == (!secondWins && !tie && t[first] < 9999.f);
			if (secondWins)
				ok = ok && got[second] >= capped - 1e-4f;
			if (!ok) {
				mis = true;
				printf("   mismatch (%s first): ref blue %.4f orange %.4f capped %.4f | reward blue %.4f orange %.4f\n",
					first ? "orange" : "blue", t[0], t[1], capped, got[0], got[1]);
			}
			// Informational: the capped sweep missing a touch the uncapped sweep finds (the scan's
			// refinement can land before the previous sample, which the cap-break skips)
			if (t[second] <= t[first] && std::abs(t[second] - capped) > 1e-4f) quirk = true;
		}
		if (mis) bad++;
		if (quirk) capQuirk++;
		delete arena;
	}
	printf("\n== R: production PossessionReward vs shared scan: %d/%d states identical ==\n", n - bad, n);
	printf("   (informational: the capped sweep missed a touch the uncapped sweep finds in %d states)\n", capQuirk);
}
