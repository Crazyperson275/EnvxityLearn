
// ---------------------------------------------------------------------------
// Suite R: the production PossessionReward must report exactly what the shared scan
// computes (it is the same code path; this guards the wiring)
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
		RLGC::PossessionReward rew; rew.Reset(gs); rew.PreStep(gs);
		std::vector<std::pair<std::string, float>> dbg; rew.GetDebugInfo(dbg);
		float minBlue = dbg[0].second, minOrange = dbg[1].second;

		BallPredTracker tracker(arena, 600);
		TrackerPred tp{ &tracker, TICKS };
		float t[2];
		for (int c = 0; c < 2; c++) {
			tp.Reset();
			const auto& pl = gs.players[c];
			t[c] = V1::scan(ToEst<V1>(pl.pos, pl.vel, pl.rotMat.forward, pl.boost, !pl.isOnGround, pl.HasFlipOrJump()), tp, TICKS, 11, 9999.f);
		}
		// Production order: orange uncapped, then blue capped at orange's time
		float tBlueCapped;
		{
			tp.Reset();
			const auto& pl = gs.players[0];
			tBlueCapped = V1::scan(ToEst<V1>(pl.pos, pl.vel, pl.rotMat.forward, pl.boost, !pl.isOnGround, pl.HasFlipOrJump()), tp, TICKS, 11, t[1]);
		}
		// Exact production semantics: orange uncapped, blue capped at orange's time, and a
		// capped time that does not beat the cap reads as "unreachable" (9999)
		float refOrange = t[1];
		float refBlue = tBlueCapped < t[1] ? tBlueCapped : 9999.f;
		n++;
		bool mis = std::abs(refOrange - minOrange) > 1e-4f || std::abs(refBlue - minBlue) > 1e-4f;
		if (mis) { bad++; printf("   mismatch: ref blue %.4f orange %.4f | reward blue %.4f orange %.4f\n", refBlue, refOrange, minBlue, minOrange); }
		// Informational: the capped sweep missing a touch the uncapped sweep finds (the scan's
		// refinement can land before the previous sample, which the cap-break skips)
		if (t[0] < t[1] - 1e-4f && std::abs(t[0] - tBlueCapped) > 1e-4f) capQuirk++;
		delete arena;
	}
	printf("\n== R: production PossessionReward vs shared scan: %d/%d states identical ==\n", n - bad, n);
	printf("   (informational: the capped sweep missed a touch the uncapped sweep finds in %d states)\n", capQuirk);
}
