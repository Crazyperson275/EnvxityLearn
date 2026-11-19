// ---------------------------------------------------------------------------
// Suite X: aerial truth. Replaces H as the aerial benchmark (see docs/aerial_timetopos_plan.md)
//
// Truth = earliest arrival (car center within REACH of the target) over a family of
// strong aerial policies in real RocketSim:
//   ground: steer at the target, boost once facing, jump after a searched delay tj
//   jump:   hold the full 24 ticks, release 1 tick, optional double jump (dj) with
//           neutral sticks (stick input past the dodge deadzone would make it a dodge)
//   air:    arrival-time targeted aerial for a searched arrival time T: required accel
//           a = 2*(d - v*tgo + 1/2*650*tgo^2*z)/tgo^2, nose driven to a-hat by a 3-axis PD
//           controller, boost while aligned and a warrants it
// State setup avoids the SetState artifacts that broke H: flipTime = 10 (no 0.3s pitch
// lock) and airborne spawns get a real jump state, so double jump availability matches
// the estimator's canDoubleJump.
// Truth is cached in out/ttp_cache_X_<seed>.bin (delete after changing the harness)
// ---------------------------------------------------------------------------
#include <thread>
#include <atomic>
#include <mutex>

static constexpr int X_CACHE_VERSION = 8;

struct XScn {
	Vec pos, vel, fwd, target;
	float boost = 0;
	bool airborne = false;
	bool dj = true;     // double jump (or first air jump) available
	int cat = 0;        // 0 grounded facing, 1 grounded off-facing, 2 airborne, 3 airborne + low target
};

struct XPol {
	float tj = 0;       // earliest jump time (s)
	bool dj = true;     // take the second jump
	float T = 1;        // targeted arrival time (s)
	bool face = true;   // wait until facing the target before jumping (else air-turn)
	bool gboost = true; // boost on the ground once facing
	float gthr = 1;     // ground throttle before the jump (-1 brakes a car that is too fast)
	float athr = 300;   // air: boost while aligned and the required accel exceeds this
	bool land = false;  // airborne spawn: land wheels-down first, then drive/jump from the ground
	bool tcoast = false; // coast (no throttle/boost) while turning at speed: tighter arc, saves boost
};

static constexpr float X_HORIZON = 6.f;

// One rollout; returns arrival time or -1 (stops early once past stopAt)
static float XRollout(Arena* arena, Car* car, const XScn& sc, const XPol& p, float stopAt, bool trace = false) {
	CarState st;
	st.pos = sc.pos;
	st.rotMat = RotMat::LookAt(sc.fwd, Vec(0, 0, 1));
	st.vel = sc.vel;
	st.angVel = Vec(0, 0, 0);
	st.boost = sc.boost;
	st.isOnGround = !sc.airborne;
	st.flipTime = 10;   // no artificial pitch lock (see plan doc)
	if (sc.airborne) {
		st.hasJumped = true;
		st.isJumping = false;
		st.jumpTime = 1;
		st.airTime = 0.3f;
		st.airTimeSinceJump = sc.dj ? 0.f : 2.f;
		st.hasDoubleJumped = !sc.dj;
	}
	st.lastControls = CarControls();
	car->SetState(st);
	car->controls = CarControls();

	const int maxTicks = (int)(RS_MIN(stopAt, X_HORIZON) * 120) + 1;
	float prevL3 = sc.target.Dist(sc.pos);
	if (prevL3 <= REACH) return 0;

	int jumpTick = -1;        // tick the current ground jump started
	bool djDone = !p.dj;
	bool airStart = sc.airborne;
	int airDjTick = -1;       // airborne spawn: tick to fire the second jump
	if (airStart && p.dj && sc.dj && !p.land) airDjTick = 1; // fire right away if wanted (release on tick 0)
	float landT = 0;          // ground phase clock start (landing time for airborne spawns)

	for (int tick = 0; tick < maxTicks; tick++) {
		if (tick % 360 == 0) KillPads(arena); // pads re-arm after their normal cooldown otherwise
		CarState s = car->GetState();
		Vec toT = sc.target - s.pos;
		float l3 = toT.Length();
		if (tick > 0 && l3 <= REACH) {
			float frac = (prevL3 - REACH) / RS_MAX(prevL3 - l3, 1e-3f);
			return (tick - 1 + RS_CLAMP(frac, 0.f, 1.f)) * TICK;
		}
		prevL3 = l3;
		float t = tick * TICK;

		const Vec& F = s.rotMat.forward; const Vec& R = s.rotMat.right; const Vec& U = s.rotMat.up;
		CarControls c;
		c.throttle = 1;

		bool inJump = jumpTick >= 0 && tick - jumpTick < 26;
		if (s.isOnGround && !inJump) {
			// Ground phase: drive at the target's floor projection
			if (airStart) { airStart = false; djDone = !p.dj; landT = t; }
			jumpTick = -1;
			Vec fd(toT.x, toT.y, 0);
			float fl = fd.Length() + 1e-3f;
			fd = fd * (1.f / fl);
			float ly = fd.Dot(F), lx = fd.Dot(R);
			float yawErr = std::atan2(lx, ly);
			c.steer = std::clamp(3.f * yawErr, -1.f, 1.f);
			float fwdSpeed = s.vel.Dot(F);
			// Moving backwards while facing: brake (throttle along the nose already does)
			c.boost = p.gboost && std::abs(yawErr) < 0.3f && s.boost > 0;
			if (p.gthr < 1) { c.throttle = (p.gthr < 0 && fwdSpeed < 50) ? 0.f : p.gthr; c.boost = false; }
			if (std::abs(yawErr) > 1.2f && fwdSpeed > 600) c.throttle = 0.3f; // tighten the turn
			if (p.tcoast && std::abs(yawErr) > 0.2f && fwdSpeed > 600) { c.throttle = 0; c.boost = false; }
			if (t - landT >= p.tj && (!p.face || std::abs(yawErr) < 0.2f)) {
				jumpTick = tick;
				c.jump = true;
				djDone = !p.dj;
			}
		} else {
			// Jump sequencing
			if (jumpTick >= 0) {
				int jt = tick - jumpTick;
				if (jt < 24) c.jump = true;
				else if (jt == 24) c.jump = false;
				else if (jt == 25 && !djDone) { c.jump = true; djDone = true; }
			} else if (airDjTick >= 0 && tick == airDjTick) {
				c.jump = true; airDjTick = -1;
			}

			if (p.land && airStart) {
				// Land wheels-down with the nose flat toward the target, no boost
				Vec fd(toT.x, toT.y, 0);
				fd = fd * (1.f / (fd.Length() + 1e-3f));
				float ly = fd.Dot(F), lx = fd.Dot(R), lz = fd.Dot(U);
				float wP = -s.angVel.Dot(R), wY = s.angVel.Dot(U), wR = -s.angVel.Dot(F);
				c.pitch = std::clamp(5.f * std::atan2(lz, ly) - 0.9f * wP, -1.f, 1.f);
				c.yaw = std::clamp(4.f * std::atan2(lx, ly) - 0.9f * wY, -1.f, 1.f);
				c.roll = std::clamp(3.f * std::atan2(R.z, U.z) - 0.4f * wR, -1.f, 1.f);
				car->controls = c;
				arena->Step();
				continue;
			}
			// Arrival-time targeted aerial
			// Past the planned arrival, keep a realistic time to go (pointing straight at
			// the target with tgo -> 0 ignores the current velocity and overshoots)
			float tgo = RS_MAX(p.T - t, 0.1f + l3 / 2300.f);
			Vec delta = toT - s.vel * tgo + Vec(0, 0, 325.f * tgo * tgo);
			float dl = delta.Length();
			float aReq = 2.f * dl / (tgo * tgo);
			Vec dir = dl > 1.f ? delta * (1.f / dl) : toT * (1.f / (l3 + 1e-3f));

			float ly = dir.Dot(F), lx = dir.Dot(R), lz = dir.Dot(U);
			float pitchErr = std::atan2(lz, ly);
			float yawErr = std::atan2(lx, ly);
			float wP = -s.angVel.Dot(R), wY = s.angVel.Dot(U), wR = -s.angVel.Dot(F);
			c.pitch = std::clamp(5.f * pitchErr - 0.9f * wP, -1.f, 1.f);
			c.yaw = std::clamp(4.f * yawErr - 0.9f * wY, -1.f, 1.f);
			c.roll = std::clamp(3.f * std::atan2(R.z, U.z) - 0.4f * wR, -1.f, 1.f); // upright, also from upside down
			c.boost = s.boost > 0 && ly > 0.92f && aReq > p.athr;
			if (c.jump && !(jumpTick >= 0 && tick - jumpTick < 24)) { c.pitch = c.yaw = c.roll = 0; } // second jump: neutral sticks
		}
		car->controls = c;
		arena->Step();
		if (trace && tick % 12 == 0) {
			CarState ps = car->GetState();
			printf("    t=%5.3f pos=(%6.0f,%6.0f,%6.0f) vel=(%5.0f,%5.0f,%5.0f) fwdz=%5.2f l3=%6.0f boost=%4.0f gnd=%d dj=%d\n", t, ps.pos.x, ps.pos.y, ps.pos.z, ps.vel.x, ps.vel.y, ps.vel.z, ps.rotMat.forward.z, l3, ps.boost, ps.isOnGround, ps.hasDoubleJumped);
		}
	}
	return -1;
}

// Best arrival over the policy family, -1 if none reached within the horizon
static float XTruth(const XScn& sc, XPol* bestPol = nullptr) {
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState bs; bs.pos = { 0, -20000, 2000 };
	arena->ball->SetState(bs);
	KillPads(arena);
	Car* car = arena->AddCar(Team::BLUE);

	float best = 1e9f;
	float l3 = sc.target.Dist(sc.pos);
	float tLo = RS_MAX(0.15f, (l3 - REACH) / 2300.f);

	struct GV { float tj; bool face, gboost; float gthr = 1; bool land = false; bool tcoast = false; };
	std::vector<GV> gvs;
	if (sc.airborne) {
		gvs = { { 0.f, true, true } };
		for (float tj : { 0.f, 0.25f, 0.6f, 1.f }) { gvs.push_back({ tj, true, true, 1.f, true }); gvs.push_back({ tj, true, false, 1.f, true }); }
		gvs.push_back({ 99.f, true, true, 1.f, true }); // land and just drive
	}
	else {
		for (float tj : { 0.f, 0.15f, 0.3f, 0.5f, 0.75f, 1.f, 1.3f, 1.7f, 2.2f, 2.8f, 3.5f }) gvs.push_back({ tj, true, true });
		for (float tj : { 0.f, 0.3f, 0.75f }) gvs.push_back({ tj, true, false });
		for (float tj : { 0.f, 0.2f, 0.4f }) { gvs.push_back({ tj, false, true }); gvs.push_back({ tj, false, false }); }
		// Too fast for a nearby high target (now, or after turning): brake or coast first, then jump
		for (float tj : { 0.15f, 0.3f, 0.5f, 0.75f, 1.1f, 1.5f }) { gvs.push_back({ tj, true, false, -1.f }); gvs.push_back({ tj, true, false, 0.f }); }
		// Coast through the turn, then boost or save it
		if (sc.cat == 1 || sc.vel.Length() > 600)
			for (float tj : { 0.f, 0.4f, 0.8f, 1.3f, 2.f }) { gvs.push_back({ tj, true, true, 1.f, false, true }); gvs.push_back({ tj, true, false, 1.f, false, true }); }
	}
	std::vector<bool> djs;
	if (sc.dj) djs = { true, false }; else djs = { false };

	for (const GV& gv : gvs) {
		float tj = gv.tj;
		if (tj >= best) continue;
		const bool land = gv.land;
		for (bool dj : djs) for (float athr : { 300.f, 0.f }) {
			float bestT = -1, bestHere = 1e9f;
			// Coarse scan over the targeted arrival time
			for (float T = tLo; T <= X_HORIZON + 0.01f; T += 0.12f) {
				if (T > best + 0.5f) break;
				float a = XRollout(arena, car, sc, { tj, dj, T, gv.face, gv.gboost, gv.gthr, athr, land, gv.tcoast }, RS_MIN(best, X_HORIZON));
				if (a >= 0 && a < bestHere) { bestHere = a; bestT = T; }
				if (a >= 0 && a < best && bestPol) *bestPol = { tj, dj, T, gv.face, gv.gboost, gv.gthr, athr, land, gv.tcoast };
				if (a >= 0) best = RS_MIN(best, a);
			}
			// Refine around the best T
			if (bestT > 0) {
				for (float dT : { -0.09f, -0.06f, -0.03f, 0.03f, 0.06f }) {
					float T = bestT + dT;
					if (T < 0.05f) continue;
					float a = XRollout(arena, car, sc, { tj, dj, T, gv.face, gv.gboost, gv.gthr, athr, land, gv.tcoast }, RS_MIN(best, X_HORIZON));
					if (a >= 0 && a < best && bestPol) *bestPol = { tj, dj, T, gv.face, gv.gboost, gv.gthr, athr, land, gv.tcoast };
					if (a >= 0) best = RS_MIN(best, a);
				}
			}
		}
	}
	delete arena;
	return best < 1e8f ? best : -1.f;
}

static bool MakeXScn(XScn& sc, int cat) {
	float hdg = Rand(0, 2 * PI_F);
	Vec dir(std::sin(hdg), std::cos(hdg), 0);
	float dist = Rand(300, 4500);
	if (cat >= 2) dist = Rand(200, 3500);
	float carZ = cat >= 2 ? Rand(100, 900) : RLConst::CAR_SPAWN_REST_Z;
	Vec pos(Rand(-2800, 2800), Rand(-3800, 3800), carZ);
	Vec tgt = pos + dir * dist;
	tgt.z = cat == 3 ? 93.f : Rand(250, 1700); // cat 3: ball resting on the floor
	if (std::abs(tgt.x) > 3000 || std::abs(tgt.y) > 4000) return false;
	sc.pos = pos; sc.target = tgt; sc.cat = cat;
	float sgn = (rng() & 1) ? 1.f : -1.f;
	static const float B[] = { 0, 12, 30, 50, 75, 100 };
	sc.boost = B[rng() % 6];
	if (cat < 2) {
		float yaw = cat == 0 ? Rand(-8, 8) : sgn * Rand(45, 180);
		float fa = hdg + yaw * PI_F / 180.f;
		sc.fwd = Vec(std::sin(fa), std::cos(fa), 0);
		static const float V[] = { -500, 0, 0, 500, 1000, 1400, 1800, 2200 };
		sc.vel = sc.fwd * V[rng() % 8];
		sc.airborne = false;
		sc.dj = true;
	} else {
		// Airborne: velocity heading and nose yaw within 90 deg of the target, random pitch
		float vh = hdg + sgn * Rand(0, 90) * PI_F / 180.f;
		float sp = Rand(0, 1900);
		sc.vel = Vec(std::sin(vh) * sp, std::cos(vh) * sp, Rand(-600, 600));
		float ny = hdg + ((rng() & 1) ? 1.f : -1.f) * Rand(0, 90) * PI_F / 180.f;
		float np = Rand(-60, 60) * PI_F / 180.f;
		sc.fwd = Vec(std::sin(ny) * std::cos(np), std::cos(ny) * std::cos(np), std::sin(np));
		sc.airborne = true;
		sc.dj = (rng() % 3) != 0;
	}
	return true;
}

static std::vector<std::pair<XScn, float>> BuildX(int nPerCat) {
	char path[256];
	snprintf(path, sizeof(path), "out/ttp_cache_X_%u_%d_v%d.bin", g_seed, nPerCat, X_CACHE_VERSION);
	rng.seed(g_seed * 31 + 7);
	std::vector<XScn> scns;
	for (int cat = 0; cat < 4; cat++) {
		int got = 0;
		while (got < nPerCat) { XScn sc; if (MakeXScn(sc, cat)) { scns.push_back(sc); got++; } }
	}
	std::vector<float> truth(scns.size(), -2.f);
	if (FILE* f = fopen(path, "rb")) {
		size_t n = 0;
		if (fread(&n, sizeof(n), 1, f) == 1 && n == truth.size() && fread(truth.data(), sizeof(float), n, f) == n) {
			fclose(f);
			printf("  (truth loaded from %s)\n", path);
			goto done;
		}
		fclose(f);
	}
	{
		auto t0 = Clock::now();
		std::atomic<int> next{ 0 }, finished{ 0 };
		int nth = (int)std::max(1u, std::thread::hardware_concurrency());
		std::vector<std::thread> th;
		for (int k = 0; k < nth; k++) th.emplace_back([&] {
			for (int i; (i = next++) < (int)scns.size();) {
				truth[i] = XTruth(scns[i]);
				if (scns[i].cat == 3) {
					// Also suite A's land-then-drive policies (ballistic fall, richer ground driving)
					Scn a; a.pos = scns[i].pos; a.vel = scns[i].vel; a.fwd = scns[i].fwd; a.target = scns[i].target;
					a.boost = scns[i].boost; a.airborne = true; a.aerial = false;
					float ta = BestTruth(a, X_HORIZON);
					if (ta >= 0 && (truth[i] < 0 || ta < truth[i])) truth[i] = ta;
				}
				finished++;
			}
		});
		for (auto& x : th) x.join();
		printf("  (truth computed in %.1fs on %d threads, cached to %s)\n", std::chrono::duration<double>(Clock::now() - t0).count(), nth, path);
		if (FILE* f = fopen(path, "wb")) { size_t n = truth.size(); fwrite(&n, sizeof(n), 1, f); fwrite(truth.data(), sizeof(float), n, f); fclose(f); }
	}
done:
	std::vector<std::pair<XScn, float>> out;
	for (size_t i = 0; i < scns.size(); i++) out.push_back({ scns[i], truth[i] });
	return out;
}

template <class E>
static typename E::Car XCar(const XScn& sc) {
	return ToEst<E>(sc.pos, sc.vel, sc.fwd, sc.boost, sc.airborne, sc.dj);
}

template <class E>
static void RunX(const std::vector<std::pair<XScn, float>>& cases, int cat, Stats& st, double& nsUncapped, double& nsCapped) {
	std::vector<int> idx;
	for (size_t i = 0; i < cases.size(); i++) if (cat < 0 || cases[i].first.cat == cat) idx.push_back((int)i);
	std::vector<typename E::Car> cars;
	for (int i : idx) cars.push_back(XCar<E>(cases[i].first));
	for (size_t k = 0; k < idx.size(); k++)
		st.Add(E::pos3D(cars[k], cases[idx[k]].first.target, REACH, FLT_MAX), cases[idx[k]].second);
	volatile float sink = 0;
	double b0 = 1e18, b1 = 1e18;
	for (int r = 0; r < 30; r++) {
		auto t0 = Clock::now();
		for (size_t k = 0; k < idx.size(); k++) sink = E::pos3D(cars[k], cases[idx[k]].first.target, REACH, FLT_MAX);
		auto t1 = Clock::now();
		// Capped like a TimeToBall sample: maxTime just past the true arrival (or the 5s scan end)
		for (size_t k = 0; k < idx.size(); k++) {
			float tr = cases[idx[k]].second;
			sink = E::pos3D(cars[k], cases[idx[k]].first.target, REACH, tr >= 0 ? tr + 0.1f : 5.f);
		}
		auto t2 = Clock::now();
		b0 = std::min(b0, std::chrono::duration<double, std::nano>(t1 - t0).count() / idx.size());
		b1 = std::min(b1, std::chrono::duration<double, std::nano>(t2 - t1).count() / idx.size());
	}
	nsUncapped = b0; nsCapped = b1;
}

static void SuiteX() {
	int n = getenv("TTP_XN") ? atoi(getenv("TTP_XN")) : 120;
	auto cases = BuildX(n);
	int reached = 0; for (auto& c : cases) reached += c.second >= 0;
	printf("\n== X: aerial truth (%zu scenarios, %d reachable within %.0fs) ==\n", cases.size(), reached, X_HORIZON);
	const char* catName[] = { "grounded, facing", "grounded, off-facing", "airborne", "airborne, low target (z 93)", "ALL" };
	for (int cat : { 0, 1, 2, 3, -1 }) {
		printf("  -- %s --\n", catName[cat < 0 ? 4 : cat]);
		printf("  %-4s %5s %8s %8s %8s %8s %8s %6s %6s %10s %10s\n", "ver", "n", "mean|e|", "signed", "p50", "p95", "max", "miss", "over", "ns/call", "ns/capped");
		Stats s0, sp, s1; double u0, c0, up, cp, u1, c1;
		RunX<V0>(cases, cat, s0, u0, c0);
		RunX<VP>(cases, cat, sp, up, cp);
		RunX<V1>(cases, cat, s1, u1, c1);
		auto pr = [](const char* nm, const Stats& s, double u, double c) {
			printf("  %-4s %5d %8.4f %+8.4f %8.4f %8.4f %8.4f %6d %6d %10.0f %10.0f\n", nm, (int)s.errs.size(), s.Mean(), s.SMean(),
				s.P(0.5f), s.P(0.95f), s.P(1.0f), s.miss, s.over, u, c);
		};
		pr("v0", s0, u0, c0);
		pr("pre", sp, up, cp);
		pr("v1", s1, u1, c1);
#ifdef TTP_COUNT
		{
			RLGC::g_gapEvals = RLGC::g_starts = 0;
			int n = 0;
			for (auto& [sc, tr] : cases) if (cat < 0 || sc.cat == cat) { V1::pos3D(XCar<V1>(sc), sc.target, REACH, FLT_MAX); n++; }
			long long g1 = RLGC::g_gapEvals, st1 = RLGC::g_starts;
			RLGC::g_gapEvals = RLGC::g_starts = 0;
			for (auto& [sc, tr] : cases) if (cat < 0 || sc.cat == cat) V1::pos3D(XCar<V1>(sc), sc.target, REACH, tr >= 0 ? tr + 0.1f : 5.f);
			printf("  v1 per call: uncapped %.1f gap evals / %.1f full searches; capped %.1f / %.1f\n", (double)g1 / n, (double)st1 / n,
				(double)RLGC::g_gapEvals / n, (double)RLGC::g_starts / n);
		}
#endif
	}
	if (getenv("TTP_DUMP")) {
		for (auto& [sc, tr] : cases) {
			Vec d = sc.target - sc.pos;
			float yawA = std::acos(std::clamp(sc.fwd.To2D().Normalized().Dot(d.To2D().Normalized()), -1.f, 1.f)) * 180.f / PI_F;
			float est = V1::pos3D(XCar<V1>(sc), sc.target, REACH, FLT_MAX);
			printf("   c%d dist %5.0f carz %4.0f tz %5.0f yaw %4.0f nz %5.2f vN %6.0f vT %6.0f vz %5.0f boost %3.0f dj %d  truth %6.3f  v1 %8.3f  err %+7.3f\n",
				sc.cat, d.Length2D(), sc.pos.z, sc.target.z, yawA, sc.fwd.z, sc.vel.Dot(sc.fwd), d.To2D().Normalized().Dot(sc.vel), sc.vel.z, sc.boost, sc.dj,
				tr, est, (tr >= 0 && est < 9998) ? est - tr : 0.f);
		}
	}
}

// Probe J: jump profile (car away from the ball's default spawn at the center). Car at rest, jump held 24 ticks, release, optional double jump at
// tick 25, neutral sticks. Prints J(s) = z - z0 + 325 s^2 (height beyond ballistic) and
// Jv(s) = vz + 650 s every 2 ticks, plus when the wheels leave the ground
static void ProbeJump() {
	for (int dj = 0; dj < 2; dj++) {
		Arena* arena = Arena::Create(GameMode::SOCCAR);
		Car* car = arena->AddCar(Team::BLUE);
		CarState st; st.pos = { 0, -3000, 17 }; st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 }); st.flipTime = 10;
		float jv0 = getenv("TTP_JV") ? (float)atof(getenv("TTP_JV")) : 0.f;
		st.vel = { 0, jv0, 0 };
		car->SetState(st);
		int settle = getenv("TTP_NOSETTLE") ? 0 : 30;
		for (int k = 0; k < settle; k++) arena->Step(); // settle on the suspension
		float z0 = car->GetState().pos.z;
		printf("dj=%d z0=%.2f\n", dj, z0);
		int left = -1;
		for (int tick = 0; tick <= 48; tick++) {
			CarState s = car->GetState();
			float sec = tick / 120.f;
			if (left < 0 && !s.isOnGround) left = tick;
			if (tick % 2 == 0) printf("  s=%.4f J=%7.2f Jv=%7.2f gnd=%d\n", sec, s.pos.z - z0 + 325.f * sec * sec, s.vel.z + 650.f * sec, s.isOnGround);
			CarControls c; c.jump = tick < 24 || (dj && tick == 25);
			c.throttle = getenv("TTP_JT") ? (float)atof(getenv("TTP_JT")) : 0.f;
			car->controls = c;
			arena->Step();
		}
		printf("  wheels left ground at tick %d\n", left);
		delete arena;
	}
}

// Probe Q: air rotation time. Car floating with zero angular velocity, PD controller of
// the X harness turning the nose onto a direction `ang` away (pitch, yaw, or both);
// time until the nose is within 23 deg (boost alignment, dot > 0.92) and within 0.1 rad
static void ProbeRotate() {
	for (int mode = 0; mode < 3; mode++) {
		for (float deg : { 15.f, 30.f, 45.f, 60.f, 90.f, 120.f, 150.f, 175.f }) {
			Arena* arena = Arena::Create(GameMode::SOCCAR);
			Car* car = arena->AddCar(Team::BLUE);
			CarState st; st.pos = { 0, 0, 1000 }; st.rotMat = RotMat::LookAt({ 0, 1, 0 }, { 0, 0, 1 }); st.isOnGround = false; st.flipTime = 10;
			st.hasJumped = true; st.hasDoubleJumped = true;
			car->SetState(st);
			float a = deg * PI_F / 180.f;
			Vec dir;
			if (mode == 0) dir = Vec(0, std::cos(a), std::sin(a));        // pitch up
			else if (mode == 1) dir = Vec(-std::sin(a), std::cos(a), 0);  // yaw right (right = -x)
			else dir = Vec(-std::sin(a) * 0.7071f, std::cos(a), std::sin(a) * 0.7071f);
			float t92 = -1, t10 = -1;
			for (int tick = 0; tick < 360; tick++) {
				CarState s = car->GetState();
				const Vec& F = s.rotMat.forward; const Vec& R = s.rotMat.right; const Vec& U = s.rotMat.up;
				float ly = dir.Dot(F), lx = dir.Dot(R), lz = dir.Dot(U);
				if (t92 < 0 && ly > 0.92f) t92 = tick / 120.f;
				if (t10 < 0 && ly > std::cos(0.1f)) { t10 = tick / 120.f; break; }
				float pitchErr = std::atan2(lz, ly), yawErr = std::atan2(lx, ly);
				float wP = -s.angVel.Dot(R), wY = s.angVel.Dot(U), wR = -s.angVel.Dot(F);
				CarControls c;
				c.pitch = std::clamp(5.f * pitchErr - 0.9f * wP, -1.f, 1.f);
				c.yaw = std::clamp(4.f * yawErr - 0.9f * wY, -1.f, 1.f);
				c.roll = std::clamp(3.f * R.z - 0.4f * wR, -1.f, 1.f);
				car->controls = c;
				arena->Step();
			}
			printf("mode %d (%s) ang %5.0f: dot>0.92 at %.3fs, within 0.1rad at %.3fs\n", mode, mode == 0 ? "pitch" : mode == 1 ? "yaw" : "both", deg, t92, t10);
			delete arena;
		}
	}
}

// Trace one X scenario's best policy (index via TTP_XI)
static void SuiteXTrace() {
	int n = getenv("TTP_XN") ? atoi(getenv("TTP_XN")) : 120;
	auto cases = BuildX(n);
	int i = getenv("TTP_XI") ? atoi(getenv("TTP_XI")) : 0;
	const XScn& sc = cases[i].first;
	printf("case %d truth %.3f est %.3f\n", i, cases[i].second, V1::pos3D(XCar<V1>(sc), sc.target, REACH, FLT_MAX));
	float T = getenv("TTP_XT") ? (float)atof(getenv("TTP_XT")) : 1.5f;
	float tj = getenv("TTP_XJ") ? (float)atof(getenv("TTP_XJ")) : 0.f;
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	BallState bs; bs.pos = { 0, -20000, 2000 };
	arena->ball->SetState(bs);
	KillPads(arena);
	Car* car = arena->AddCar(Team::BLUE);
	{
		XPol bp; float bt = XTruth(sc, &bp);
		printf("best %.3f: tj %.2f dj %d T %.2f face %d gboost %d gthr %.0f athr %.0f\n", bt, bp.tj, bp.dj, bp.T, bp.face, bp.gboost, bp.gthr, bp.athr);
		if (getenv("TTP_XBEST")) XRollout(arena, car, sc, bp, X_HORIZON, true);
	}
	if (getenv("TTP_XSCAN")) {
		for (float tjj : { 0.f, 0.5f, 1.f })
			for (float TT = 0.5f; TT < 5.f; TT += 0.25f)
				printf("  tj %.1f T %.2f -> %.3f / nodj %.3f\n", tjj, TT, XRollout(arena, car, sc, { tjj, sc.dj, TT }, X_HORIZON), XRollout(arena, car, sc, { tjj, false, TT }, X_HORIZON));
	}
	if (getenv("TTP_XT")) {
		float a = XRollout(arena, car, sc, { tj, sc.dj, T }, X_HORIZON, true);
		printf("rollout T=%.2f tj=%.2f -> %.3f\n", T, tj, a);
	}
	if (!sc.airborne) {
		Vec flat = (sc.target - sc.pos).To2D();
		Vec f2 = sc.fwd.To2D().Normalized();
		float s0 = sc.vel.To2D().Dot(f2);
		for (bool ba : { false, true }) {
			RLGC::PursuitEnd e = RLGC::pursuitLineup(flat, f2, s0, REACH, sc.boost, 6.f, ba ? 1 : 2);
			printf("  pursuit brakeAway=%d: kind %d t %.3f pos (%.0f %.0f) speed %.0f boost %.0f; ground route %.3f\n", ba, e.kind, e.t, e.px, e.py, e.s, e.boost,
				RLGC::groundDriveTime(sc.pos, sc.vel, sc.fwd, Vec(sc.target.x, sc.target.y, 93), REACH, sc.boost, 9999.f));
		}
	}
	RLGC::aerialTrace = true;
	V1::pos3D(XCar<V1>(sc), sc.target, REACH, FLT_MAX);
	RLGC::aerialTrace = false;
	delete arena;
}
