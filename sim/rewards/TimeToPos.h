#pragma once

// Driving/aerial time estimators used by rewards (PossessionReward's TimeToBall).
// Ground driving integrates a simplified RocketSim model (60 Hz drive steps, 30 Hz turn
// pursuit); the aerial route is a closed-form reachability model (ballistic arc + jump
// profile + boost burn after turning the nose) searched over the arrival time.
// bench/ttp_bench.cpp scores them against real rollouts (ground facing/off-facing,
// airborne spawns, suite X aerial truth, end-to-end chases) and against the frozen
// baselines in bench/legacy/ (TimeToPos_v0.h, TimeToPos_v1.h = before the aerial rework).
// docs/aerial_timetopos_plan.md has the aerial test plan, findings and results.

#include "../rocketsim/MathTypes.h"

namespace RLGC {

	// Matches RocketSim soccar defaults, see RocketSim/src/sim/consts.rs
	// Debug tracing for timeToPos3D's aerial simulation (set from tests/tools)
	inline bool aerialTrace = false;

	namespace DriveEstimator {
		constexpr float TICK_INTERVAL = 1 / 120.f;
		// Step of the ground drive integration (timeToPos): the model is smooth enough that
		// coarser steps than the 120 Hz physics tick lose nothing measurable
		constexpr float DRIVE_STEP = 2 / 120.f;

		// Engine force follows DRIVE_SPEED_TORQUE_FACTOR ([(0, 1), (1400, 0.1), (1410, 0)]):
		// 1600 uu/s^2 at standstill, tapering linearly to 160 at 1400 uu/s and 0 at 1410 uu/s
		constexpr float THROTTLE_ACCEL = 1600;
		constexpr float THROTTLE_ACCEL_AT_1400 = 160;
		constexpr float THROTTLE_TAPER_START = 1400;
		constexpr float DRIVE_MAX_SPEED = 1410;

		constexpr float BRAKE_ACCEL = 3500;           // throttle opposing the motion
		constexpr float AIR_THROTTLE_ACCEL = 66.667f; // 200/3, wheels give no engine force mid-flip

		constexpr float MAX_SPEED = 2300;

		constexpr float BOOST_ACCEL = 991.667f;       // 2975/3, same on ground and in air
		constexpr float BOOST_USED_PER_SEC = 33.3f;   // no passive recharge in soccar

		constexpr float FLIP_IMPULSE = 500;           // forward dodge velocity kick, speed-capped
		// Jump hold (3 ticks) + wheels keep suspension contact for ~9 ticks of rise,
		// and a dodge only registers once airborne (empirically validated, see the test)
		constexpr float FLIP_DELAY = 10 / 120.f;
		constexpr float FLIP_AIR_TIME = 1.15f;        // airborne from the dodge kick until landing (rollouts: 1.23s from jump)
		// Net speed lost across a dodge on top of the air throttle credit: rollouts show a
		// dodge from v ends 0.2s after landing at v + 500 - 78 uu/s for every v (1410-1700),
		// i.e. the airborne phase costs ~155 on top of the +66.7/s air throttle
		constexpr float FLIP_LANDING_LOSS = 155.f;
		// A dodge only pays past the drive speed cap (throttling does nothing there),
		// and only while the +500 kick doesn't just clamp against MAX_SPEED
		constexpr float FLIP_MIN_SPEED = DRIVE_MAX_SPEED;
		// A dodge must also beat simply boosting: the kick's one-time +500 loses to
		// 991.7/s of boost accel over the airborne time plus the landing loss once there
		// is meaningful boost left. Re-swept against rollouts (12/30/60): 12 is best
		constexpr float FLIP_BOOST_MAX = 12;
		// The throttle taper only approaches 1410 asymptotically in the tick model, so a
		// car cruising on throttle counts as "at the cap" this far below it
		constexpr float FLIP_SPEED_TOL = 8;

		// Whether a forward dodge at this speed gains more than the airborne phase costs
		inline bool ShouldFlip(float vel, float boost = 0) {
			return boost <= FLIP_BOOST_MAX && vel >= FLIP_MIN_SPEED && vel + FLIP_IMPULSE < MAX_SPEED;
		}

		// Aerial model (timeToPos3D's aerial route). Fitted against real RocketSim aerials:
		// bench/ttp_bench.cpp suite X (truth) and probes J (jump) / Q (air rotation).
		// Jump: extra height over the ballistic arc, measured from a held jump (24 ticks)
		// with neutral sticks (probe J): J(s) = V0*s + A/2*s^2 while held, then +564.5 uu/s;
		// the double jump (released 1 tick, pressed on tick 25) adds the full 291.7 uu/s
		constexpr float JUMP_V0 = 283.5f;
		constexpr float JUMP_HOLD_ACCEL = 1410.f;
		constexpr float JUMP_HOLD_TIME = 0.2f;
		constexpr float JUMP_END_HEIGHT = 84.9f;  // J(JUMP_HOLD_TIME)
		constexpr float JUMP_END_VEL = 564.5f;
		constexpr float DJ_TIME = 25 / 120.f;
		constexpr float DJ_VEL = 291.667f;        // 875/3, the jump's immediate impulse
		constexpr float JUMP_MAX_VEL = JUMP_END_VEL + DJ_VEL; // bound on the jumps' extra speed
		// Air control only acts once the wheels leave the ground (7 ticks after jumping)
		constexpr float AIR_CTRL_DELAY = 7 / 120.f;
		// Time to turn the nose to within boosting alignment (~23 deg) of a direction
		// `ang` rad away from rest: ROT_K * sqrt(ang - ROT_DEADBAND) (probe Q, pitch/mixed axes)
		constexpr float ROT_K = 0.42f;
		constexpr float ROT_DEADBAND = 0.40f;
		// A falling car faces the target on landing if the fall outlasts the turn by this
		constexpr float LAND_TURN_MARGIN = 0.15f;
		// Spacing of the jump times tried for grounded cars (drive on, then jump)
		constexpr float AERIAL_JUMP_STEP = 0.1f;
		// Minimum step of the arrival-time scan (the gap-driven step is usually larger)
		constexpr float AERIAL_MIN_STEP = 0.08f;
		// Jump times are tried every AERIAL_JUMP_COARSE steps first, then refined
		constexpr int AERIAL_JUMP_COARSE = 3;
		constexpr float AERIAL_NEAR_GAP = 150.f; // uu: coarse near misses get the fine pass

		constexpr float UNREACHABLE = 9999.f;
		constexpr float AERIAL_MAX_TIME = 6.f;          // give up aerials after this long
		                                                // (TimeToBall only samples to 5s)
		constexpr float GRAVITY = 650;

		// Ground rest height (RocketSim's RLConst::CAR_SPAWN_REST_Z). The land-then-drive
		// route measures the target against the ground plane, not the car's current z
		constexpr float CAR_REST_Z = 17;
	}

	// Car state needed by the estimators (fills straight from a Player or CarState)
	struct EstimateCar {
		RocketSim::Vec pos, vel, forward;
		float boost = 0;
		bool airborne = false;
		bool canDoubleJump = false;
	};

	// Time (seconds) for a grounded car to travel `dist` uu toward a position.
	//   vel     = current speed toward it (uu/s, negative = moving away)
	//   rotTime = seconds until the car faces it (boost/flip wait for it, throttle doesn't)
	//   boost   = current boost amount (0-100)
	//   rotAng  = radians the car still has to turn to face it (0 = already facing).
	//     While turning, the wheels push along the (misaligned) facing, so the
	//     toward-target progress scales by cos(rotAng) and braking is not applied
	//     (the car is driving along its nose, not against the target)
	// Stops early (returning a time >= maxTime) when it can't arrive before maxTime
	inline float timeToPos(float dist, float vel, float rotTime, int boost, float rotAng = 0, float maxTime = FLT_MAX) {
		using namespace DriveEstimator;

		if (dist <= 0)
			return 0;

		const float DT = DRIVE_STEP;
		const float throttleTaper = THROTTLE_ACCEL - THROTTLE_ACCEL_AT_1400;

		float t = 0;
		float curVel = vel;
		float curBoost = (float)boost;
		float remaining = dist;
		float flipAirTime = 0;
		float flipAt = -1;      // time the planned dodge fires (-1 = none planned)

		// Can't stall (throttle accel > 0 at v = 0), bound just guards pathological inputs
		for (int tick = 0; tick < 3600 && t < maxTime; tick++) {
			if (curVel >= MAX_SPEED)
				return t + remaining / curVel; // supersonic: exact constant-speed tail

			bool hasRotated = t >= rotTime;
			bool misaligned = !hasRotated && rotAng != 0;
			// While turning, the car circles toward the target instead of driving
			// straight along its nose, so the toward-progress fraction follows the
			// decaying remaining angle. Net displacement over the whole turn comes
			// out ~ r*sin(rotAng), which correctly lands near zero for a full 180
			// degree turnaround instead of integrating a full drive away
			float rotAlign = 1.f;
			if (misaligned)
				rotAlign = std::cos(rotAng * RS_MAX(1.f - t / rotTime, 0.f));

			// Dodge whenever it pays: a car that crosses the drive speed cap mid-run (or lands
			// from a dodge still above it) dodges again, like a player chaining flips
			if (hasRotated && flipAirTime <= 0 && flipAt < 0 && ShouldFlip(curVel + FLIP_SPEED_TOL, curBoost))
				flipAt = t + FLIP_DELAY;

			// Engine force for this tick (none from the wheels while flipping in air)
			float accel;
			if (flipAirTime > 0) {
				accel = AIR_THROTTLE_ACCEL;
			} else if (misaligned) {
				// Turning: throttle drives along the (rotating) nose, toward-progress =
				// rotAlign of the wheel force. Moving away still brakes regardless of
				// facing - braking is facing-independent, and driving away while turning
				// would run the car backwards for the whole turn
				if (curVel < 0)
					accel = BRAKE_ACCEL;
				else if (curVel < THROTTLE_TAPER_START)
					accel = (THROTTLE_ACCEL - throttleTaper * curVel / THROTTLE_TAPER_START) * rotAlign;
				else if (curVel < DRIVE_MAX_SPEED)
					accel = THROTTLE_ACCEL_AT_1400 * (DRIVE_MAX_SPEED - curVel) / (DRIVE_MAX_SPEED - THROTTLE_TAPER_START) * rotAlign;
				else
					accel = 0;
			} else if (curVel < 0) {
				accel = BRAKE_ACCEL; // full brake, engine force disabled
			} else if (curVel < THROTTLE_TAPER_START) {
				accel = THROTTLE_ACCEL - throttleTaper * curVel / THROTTLE_TAPER_START;
			} else if (curVel < DRIVE_MAX_SPEED) {
				accel = THROTTLE_ACCEL_AT_1400 * (DRIVE_MAX_SPEED - curVel) / (DRIVE_MAX_SPEED - THROTTLE_TAPER_START);
			} else {
				accel = 0;
			}

			// Boost is held from the moment the car faces the target
			if (hasRotated && curBoost > 0) {
				accel += BOOST_ACCEL;
				curBoost -= BOOST_USED_PER_SEC * DT;
				if (curBoost < 0) curBoost = 0;
			}

			curVel += accel * DT;
			if (curVel < -MAX_SPEED)
				curVel = -MAX_SPEED; // driving away along the nose: total speed is capped too

			// Forward dodge kicks 500 uu/s (clamped at max speed) after the jump + air delay
			if (flipAt >= 0 && t >= flipAt) {
				flipAt = -1;
				if (curVel < MAX_SPEED) {
					curVel += FLIP_IMPULSE;
					flipAirTime = FLIP_AIR_TIME;
				}
			}

			if (curVel > MAX_SPEED)
				curVel = MAX_SPEED;

			if (flipAirTime > 0) {
				flipAirTime -= DT;
				if (flipAirTime <= 0)
					curVel -= FLIP_LANDING_LOSS; // net speed lost across the airborne dodge
			}

			// Integrate and interpolate the tick the position is crossed
			float step = curVel * DT;
			if (step >= remaining)
				return t + DT * (remaining / step);
			remaining -= step;
			t += DT;
		}

		return t;
	}

	// Throttle/turning curvature table measured from the game (see RocketSim wiki)
	struct DataPoint {
		float velocity;
		float curvature;
	};

	inline DataPoint curvatureData[] = {
		{0, 0.0069f},
		{500, 0.00398f},
		{1000, 0.00235f},
		{1500, 0.001375f},
		{1750, 0.0011f},
		{2300, 0.00088f}
	};

	inline float interpolateCurvature(float v) {
		// Piecewise-linear through curvatureData (clamped outside), unrolled
		if (v <= 0) return 0.0069f;
		if (v < 500) return 0.0069f + (0.00398f - 0.0069f) * (v * (1.f / 500.f));
		if (v < 1000) return 0.00398f + (0.00235f - 0.00398f) * ((v - 500.f) * (1.f / 500.f));
		if (v < 1500) return 0.00235f + (0.001375f - 0.00235f) * ((v - 1000.f) * (1.f / 500.f));
		if (v < 1750) return 0.001375f + (0.0011f - 0.001375f) * ((v - 1500.f) * (1.f / 250.f));
		if (v < 2300) return 0.0011f + (0.00088f - 0.0011f) * ((v - 1750.f) * (1.f / 550.f));
		return 0.00088f;
	}

	inline float computeTurningRate(float v) {
		return v * interpolateCurvature(v);
	}

	// Facing error below which the car counts as lined up and the rest is a straight drive
	constexpr float TURN_ALIGN_TAN = 0.0903f; // tan(0.09 rad)
	// Cars already facing within this cosine of the target skip the turn simulation
	constexpr float TURN_SKIP_COS = 0.996f;
	// The car boosts while turning once its nose is this close to the target (rad)
	constexpr float TURN_BOOST_TAN = 0.5463f; // tan(0.5 rad), applied while the target is ahead
	constexpr float TURN_DT = 1.f / 30.f;
	// Real cars steer a little under the table's max curvature (steering is never perfect and
	// the table is measured at full lock): fitted against rollouts, see bench/ttp_bench.cpp
	constexpr float TURN_RATE_SCALE = 0.92f;

	// Throttle engine acceleration along the nose at forward speed s (see DriveEstimator)
	inline float throttleAccel(float s) {
		using namespace DriveEstimator;
		if (s < 0) return BRAKE_ACCEL;
		if (s < THROTTLE_TAPER_START)
			return THROTTLE_ACCEL - (THROTTLE_ACCEL - THROTTLE_ACCEL_AT_1400) * s / THROTTLE_TAPER_START;
		if (s < DRIVE_MAX_SPEED)
			return THROTTLE_ACCEL_AT_1400 * (DRIVE_MAX_SPEED - s) / (DRIVE_MAX_SPEED - THROTTLE_TAPER_START);
		return 0;
	}

	// Where the greedy-steering pursuit stops: lined up with the target (the rest is a
	// straight drive), within reach of it, or out of time
	struct PursuitEnd {
		float t;
		float px, py;   // car position relative to the start
		float hx, hy;   // heading
		float s;        // speed along the heading
		float boost;
		int kind;       // 0 out of time, 1 reached, 2 lined up
	};

	// Pursuit states recorded every PURSUIT_SNAP_EVERY steps (aerial jumps mid-turn)
	constexpr int PURSUIT_SNAP_EVERY = 9;
	constexpr int PURSUIT_MAX_SNAPS = 12;

	// Pursuit throttle policy while turning
	enum PursuitMode {
		PURSUIT_DRIVE = 0,      // throttle, boost once nearly facing, brake inside the turn circle
		PURSUIT_BRAKE_AWAY = 1, // brake to a crawl first while the target is behind
		PURSUIT_COAST = 2,      // coast through the turn (tighter arc, keeps the boost)
	};
	constexpr float COAST_DECEL = 525.f; // COASTING_BRAKE_FACTOR (0.15) * BRAKE_ACCEL
	constexpr float COAST_MIN_SPEED = 600.f; // below this the coast mode drives normally
	// The aerial route lines up for its jump by coasting through the turn (fitted on
	// bench suite X: tighter than the throttled arc, and the boost is saved for the air)
	constexpr int AERIAL_TURN_MODE = PURSUIT_COAST;

	// Steers greedily at a flat target (`toTarget` from the car, nose along `fwd`, speed s0
	// along the nose): yaw rate = v*k(v), capped by the error. Runs until lined up.
	// `snaps` (optional, PURSUIT_MAX_SNAPS entries) receives the states along the way
	inline PursuitEnd pursuitLineup(RocketSim::Vec toTarget, RocketSim::Vec fwd, float s0, float reach,
		float boost, float maxTime, int mode, PursuitEnd* snaps = nullptr, int* nSnaps = nullptr) {
		using namespace DriveEstimator;

		float hx = fwd.x, hy = fwd.y;       // heading
		float px = 0, py = 0;               // car position relative to start
		float tx = toTarget.x, ty = toTarget.y;
		float s = s0, curBoost = boost, t = 0;
		const float DT = TURN_DT;
		const float reach2 = reach * reach;
		const float boostDrain = BOOST_USED_PER_SEC * DT;
		// Brake-away: brake to a crawl once (while the target is behind), then turn
		int brakePhase = 0;                 // 0 not yet, 1 braking, 2 done
		if (nSnaps) *nSnaps = 0;

		for (int it = 0; it < 180 && t < maxTime; it++) {
			if (snaps && it > 0 && it % PURSUIT_SNAP_EVERY == 0 && *nSnaps < PURSUIT_MAX_SNAPS)
				snaps[(*nSnaps)++] = { t, px, py, hx, hy, s, curBoost, 0 };
			float rx = tx - px, ry = ty - py;
			float dist2 = rx * rx + ry * ry;
			if (dist2 <= reach2)
				return { t, px, py, hx, hy, s, curBoost, 1 };

			float along = hx * rx + hy * ry;   // target distance ahead
			float cross = hx * ry - hy * rx;   // target to the left (+) / right (-)
			float absCross = std::abs(cross);

			// Lined up (|error| < ~TURN_ALIGN_ERR): the rest is a straight drive
			if (s >= 0 && along > 0 && absCross < TURN_ALIGN_TAN * along)
				return { t, px, py, hx, hy, s, curBoost, 2 };

			// Yaw rate follows the speed (a car at rest barely turns, but it accelerates)
			float aS = std::abs(s);
			float k = interpolateCurvature(aS);
			float dpsi = aS * k * DT * TURN_RATE_SCALE;
			// Error within one step's turn: snap onto the target (error ~ tan(error) ~ cross/along)
			bool snap = along > 0 && absCross <= along * dpsi;
			float nx, ny;
			if (snap) {
				float inv = 1.f / std::sqrt(dist2);
				nx = rx * inv; ny = ry * inv;
			} else {
				if (cross < 0) dpsi = -dpsi;
				float c = 1.f - 0.5f * dpsi * dpsi;
				nx = hx * c - hy * dpsi; ny = hx * dpsi + hy * c;
				float inv = 1.f / std::sqrt(nx * nx + ny * ny);
				nx *= inv; ny *= inv;
			}
			hx = nx; hy = ny;

			// Throttle / brake decision (nose "close enough to boost" ~ cross small vs along)
			bool boostOk = along > 0 && absCross < TURN_BOOST_TAN * along;
			float accel;
			if (s < 0) {
				accel = BRAKE_ACCEL; // reversing: brake to a stop first (boost still adds)
				if (boostOk && curBoost > 0) {
					accel += BOOST_ACCEL;
					curBoost -= boostDrain;
					if (curBoost < 0) curBoost = 0;
				}
			} else if (mode == PURSUIT_COAST && s > COAST_MIN_SPEED) {
				accel = -COAST_DECEL;
			} else {
				bool brake = false;
				if (mode == PURSUIT_BRAKE_AWAY && brakePhase < 2 && (brakePhase == 1 || along < 0)) {
					if (s > 60.f) { brake = true; brakePhase = 1; }
					else brakePhase = 2;
				}
				if (brake) {
				} else if (s > 150.f) {
					// Target inside the turn circle at this speed: brake to tighten it
					float R = 1.f / k;
					float lx = absCross - R;
					if (lx * lx + along * along < 0.9604f * R * R) brake = true;
				}
				if (brake) accel = -BRAKE_ACCEL;
				else {
					accel = throttleAccel(s);
					if (boostOk && curBoost > 0) {
						accel += BOOST_ACCEL;
						curBoost -= boostDrain;
						if (curBoost < 0) curBoost = 0;
					}
				}
			}
			s += accel * DT;
			if (s > MAX_SPEED) s = MAX_SPEED;
			if (brakePhase == 1 && s <= 60.f) {
				brakePhase = 2; // reached the crawl (don't brake through zero into reverse)
				if (s < 0) s = 0;
			}
			px += hx * s * DT;
			py += hy * s * DT;
			t += DT;
		}
		// Never lined up inside the horizon
		return { t, px, py, hx, hy, s, curBoost, 0 };
	}

	// Time to reach a flat target by the greedy-steering pursuit: timeToPos finishes the
	// straight run with the leftover boost once lined up. Never lined up inside the
	// horizon: reports the time spent (callers cap on maxTime)
	inline float pursuitTurnTime(RocketSim::Vec toTarget, RocketSim::Vec fwd, float s0, float reach,
		float boost, float maxTime, bool brakeAway) {
		PursuitEnd e = pursuitLineup(toTarget, fwd, s0, reach, boost, maxTime, brakeAway ? PURSUIT_BRAKE_AWAY : PURSUIT_DRIVE);
		if (e.kind != 2)
			return e.t;
		float rx = toTarget.x - e.px, ry = toTarget.y - e.py;
		return e.t + timeToPos(std::sqrt(rx * rx + ry * ry) - reach, e.s, 0.f, (int)e.boost, 0.f, maxTime - e.t);
	}

	// Ground-drive time from a grounded state at `pos` (z ~ CAR_REST_Z) toward `target`,
	// shared by the main ground route and the airborne land-then-drive route. Handles
	// the reach-radius subtraction (nose contact, not center contact) and the arc-length
	// rotation estimate. `vel` is the car's full velocity; the toward-target component
	// is derived here
	inline float groundDriveTime(RocketSim::Vec pos, RocketSim::Vec vel, RocketSim::Vec forward,
		RocketSim::Vec target, float reachRadius, float boost, float maxTime) {
		using namespace DriveEstimator;
		using RocketSim::Vec;

		Vec toTarget = target - pos;
		Vec flatDir = toTarget.To2D();
		float flatLen = flatDir.Length2D();

		// Cars that are off-facing and rolling forward turn along an arc whose radius grows
		// with speed (curvature table), so a target to the side of a fast car can need a
		// loop. Simulate the turn with a greedy-steering pursuit (the car throttles and
		// boosts while turning, brakes when the target sits inside its turn circle or
		// when it is driving away), then hand the straight remainder to timeToPos
		{
			Vec fwd2 = forward.To2D();
			float fwdLen = fwd2.Length2D();
			if (flatLen > reachRadius && fwdLen > FLT_EPSILON) {
				fwd2 /= fwdLen;
				float s0 = vel.To2D().Dot(fwd2);
				float cosE = flatDir.Dot(fwd2) / flatLen;
				if (cosE < TURN_SKIP_COS || s0 < 0) {
					return pursuitTurnTime(flatDir, fwd2, s0, reachRadius, boost, maxTime, false);
				}
			}
		}
		float velToward = 0, rotTime = 0, rotAng = 0;
		if (flatLen > 1) {
			flatDir /= flatLen;
			velToward = vel.Dot(flatDir);
			// Time to yaw-face the target: the car yaws at curvature k(v) (dθ/ds), so it
			// completes `ang` after covering ang/k of arc at its current speed. Finite
			// even from standstill (45 deg ~ 114uu ~ 0.4s at k(0) = 0.0069), where the
			// old ang/(v*k(v)) blew up as v -> 0 and withheld boost for the whole sim.
			// Duration depends on total speed, not the toward-component - except when
			// moving away, where the car brakes to a crawl before turning (its turn
			// radius tightens as the speed drops), so estimate the arc at ~standstill
			float fwdFlatLen = forward.To2D().Length2D();
			if (fwdFlatLen > FLT_EPSILON) {
				float cosAng = forward.To2D().Normalized().Dot(flatDir);
				rotAng = std::abs(std::acos(std::clamp(cosAng, -1.f, 1.f)));
				float vTurn = velToward < 0 ? 0.f : vel.Length();
				float arcLen = rotAng / interpolateCurvature(vTurn);
				rotTime = timeToPos(arcLen, vTurn, 0.f, 0);
			} else {
				rotTime = 1.5f; // pointing straight up/down: assume a slow turnaround
			}
		}
		return timeToPos(RS_MAX(flatLen - reachRadius, 0.f), velToward, rotTime, (int)boost, rotAng, maxTime);
	}

	// Optimistic ground progress (uu) toward a target by time t: the closed-form
	// continuous solution of timeToPos's drive ODE with instant facing and boost from
	// tick 0. The tick-simulated car can never beat it (Euler overshoots the concave
	// velocity ramp, and the real car also waits rotTime before boosting), so scans
	// can prune safely: if even this cover can't reach the gap by t, nothing real can
	// Also reports the end speed (vEnd) of that drive: the aerial route uses it as the
	// car's state when it jumps after driving on (boost is spent from t=0 there too)
	inline float groundStraightState(float v0, float boost, float t, float& vEnd) {
		using namespace DriveEstimator;
		vEnd = v0;
		if (t <= 0)
			return 0;

		const float k = (THROTTLE_ACCEL - THROTTLE_ACCEL_AT_1400) / THROTTLE_TAPER_START;
		const float vInfBoost = (THROTTLE_ACCEL + BOOST_ACCEL) / k; // 2519.5, above the cap
		const float vInfDrive = THROTTLE_ACCEL / k;                 // 1555.8, above the cap
		float tau = boost / BOOST_USED_PER_SEC; // boost seconds, spent from t=0

		float progress = 0;
		float v = v0;
		float tLeft = t;

		// Brake while moving away (boost adds to braking, per the model)
		if (v < 0) {
			float aBrake = BRAKE_ACCEL + (tau > 0 ? BOOST_ACCEL : 0);
			float tBrake = (-v) / aBrake;
			if (tBrake >= tLeft) {
				vEnd = v + aBrake * tLeft;
				return progress - v * tLeft - 0.5f * aBrake * tLeft * tLeft;
			}
			progress += -v * tBrake + 0.5f * aBrake * tBrake * tBrake; // negative
			v = 0;
			tau = RS_MAX(tau - tBrake, 0.f);
			tLeft -= tBrake;
		}

		// Boosted drive (the bound spends boost from t=0; the real car waits rotTime)
		if (tau > 0 && tLeft > 0) {
			float tBoost = RS_MIN(tau, tLeft);
			tLeft -= tBoost;
			// ODE regime below the taper start (accel = A - k*v)
			if (v < THROTTLE_TAPER_START) {
				float tTo1400 = std::log((vInfBoost - v) / (vInfBoost - THROTTLE_TAPER_START)) / k;
				float t1 = RS_MIN(tTo1400, tBoost);
				progress += vInfBoost * t1 - (vInfBoost - v) * (1.f - std::exp(-k * t1)) / k;
				v = vInfBoost - (vInfBoost - v) * std::exp(-k * t1);
				tBoost -= t1;
			}
			// Taper window [1400, 1410): throttle adds <= 160, credit the max
			if (tBoost > 0 && v < DRIVE_MAX_SPEED) {
				float tTo1410 = (DRIVE_MAX_SPEED - v) / (BOOST_ACCEL + THROTTLE_ACCEL_AT_1400);
				float t2 = RS_MIN(tTo1410, tBoost);
				progress += v * t2 + 0.5f * (BOOST_ACCEL + THROTTLE_ACCEL_AT_1400) * t2 * t2;
				v += (BOOST_ACCEL + THROTTLE_ACCEL_AT_1400) * t2;
				tBoost -= t2;
			}
			// Pure boost up to the speed cap
			if (tBoost > 0 && v < MAX_SPEED) {
				float tTo2300 = (MAX_SPEED - v) / BOOST_ACCEL;
				float t3 = RS_MIN(tTo2300, tBoost);
				progress += v * t3 + 0.5f * BOOST_ACCEL * t3 * t3;
				v += BOOST_ACCEL * t3;
				tBoost -= t3;
			}
			if (tBoost > 0)
				progress += v * tBoost; // capped at MAX_SPEED (or holding supersonic v0)
		}

		// Post-boost drive
		if (tLeft > 0) {
			// ODE regime below the taper start
			if (v < THROTTLE_TAPER_START) {
				float tTo1400 = std::log((vInfDrive - v) / (vInfDrive - THROTTLE_TAPER_START)) / k;
				float t1 = RS_MIN(tTo1400, tLeft);
				progress += vInfDrive * t1 - (vInfDrive - v) * (1.f - std::exp(-k * t1)) / k;
				v = vInfDrive - (vInfDrive - v) * std::exp(-k * t1);
				tLeft -= t1;
			}
			// Taper window [1400, 1410): credit the max rate (the real taper is smaller),
			// so the bound never falls behind the simulated car creeping up to 1410
			if (tLeft > 0 && v < DRIVE_MAX_SPEED) {
				float tTo1410 = (DRIVE_MAX_SPEED - v) / THROTTLE_ACCEL_AT_1400;
				float t2 = RS_MIN(tTo1410, tLeft);
				progress += v * t2 + 0.5f * THROTTLE_ACCEL_AT_1400 * t2 * t2;
				v += THROTTLE_ACCEL_AT_1400 * t2;
				tLeft -= t2;
			}
			if (tLeft > 0)
				progress += v * tLeft; // hold (throttle adds nothing at/above the drive cap)
		}
		vEnd = v;
		return progress;
	}

	inline float groundCoverProgress(float v0, float boost, float t) {
		float vEnd;
		return groundStraightState(v0, boost, t, vEnd);
	}


	// ---------------- Aerial model ----------------
	// A car in the air at state (p, v, nose) with `boost` can be anywhere inside a ball
	// around its ballistic point q(s) = p + v*s - 1/2*g*s^2 (+ jump impulses) at time s:
	// after turning its nose onto the direction to the target (ROT_K * sqrt(angle)), it
	// burns boost along that line for the rest of the window w, covering
	// D = BOOST*b*(w - b/2) + THROTTLE*w^2/2 with b = min(w, fuel seconds). The target is
	// reachable at s once |target - q(s)| <= D + reach. This is what a real
	// arrival-time aerial controller executes (bench suite X), and it holds in full 3D:
	// sideways velocity, the airborne nose, and gravity are all in q(s)
	struct AerialStart {
		RocketSim::Vec p, v, nose;
		float boost;
		float ctrlDelay; // air control starts this long after s = 0
		bool jump;       // jumps from the ground at s = 0 (full hold, double jump on DJ_TIME)
		bool dj;         // takes the double jump (airborne starts: right away along djDir)
		RocketSim::Vec djDir;
	};

	// acos to ~7e-5 rad (Abramowitz & Stegun 4.4.45), several times cheaper than std::acos
	inline float fastAcos(float x) {
		float ax = std::abs(x);
		if (ax > 1.f) ax = 1.f;
		float r = std::sqrt(1.f - ax) * (1.5707288f + ax * (-0.2121144f + ax * (0.0742610f - 0.0187293f * ax)));
		return x >= 0 ? r : 3.14159265f - r;
	}
	constexpr float COS_ROT_DEADBAND = 0.921061f; // cos(ROT_DEADBAND)

	// Gap (uu) between the target and the positions reachable at time s (<= 0: reachable)
#ifdef TTP_COUNT
	inline long long g_gapEvals = 0, g_starts = 0, g_calls = 0;
#endif
	inline float aerialGap(const AerialStart& a, RocketSim::Vec target, float reach, float s, float* wOut = nullptr) {
		using namespace DriveEstimator;
#ifdef TTP_COUNT
		g_gapEvals++;
#endif
		RocketSim::Vec d = target - a.p - a.v * s;
		d.z += 0.5f * GRAVITY * s * s;
		if (a.jump) {
			float j;
			if (s < JUMP_HOLD_TIME) j = (JUMP_V0 + 0.5f * JUMP_HOLD_ACCEL * s) * s;
			else {
				j = JUMP_END_HEIGHT + JUMP_END_VEL * (s - JUMP_HOLD_TIME);
				if (a.dj && s > DJ_TIME) j += DJ_VEL * (s - DJ_TIME);
			}
			d.z -= j;
		} else if (a.dj) {
			d -= a.djDir * (DJ_VEL * s);
		}
		float dl = d.Length();
		if (dl <= reach)
			return dl - reach;
		float cosA = a.nose.Dot(d) / dl;
		float w = s - a.ctrlDelay;
		if (cosA < COS_ROT_DEADBAND) {
			float ang = fastAcos(cosA);
			w -= ROT_K * std::sqrt(RS_MAX(ang - ROT_DEADBAND, 0.f));
		}
		if (wOut)
			*wOut = w;
		float D = 0;
		if (w > 0) {
			float b = RS_MIN(w, a.boost * (1.f / BOOST_USED_PER_SEC));
			D = BOOST_ACCEL * b * (w - 0.5f * b) + 0.5f * AIR_THROTTLE_ACCEL * w * w;
		}
		return dl - reach - D;
	}

	// Earliest s in [sLo, sHi] where the target is reachable, -1 if none. Steps by the gap
	// over a bound on how fast it can close, then refines the crossing to 1/240s by
	// false position (the gap is close to linear across one step)
	// minGap (optional) receives the smallest gap seen while stepping
	inline float aerialFirstReach(const AerialStart& a, RocketSim::Vec target, float reach, float sLo, float sHi,
		float* minGap = nullptr) {
		using namespace DriveEstimator;
		float g = aerialGap(a, target, reach, sLo);
		if (minGap)
			*minGap = g;
		if (g <= 0)
			return sLo;
		// The gap closes no faster than the ballistic point moves (|v| + jumps + gravity)
		// plus the burn's growth (BURN * w, zero until the nose has turned): the step
		// solves g = (vq + BURN*(w + step)) * step, so it can't jump over the crossing
		const float vRate = a.v.Length() + JUMP_MAX_VEL;
		const float BURN = BOOST_ACCEL + AIR_THROTTLE_ACCEL;
		float s = sLo, w = 0;
		aerialGap(a, target, reach, sLo, &w);
		for (int it = 0; it < 400; it++) {
			float prev = s, gPrev = g;
			float vq = vRate + GRAVITY * (s + 0.5f);
			float b = vq + BURN * RS_MAX(w, 0.f);
			float step = 2.f * g / (b + std::sqrt(b * b + 4.f * BURN * g));
			s += RS_MAX(step, AERIAL_MIN_STEP);
			if (s > sHi) {
				if (prev >= sHi)
					return -1;
				s = sHi;
			}
			g = aerialGap(a, target, reach, s, &w);
			if (minGap && g < *minGap)
				*minGap = g;
			// Out of fuel and the gap is opening: the burn only grows by the throttle now,
			// while the ballistic point keeps drifting off, so it won't close again
			if (g > gPrev && w > a.boost * (1.f / BOOST_USED_PER_SEC) + 0.2f)
				return -1;
			if (g <= 0) {
				float lo = prev, hi = s, gLo = gPrev, gHi = g;
				for (int k = 0; k < 8 && hi - lo > 1 / 240.f; k++) {
					// False position, kept off the bracket ends so it always shrinks
					float f = gLo / (gLo - gHi);
					float mid = lo + (hi - lo) * std::clamp(f, 0.1f, 0.9f);
					float gm = aerialGap(a, target, reach, mid);
					if (gm <= 0) { hi = mid; gHi = gm; } else { lo = mid; gLo = gm; }
				}
				return hi;
			}
		}
		return -1;
	}

	// Lower bound on the aerial route's arrival (and on any route that drives first): the
	// car can't close faster than its current speed + the jumps' extra speed + the
	// strongest acceleration it has anywhere (throttle + boost from standstill on the
	// ground). Gravity only counts where it helps (falling toward a lower target). The
	// aerial route clamps to this, so TimeToBall's pruning on it is exact
	inline float aerialLowerBound(const EstimateCar& car, RocketSim::Vec target, float reach) {
		using namespace DriveEstimator;
		RocketSim::Vec d = target - car.pos;
		float len = d.Length();
		float c = len - reach;
		if (c <= 0)
			return 0;
		float uz = d.z / len;
		float b = car.vel.Length() + JUMP_MAX_VEL;
		float a = 0.5f * (THROTTLE_ACCEL + BOOST_ACCEL) + 0.5f * GRAVITY * RS_MAX(-uz, 0.f);
		return 2.f * c / (b + std::sqrt(b * b + 4.f * a * c));
	}

	// Aerial starts for a grounded car at time t0: jump right away (turning in the air if
	// it isn't facing the target), or line up on the ground, drive on, and jump later.
	// `limit` is the caller's current best/horizon; later jumps stop once they can't beat it
	// `nearGap` is the smallest gap any search has seen so far (near misses get a finer look)
	template <class Try>
	inline void groundedAerialStarts(RocketSim::Vec pos, RocketSim::Vec vel, RocketSim::Vec fwd, float boost,
		RocketSim::Vec target, float reach, float t0, const float& limit, const float& nearGap, Try& tryStart) {
		using namespace DriveEstimator;
		using RocketSim::Vec;

		tryStart(AerialStart{ pos, vel, fwd, boost, AIR_CTRL_DELAY, true, true, Vec() }, t0);

		Vec flat = (target - pos).To2D();
		float flatLen = flat.Length2D();
		Vec fwd2 = fwd.To2D();
		float fwdLen = fwd2.Length2D();
		if (flatLen < 1 || fwdLen < FLT_EPSILON)
			return;
		fwd2 /= fwdLen;
		Vec dir2 = flat / flatLen;
		float s0 = vel.To2D().Dot(fwd2);

		Vec linePos = pos;
		float tLine = 0, lineSpeed = vel.Dot(dir2), lineBoost = boost;
		int kFirst = 1; // k = 0 is the jump-now start above
		if (dir2.Dot(fwd2) < TURN_SKIP_COS || s0 < 0) {
			// A target inside the turn circle can be orbited without ever lining up:
			// arriving underneath it (within the reach) is as good a place to jump
			PursuitEnd snaps[PURSUIT_MAX_SNAPS];
			int nSnaps = 0;
			PursuitEnd e = pursuitLineup(flat, fwd2, s0, reach, boost, limit - t0, AERIAL_TURN_MODE, snaps, &nSnaps);
			// Jumping mid-turn and finishing the turn in the air
			for (int i = 0; i < nSnaps; i++) {
				const PursuitEnd& p = snaps[i];
				if (t0 + p.t >= limit)
					break;
				Vec h(p.hx, p.hy, 0);
				tryStart(AerialStart{ Vec(pos.x + p.px, pos.y + p.py, pos.z), h * p.s, h, p.boost, AIR_CTRL_DELAY, true, true, Vec() }, t0 + p.t);
			}
			if (e.kind == 0)
				return;
			tLine = e.t;
			linePos = Vec(pos.x + e.px, pos.y + e.py, pos.z);
			lineSpeed = e.s;
			lineBoost = e.boost;
			kFirst = 0;
			Vec rem = (target - linePos).To2D();
			float remLen = rem.Length2D();
			dir2 = remLen > 1 ? rem / remLen : Vec(e.hx, e.hy, 0);
			flatLen = remLen;
		}
		// Jump after driving on for tau = k * AERIAL_JUMP_STEP: boosting on the ground (more
		// accel), saving the boost for the air, or braking first (too fast for a nearby
		// high target). Returns false once no later k can matter
		const float tStop = lineSpeed / BRAKE_ACCEL;
		int bestK = -1;
		auto tryJumpAfter = [&](int k) -> bool {
			float tau = k * AERIAL_JUMP_STEP;
			float tj = t0 + tLine + tau;
			if (tj >= limit)
				return false;
			const float before = limit;
			bool more = false;
			float v;
			float prog = groundStraightState(lineSpeed, lineBoost, tau, v);
			// Past the target's floor projection, driving on only adds distance
			if (prog <= flatLen) {
				more = true;
				float bl = RS_MAX(lineBoost - BOOST_USED_PER_SEC * tau, 0.f);
				tryStart(AerialStart{ linePos + dir2 * prog, dir2 * v, dir2, bl, AIR_CTRL_DELAY, true, true, Vec() }, tj);
				if (lineBoost > 0 && k > 0) {
					prog = groundStraightState(lineSpeed, 0.f, tau, v);
					tryStart(AerialStart{ linePos + dir2 * prog, dir2 * v, dir2, lineBoost, AIR_CTRL_DELAY, true, true, Vec() }, tj);
				}
			}
			// Braking stops mattering once the car has stopped
			if (lineSpeed > 300.f && k > 0 && tau - AERIAL_JUMP_STEP < tStop) {
				more = true;
				float tb = RS_MIN(tau, tStop);
				float bv = lineSpeed - BRAKE_ACCEL * tb;
				float bprog = lineSpeed * tb - 0.5f * BRAKE_ACCEL * tb * tb;
				tryStart(AerialStart{ linePos + dir2 * bprog, dir2 * bv, dir2, lineBoost, AIR_CTRL_DELAY, true, true, Vec() }, t0 + tLine + tb);
			}
			if (limit < before)
				bestK = k;
			return more;
		};
		// Coarse pass, then the skipped jump times next to the best one (failed starts cost
		// a full search, ones that can't beat the best only a single gap evaluation)
		for (int k = kFirst; k < 80; k += AERIAL_JUMP_COARSE)
			if (!tryJumpAfter(k))
				break;
		if (bestK >= 0) {
			int k0 = bestK;
			for (int k = RS_MAX(k0 - AERIAL_JUMP_COARSE + 1, kFirst); k < k0 + AERIAL_JUMP_COARSE; k++)
				if ((k - kFirst) % AERIAL_JUMP_COARSE != 0)
					tryJumpAfter(k);
		} else if (AERIAL_JUMP_COARSE > 1 && nearGap < AERIAL_NEAR_GAP) {
			// Nothing reached it but something came close: the window may sit between
			// the coarse jump times
			for (int k = kFirst + 1; k < 80; k++)
				if ((k - kFirst) % AERIAL_JUMP_COARSE != 0 && !tryJumpAfter(k))
					break;
		}
	}

	// Aerial route arrival time (UNREACHABLE if not before `limit`), never below lb
	inline float aerialRouteTime(const EstimateCar& car, RocketSim::Vec target, float reach, float lb, float limit) {
		using namespace DriveEstimator;
		using RocketSim::Vec;
		float best = UNREACHABLE;
		float nearGap = FLT_MAX;
		auto tryStart = [&](const AerialStart& a, float t0, float sCap = FLT_MAX) {
			float sLo = RS_MAX(lb - t0, 0.f);
			float sHi = RS_MIN(limit - t0, sCap);
			if (sHi <= sLo)
				return;
			// Can't close the distance by sHi even moving straight at it: current speed +
			// the jumps, gravity and the full burn all helping (cheap, prunes capped calls)
			{
				float d0 = (target - a.p).Length() - reach;
				float burnW = RS_MAX(sHi - a.ctrlDelay, 0.f);
				float cover = (a.v.Length() + JUMP_MAX_VEL) * sHi + 0.5f * GRAVITY * sHi * sHi
					+ 0.5f * (BOOST_ACCEL + AIR_THROTTLE_ACCEL) * burnW * burnW;
				if (d0 > cover)
					return;
			}
			// Reachability only grows with time in this model: if the target is out of
			// reach even at the current best, this start can't beat it
			if (best < UNREACHABLE && aerialGap(a, target, reach, sHi) > 0)
				return;
#ifdef TTP_COUNT
			g_starts++;
#endif
			float mg;
			float sr = aerialFirstReach(a, target, reach, sLo, sHi, &mg);
			nearGap = RS_MIN(nearGap, mg);
			if (aerialTrace)
				printf("    start t0 %.3f p (%.0f %.0f %.0f) v (%.0f %.0f %.0f) boost %.0f jump %d dj %d -> %.3f\n",
					t0, a.p.x, a.p.y, a.p.z, a.v.x, a.v.y, a.v.z, a.boost, a.jump, a.dj, sr >= 0 ? t0 + sr : -1.f);
			if (sr >= 0) {
				best = t0 + sr;
				limit = best;
			}
		};

		if (!car.airborne) {
			groundedAerialStarts(car.pos, car.vel, car.forward, car.boost, target, reach, 0.f, limit, nearGap, tryStart);
			return best;
		}

		const Vec& f = car.forward;
		float dz = car.pos.z - CAR_REST_Z;
		float tLand = dz > 0 ? (car.vel.z + std::sqrt(car.vel.z * car.vel.z + 2.f * GRAVITY * dz)) / GRAVITY : 0.f;
		// The model has no floor: for a target low enough to drive to, an in-air touch only
		// counts before the ballistic touchdown (after it the land routes take over)
		float sCap = target.z <= CAR_REST_Z + reach + 60 ? tLand : FLT_MAX;
		tryStart(AerialStart{ car.pos, car.vel, f, car.boost, 0.f, false, false, Vec() }, 0.f, sCap);
		if (car.canDoubleJump) {
			// The second jump pushes along the car's up axis: world up minus its nose part
			Vec up(-f.z * f.x, -f.z * f.y, 1.f - f.z * f.z);
			float ul = up.Length();
			tryStart(AerialStart{ car.pos, car.vel, f, car.boost, 0.f, false, true, ul > 1e-3f ? up / ul : Vec(0, 0, 1) }, 0.f, sCap);
		}
		// Fall, land, and jump again from the ground (low targets: the land-then-drive
		// route covers it, as the ground route does for grounded cars)
		if (dz > 0 && sCap == FLT_MAX) {
			if (tLand < limit) {
				Vec landPos(car.pos.x + car.vel.x * tLand, car.pos.y + car.vel.y * tLand, CAR_REST_Z);
				Vec landVel(car.vel.x, car.vel.y, 0), landFwd = f;
				// The fall leaves time to yaw the nose at the target before touchdown; the
				// wheels then shed the sideways slip, keeping the speed along the nose
				Vec toT = (target - landPos).To2D();
				float toLen = toT.Length2D();
				if (toLen > 1) {
					toT /= toLen;
					Vec f2 = f.To2D();
					float f2Len = f2.Length2D();
					float ang = f2Len > FLT_EPSILON ? std::acos(std::clamp(f2.Dot(toT) / f2Len, -1.f, 1.f)) : 0.f;
					if (ROT_K * std::sqrt(ang) + LAND_TURN_MARGIN < tLand) {
						landFwd = toT;
						landVel = toT * landVel.Dot(toT);
					}
				}
				groundedAerialStarts(landPos, landVel, landFwd, car.boost, target, reach, tLand, limit, nearGap, tryStart);
			}
		}
		return best;
	}

	// Time (seconds) for the car to reach a 3D position, picking the faster of the
	// ground route (driving to its floor projection), the land-then-drive route for
	// airborne cars (ballistic fall, then ground drive), and the aerial route (the
	// reachability model above: jump now / drive on and jump / fall and jump again, then
	// burn toward the target). Positions within `reachRadius`
	// count as reached (use ~150 for ball touches: ball radius + car nose).
	// Stops early (returning a time >= maxTime) when it can't arrive before maxTime
	inline float timeToPos3D(const EstimateCar& car, RocketSim::Vec target, float reachRadius, float maxTime = FLT_MAX) {
		using namespace DriveEstimator;
		using RocketSim::Vec;

		Vec toTarget = target - car.pos;
		float height = toTarget.z;

		// Already within reach of the target: touching right now
		if (toTarget.Length() <= reachRadius)
			return 0;

		// ---------------- Ground route ----------------
		// Only valid while the position is low enough to touch without leaving the ground
		float groundT = UNREACHABLE;
		if (!car.airborne && height <= reachRadius + 60)
			groundT = groundDriveTime(car.pos, car.vel, car.forward, target, reachRadius, car.boost, maxTime);

		// ---------------- Land-then-drive route (airborne cars) ----------------
		// A falling car has no wheel force, so the descent is ballistic; after touching
		// down (yaw roughly preserved through the fall) it drives the rest. Covers low
		// targets the aerial route never cleanly reaches. Mid-air touches along the
		// fall are left to the aerial route below
		float landDriveT = UNREACHABLE;
		if (car.airborne && target.z <= CAR_REST_Z + reachRadius + 60) {
			float dz = car.pos.z - CAR_REST_Z;
			if (dz <= 0) {
				landDriveT = groundDriveTime(car.pos, car.vel, car.forward, target, reachRadius, car.boost, maxTime);
			} else {
				float tLand = (car.vel.z + std::sqrt(car.vel.z * car.vel.z + 2.f * GRAVITY * dz)) / GRAVITY;
				if (tLand < maxTime) {
					Vec landPos = Vec(car.pos.x + car.vel.x * tLand, car.pos.y + car.vel.y * tLand, CAR_REST_Z);
					landDriveT = tLand + groundDriveTime(landPos, car.vel, car.forward, target, reachRadius, car.boost, maxTime - tLand);
				}
			}
		}

		// Ground route wins whenever the target is touchable without leaving the ground:
		// a dodge off the ground model already covers it and jumping can't beat driving
		// there. This keeps rolling-ball estimates on the cheap path. Airborne cars have
		// no valid ground route, so they fall through to the aerial/land-drive mix
		if (groundT < UNREACHABLE)
			return groundT;

		// ---------------- Aerial route ----------------
		// See the aerial model above. Past landDriveT the land-then-drive route already
		// wins, and the lower bound rejects hopeless targets without searching
		float limit = RS_MIN(RS_MIN(maxTime, landDriveT), AERIAL_MAX_TIME);
		float lb = aerialLowerBound(car, target, reachRadius);
		if (lb >= limit)
			return landDriveT;
		float aerialT = aerialRouteTime(car, target, reachRadius, lb, limit);
		if (aerialTrace)
			printf("    aerial lb %.3f limit %.3f -> %.3f (landDrive %.3f)\n", lb, limit, aerialT, landDriveT);
		return RS_MIN(aerialT, landDriveT);
	}

	// Arrival-time lower bound for TimeToBall-style scans: the earliest time the car
	// could possibly get within reachRadius of `target`, optimistic on every axis
	// (ground: instant facing, boost from tick 0, max speed; aerial: aerialLowerBound,
	// which the aerial route clamps to, so pruning on it is exact). horizonT is a
	// caller-known arrival cap; a result > horizonT means the car cannot arrive by
	// horizonT, so the caller can prune the sample it was computed for
	inline float arrivalLowerBound(const EstimateCar& car, RocketSim::Vec target, float reachRadius, float horizonT) {
		using namespace DriveEstimator;
		using RocketSim::Vec;

		Vec toBall = target - car.pos;
		float gap = RS_MAX(toBall.Length() - reachRadius, 0.f);

		float bound = gap / MAX_SPEED;
		bool groundRouteValid = !car.airborne && toBall.z <= reachRadius + 60;
		if (!groundRouteValid) {
			// The aerial route never beats aerialLowerBound (it clamps to it), and gives
			// up past the aerial horizon
			bound = aerialLowerBound(car, target, reachRadius);
			if (bound > AERIAL_MAX_TIME)
				bound = 9999.f;

			// Airborne cars can also land and drive (the land-then-drive route), so the
			// aerial bound alone is not a lower bound on the true route: a hopeless
			// aerial saturates at 9999 while the drive route still arrives. Take the
			// min with an exact-ish land-drive lower bound (exact ballistic descent +
			// speed-capped drive) so pruning stays sound
			if (car.airborne && target.z <= CAR_REST_Z + reachRadius + 60) {
				float dz = car.pos.z - CAR_REST_Z;
				float tLand = 0.f;
				if (dz > 0)
					tLand = (car.vel.z + std::sqrt(car.vel.z * car.vel.z + 2.f * GRAVITY * dz)) / GRAVITY;
				Vec landPos = Vec(car.pos.x + car.vel.x * tLand, car.pos.y + car.vel.y * tLand, CAR_REST_Z);
				float flatGap = RS_MAX((target - landPos).Length2D() - reachRadius, 0.f);
				bound = RS_MIN(bound, tLand + flatGap / MAX_SPEED);
			}
		} else if (car.boost > FLIP_BOOST_MAX) {
			// Ground-route cover bound: the car drives the whole way (timeToPos3D
			// short-circuits to the ground route here), so the optimistic ground cover
			// decides - tighter than gap/MAX_SPEED for slow cars. Only valid when the
			// simulated car can never flip: with boost > FLIP_BOOST_MAX ShouldFlip is
			// deterministically false at the facing decision, and a flip can strictly
			// beat the no-flip cover envelope. Compare against the horizontal drive
			// distance (what the drive must cover; the 3D gap would over-prune slants)
			Vec flatDir = toBall.To2D();
			float flatLen = flatDir.Length2D();
			float flatGap = RS_MAX(flatLen - reachRadius, 0.f);
			float v0 = 0;
			if (flatLen > 1) {
				flatDir /= flatLen;
				v0 = car.vel.Dot(flatDir);
			}
			if (groundCoverProgress(v0, car.boost, horizonT) < flatGap)
				bound = horizonT + 1; // cannot arrive by horizonT
			else
				bound = 0; // no prune information; caller keeps the sample
		}
		return bound;
	}
	// Earliest time (seconds) a car can touch a ball whose predicted path is read through
	// `pred` (SamplePos(i) = ball position at sampleTicks[i]; PosAtTime(sec) for refining).
	// This is PossessionReward::TimeToBall's scan, shared so benches test the real code.
	// A touch at sample time T means the car gets within `reach` of the ball's position
	// B(T) by time T. The scan finds the FIRST sample satisfying that, then refines the
	// meeting between the previous sample and this one. cap: a time already known to be
	// at or below this player's result; returns the true time whenever it beats the cap
	// and the cap otherwise.
	// decideAt (>= 0): the caller only needs to know whether the result is below, equal to or
	// above this time. The refinement stops once that is settled, so a result below decideAt
	// is then an upper bound on the arrival instead of the refined value. -1 = refine fully
	template <class Pred>
	inline float timeToBallScan(const EstimateCar& car, Pred& pred, const int* sampleTicks, int numSamples, float cap, float reach = 150.f,
		float decideAt = -1.f) {
		const float secondsPerTick = 1.0f / 120.0f;

		float best = RS_MIN(9999.f, cap);
		float prevSampleTime = 0.f;
		for (int i = 0; i < numSamples; i++) {
			float sampleTime = sampleTicks[i] * secondsPerTick;
			if (i > 0 && best <= prevSampleTime)
				break;

			RocketSim::Vec ballPos = pred.SamplePos(i);

			float bound = arrivalLowerBound(car, ballPos, reach, sampleTime);
			if (bound > sampleTime) {
				prevSampleTime = sampleTime;
				continue;
			}

			float r = timeToPos3D(car, ballPos, reach, sampleTime);
			if (r <= sampleTime) {
				float lo = (r <= prevSampleTime) ? 0.f : prevSampleTime;
				float hi = sampleTime;
				while (hi - lo > 2.f / 120.f) {
					// The arrival stays in (lo, hi] from here on
					if (decideAt >= 0 && (hi < decideAt || lo >= decideAt))
						break;
					float mid = 0.5f * (lo + hi);
					float rm = timeToPos3D(car, pred.PosAtTime(mid), reach, mid);
					if (rm <= mid) hi = mid; else lo = mid;
				}
				best = RS_MIN(best, hi);
				break;
			}
			prevSampleTime = sampleTime;
		}
		return best;
	}
}
