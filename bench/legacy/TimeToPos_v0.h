#pragma once

// Driving/aerial time estimators used by rewards (PossessionReward's TimeToBall).
// Simulate RocketSim's physics tick-by-tick at 120 Hz, so their predictions closely
// match actual Arena rollouts. tests/time_to_pos_test.cpp validates both against
// several hundred real rollouts (ground driving + scripted straight aerials).

#include "../../sim/rocketsim/MathTypes.h"

namespace RLGC_v0 {

	// Matches RocketSim soccar defaults, see RocketSim/src/sim/consts.rs
	// Debug tracing for timeToPos3D's aerial simulation (set from tests/tools)
	inline bool aerialTrace = false;

	namespace DriveEstimator {
		constexpr float TICK_INTERVAL = 1 / 120.f;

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
		constexpr float FLIP_AIR_TIME = 1.5f;         // airborne from dodge until landing (~measured 1.8s)
		// The dodge's tumbling arc bounces off the ground nose-first and lands scraped:
		// rollouts show the post-landing cruise at ~85% of the pre-landing speed
		constexpr float FLIP_LANDING_KEEP_FACTOR = 0.85f;
		// A dodge only pays past the drive speed cap (throttling does nothing there),
		// and only while the +500 kick doesn't just clamp against MAX_SPEED
		constexpr float FLIP_MIN_SPEED = DRIVE_MAX_SPEED;
		// A dodge must also beat simply boosting: the kick's one-time +500 loses to
		// 991.7/s of boost accel over the 1.5s airborne plus the 0.85 landing scrape
		// once there is meaningful boost left. Break-even sits around ~15 boost
		constexpr float FLIP_BOOST_MAX = 12;

		// Whether a forward dodge at this speed gains more than the airborne phase costs
		inline bool ShouldFlip(float vel, float boost = 0) {
			return boost <= FLIP_BOOST_MAX && vel >= FLIP_MIN_SPEED && vel + FLIP_IMPULSE < MAX_SPEED;
		}

		// Aerial mechanics (jump section of consts.rs)
		constexpr float GRAVITY = 650;
		constexpr float JUMP_IMMEDIATE_VEL = 291.667f;  // 875/3 instant kick on jump and double jump
		constexpr float JUMP_SUSTAIN_ACCEL = 1458.333f; // 4375/3 while jump is held
		constexpr int JUMP_SUSTAIN_TICKS = 20;          // hold ~0.167s of the max 24
		constexpr int AERIAL_JUMP_DELAY_TICKS = 10;     // ground run after facing before jumping
		constexpr float DOUBLE_JUMP_MIN_HEIGHT = 200;   // take the second jump if still this far below
		// The airborne nose chases the line to the target with angular momentum: pitch
		// input is dead while the suspension keeps contact (~0.25s after jumping), then
		// a saturated P-controller pitches at up to MAX_ANG_SPEED with this angular
		// acceleration - the momentum overshoot matches real aerial control. All fitted
		// against rollouts (tests/time_to_pos_test.cpp).
		constexpr float PITCH_ALIGN_RATE = 5.5f;   // MAX_ANG_SPEED cap
		constexpr float PITCH_ALIGN_ACCEL = 9.1f;  // rad/s^2 while the input is saturated
		constexpr float PITCH_ALIGN_DAMP = 1.92f;  // air_control damping /s -> ~4.75 rad/s effective cap
		constexpr float PITCH_ALIGN_GAIN = 3.5f;   // saturates the input at ~16 deg of error
		constexpr float AERIAL_ORIENT_DELAY = 0.25f;
		constexpr float PITCH_BOOST_DOT = 0.85f;
		// Closest-approach credit for positions the aerial grazes without cleanly entering
		constexpr float AERIAL_GRAZE_PENALTY = 0.15f;

		constexpr float UNREACHABLE = 9999.f;
		constexpr float AERIAL_MAX_TIME = 6.f;          // give up aerials after this long
		                                                // (TimeToBall only samples to 5s)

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

		const float throttleTaper = THROTTLE_ACCEL - THROTTLE_ACCEL_AT_1400;

		float t = 0;
		float curVel = vel;
		float curBoost = (float)boost;
		float remaining = dist;
		float flipAirTime = 0;
		bool flipDecided = false;
		bool flipPlanned = false;

		// Can't stall (throttle accel > 0 at v = 0), bound just guards pathological inputs
		for (int tick = 0; tick < 60 * 120 && t < maxTime; tick++) {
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

			// Decide whether to dodge based on the speed when the car faces the target
			if (hasRotated && !flipDecided) {
				flipDecided = true;
				flipPlanned = ShouldFlip(curVel, curBoost);
			}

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
				curBoost -= BOOST_USED_PER_SEC * TICK_INTERVAL;
				if (curBoost < 0) curBoost = 0;
			}

			curVel += accel * TICK_INTERVAL;
			if (curVel < -MAX_SPEED)
				curVel = -MAX_SPEED; // driving away along the nose: total speed is capped too

			// Forward dodge kicks 500 uu/s (clamped at max speed) after the jump + air delay
			if (flipPlanned && t >= rotTime + FLIP_DELAY) {
				flipPlanned = false;
				if (curVel < MAX_SPEED) {
					curVel += FLIP_IMPULSE;
					flipAirTime = FLIP_AIR_TIME;
				}
			}

			if (curVel > MAX_SPEED)
				curVel = MAX_SPEED;

			if (flipAirTime > 0) {
				flipAirTime -= TICK_INTERVAL;
				if (flipAirTime <= 0)
					curVel *= FLIP_LANDING_KEEP_FACTOR; // landing scrape from the tumbling dodge
			}

			// Integrate and interpolate the tick the position is crossed
			float step = curVel * TICK_INTERVAL;
			if (step >= remaining)
				return t + TICK_INTERVAL * (remaining / step);
			remaining -= step;
			t += TICK_INTERVAL;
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
		// Clamp to the table bounds outside of it
		if (v <= curvatureData[0].velocity) return curvatureData[0].curvature;
		if (v >= curvatureData[5].velocity) return curvatureData[5].curvature;

		for (int i = 0; i < 5; i++) {
			if (v >= curvatureData[i].velocity && v <= curvatureData[i + 1].velocity) {
				float v1 = curvatureData[i].velocity, v2 = curvatureData[i + 1].velocity;
				float k1 = curvatureData[i].curvature, k2 = curvatureData[i + 1].curvature;
				return k1 + (k2 - k1) * ((v - v1) / (v2 - v1));
			}
		}
		return 0; // Should never reach here
	}

	inline float computeTurningRate(float v) {
		return v * interpolateCurvature(v);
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

	// Time (seconds) for the car to reach a 3D position, picking the faster of the
	// ground route (driving to its floor projection), the land-then-drive route for
	// airborne cars (ballistic fall, then ground drive), and an aerial route (drive,
	// jump, pitch up, boost along the line to it). Positions within `reachRadius`
	// count as reached (use ~150 for ball touches: ball radius + car nose).
	// Stops early (returning a time >= maxTime) when it can't arrive before maxTime
	inline float timeToPos3D(const EstimateCar& car, RocketSim::Vec target, float reachRadius, float maxTime = FLT_MAX) {
		using namespace DriveEstimator;
		using RocketSim::Vec;

		Vec toTarget = target - car.pos;
		float height = toTarget.z;
		float groundDist = toTarget.Length2D();

		// Already within reach of the target: touching right now
		if (toTarget.Length() <= reachRadius)
			return 0;

		const float DT = TICK_INTERVAL;

		// ---------------- Ground route ----------------
		// Only valid while the position is low enough to touch without leaving the ground
		float groundT = UNREACHABLE;
		if (!car.airborne && height <= reachRadius + 60)
			groundT = groundDriveTime(car.pos, car.vel, car.forward, target, reachRadius, car.boost, maxTime);

		// ---------------- Land-then-drive route (airborne cars) ----------------
		// A falling car has no wheel force, so the descent is ballistic; after touching
		// down (yaw roughly preserved through the fall) it drives the rest. Covers low
		// targets the aerial route never cleanly reaches. Mid-air touches along the
		// fall are left to the aerial simulation below, which chases in-air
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
		// 1-D-ish simulation in the vertical plane toward the target: (xy = horizontal
		// distance remaining, z = height remaining), with the boost/throttle direction
		// recomputed toward the target every tick like a chasing aerial controller.
		float xy = groundDist, z = height;
		float vxy = 0, vz = 0;
		float boost = car.boost;
		float t = 0;
		int airTicks = 0;
		int jumpHold = 0;
		bool airborne = car.airborne;
		bool canDoubleJump = car.canDoubleJump;

		// Initial velocity split toward the target's plane
		{
			Vec flatDir = toTarget.To2D();
			float flatLen = flatDir.Length2D();
			if (flatLen > 1) {
				flatDir /= flatLen;
				vxy = car.vel.Dot(flatDir);
			} else {
				vxy = 0; // directly overhead: no horizontal progress possible
			}
			vz = car.vel.z;
		}

		// The ground run doubles as the yaw-facing period: extend it to cover the turn
		// arc when the car doesn't face the target yet, so an off-facing car doesn't
		// jump (and start boosting along the line) while still pointed away
		float jumpDelayT = (float)AERIAL_JUMP_DELAY_TICKS * DT;
		{
			Vec yawDir = toTarget.To2D();
			float yawFlatLen = yawDir.Length2D();
			if (yawFlatLen > 1) {
				yawDir /= yawFlatLen;
				Vec fwdFlat = car.forward.To2D();
				if (fwdFlat.Length2D() > FLT_EPSILON) {
					float cosYaw = fwdFlat.Normalized().Dot(yawDir);
					float yawAng = std::abs(std::acos(std::clamp(cosYaw, -1.f, 1.f)));
					float yawArc = yawAng / interpolateCurvature(car.vel.Length2D());
					// The run boosts while turning (matches the ground phase below)
					float yawT = timeToPos(yawArc, car.vel.Length2D(), 0.f, boost > 0 ? (int)car.boost : 0);
					jumpDelayT = RS_MAX(jumpDelayT, yawT);
				}
			}
		}

		// Cars already in the air start with their current vz and no first jump
		float noseElev = 0;         // nose elevation vs horizontal; unknown pitch assumed flat
		float noseX = 1, noseZ = 0; // nose direction in the target plane (kept in sync with noseElev)
		float pitchOmega = 0;       // pitch chase angular velocity (carries momentum, overshoots)
		float minL3 = FLT_MAX;
		float tAtMin = 0.f;
		if (airborne)
			airTicks = 1;

		// Optimistic reachability gate: instant alignment, full boost along the line,
		// no gravity, capped at max speed. If even that can't cover the distance in the
		// aerial horizon, no real trajectory can either - reject without simulating.
		{
			float l3Start = std::sqrt(xy * xy + z * z);
			float v0 = (l3Start > 1) ? (vxy * xy + vz * z) / l3Start : 0;
			// Jump + double jump + sustain are free velocity the boost budget doesn't cover
			float jumpAllowance = 2.f * JUMP_IMMEDIATE_VEL + JUMP_SUSTAIN_ACCEL * (JUMP_SUSTAIN_TICKS * TICK_INTERVAL);
			if (v0 < 0) v0 = 0;
			float tau = boost / BOOST_USED_PER_SEC;
			if (tau > AERIAL_MAX_TIME) tau = AERIAL_MAX_TIME;
			float vEnd = std::min(MAX_SPEED, v0 + jumpAllowance + BOOST_ACCEL * tau);
			// Ramp up to vEnd while boosting, then coast at vEnd (no gravity/throttle)
			float cover = (v0 + vEnd) * 0.5f * tau + vEnd * (AERIAL_MAX_TIME - tau);
			if (l3Start - reachRadius > cover)
				return landDriveT; // aerial hopeless; the land-then-drive route may still make it
		}

		float prevL3 = std::sqrt(xy * xy + z * z);
		float l3dir = prevL3 + FLT_EPSILON;
		float dirX = xy / l3dir, dirZ = z / l3dir;
		float elevToTarget = std::atan2(dirZ, dirX);
		float cutoffSpeed = std::sqrt(2.f * GRAVITY * l3dir);
		// t < landDriveT: past that horizon the land-then-drive route already wins the
		// min() at every exit, so further aerial ticks cannot change the result
		for (int tick = 0; tick < 720 && t < AERIAL_MAX_TIME && t < maxTime && t < landDriveT; tick++) {
			if (prevL3 < minL3) { minL3 = prevL3; tAtMin = t; }
			if (prevL3 <= reachRadius)
				return t;

			if (!airborne) {
				// Ground phase: same engine rules as the ground estimator, boosting
				// right away (yaw facing is folded into the jump delay)
				float accel;
				if (vxy < 0) {
					accel = BRAKE_ACCEL;
				} else if (vxy < THROTTLE_TAPER_START) {
					accel = THROTTLE_ACCEL - (THROTTLE_ACCEL - THROTTLE_ACCEL_AT_1400) * vxy / THROTTLE_TAPER_START;
				} else if (vxy < DRIVE_MAX_SPEED) {
					accel = THROTTLE_ACCEL_AT_1400 * (DRIVE_MAX_SPEED - vxy) / (DRIVE_MAX_SPEED - THROTTLE_TAPER_START);
				} else {
					accel = 0;
				}
				if (boost > 0) {
					accel += BOOST_ACCEL;
					boost -= BOOST_USED_PER_SEC * DT;
					if (boost < 0) boost = 0;
				}
				vxy += accel * DT;
				if (vxy > MAX_SPEED) vxy = MAX_SPEED;

				xy -= vxy * DT;
				t += DT;

				if (t >= jumpDelayT) {
					// Jump (the ground run doubles as the yaw-facing period, extended for
					// off-facing cars by the turn arc above)
					airborne = true;
					jumpHold = JUMP_SUSTAIN_TICKS;
					vz += JUMP_IMMEDIATE_VEL;
					airTicks = 0;
				}
			} else {
				airTicks++;
				float airTime = airTicks * DT;

				// Jump sustain, then possibly the second jump while still far below the target
				if (jumpHold > 0) {
					vz += JUMP_SUSTAIN_ACCEL * DT;
					jumpHold--;
					if (jumpHold == 0 && canDoubleJump && z > DOUBLE_JUMP_MIN_HEIGHT) {
						vz += JUMP_IMMEDIATE_VEL;
						canDoubleJump = false;
					}
				}

				vz -= GRAVITY * DT;

				// The nose chases the line to the target with angular momentum (pitch
				// input is dead while the suspension still has contact). The line
				// direction is refreshed every 4 ticks; the nose rotates incrementally.
				if ((airTicks & 3) == 1) {
					l3dir = std::sqrt(xy * xy + z * z) + FLT_EPSILON;
					dirX = xy / l3dir;
					dirZ = z / l3dir;
					elevToTarget = std::atan2(dirZ, dirX);
					cutoffSpeed = std::sqrt(2.f * GRAVITY * l3dir);
				}
				if (airTime > AERIAL_ORIENT_DELAY) {
					float err = elevToTarget - noseElev;
					float input = std::clamp(err * PITCH_ALIGN_GAIN, -1.f, 1.f);
					pitchOmega += (input * PITCH_ALIGN_ACCEL - PITCH_ALIGN_DAMP * pitchOmega) * DT;
					pitchOmega = std::clamp(pitchOmega, -PITCH_ALIGN_RATE, PITCH_ALIGN_RATE);
				}
				noseElev += pitchOmega * DT; // exact integration for the chase error
				{
					float ang = pitchOmega * DT;
					float c = 1.f - 0.5f * ang * ang;  // small-angle rotation, renormalized below
					float s = ang;
					float nx = noseX * c - noseZ * s;
					float nz = noseX * s + noseZ * c;
					noseX = nx;
					noseZ = nz;
					if ((airTicks & 15) == 0) {
						float inv = 1.f / (std::sqrt(noseX * noseX + noseZ * noseZ) + FLT_EPSILON);
						noseX *= inv;
						noseZ *= inv;
					}
				}

				// Boost/throttle push along the nose; boost once aligned and not so fast
				// that coasting alone overshoots the target (approach control)
				float vAlong = (vxy * xy + vz * z) / l3dir;
				bool boostTick = (dirX * noseX + dirZ * noseZ) > PITCH_BOOST_DOT && noseZ > 0 && boost > 0
					&& vAlong < cutoffSpeed;
				float align = boostTick ? BOOST_ACCEL : AIR_THROTTLE_ACCEL;
				if (boostTick) {
					boost -= BOOST_USED_PER_SEC * DT;
					if (boost < 0) boost = 0;
				}
				vxy += align * noseX * DT;
				vz += align * noseZ * DT;

				// Global speed cap
				float speed = std::sqrt(vxy * vxy + vz * vz);
				if (speed > MAX_SPEED) {
					float scale = MAX_SPEED / speed;
					vxy *= scale;
					vz *= scale;
				}

				xy -= vxy * DT;
				z -= vz * DT;
				t += DT;
			}

			float l3 = std::sqrt(xy * xy + z * z);
			if (aerialTrace && tick % 12 == 0)
				printf("    model t=%5.3f xy=%7.1f z=%7.1f vxy=%7.0f vz=%6.0f L3=%7.1f\n", t, xy, z, vxy, vz, l3);
			// Interpolate the tick we first come within the reach radius
			if (l3 <= reachRadius && prevL3 > reachRadius && l3 < prevL3) {
				float frac = (prevL3 - reachRadius) / (prevL3 - l3);
				return std::min(t - DT + DT * frac, landDriveT);
			}
			if (l3 < minL3) {
				minL3 = l3;
				tAtMin = t;
			}
			prevL3 = l3;

			// Physically hopeless: out of boost while falling short of the target, or
			// drifting away from the closest approach for over a second
			if (boost <= 0 && ((z > reachRadius * 2 && vz < 0) || t - tAtMin > 1.f))
				break;
		}

		// A near-graze means the position is on the edge of reachability: count it as
		// reached at closest approach plus a small correction penalty, instead of
		// claiming it unreachable (validated against rollouts, see the test)
		if (minL3 <= reachRadius * 2)
			return std::min(tAtMin + AERIAL_GRAZE_PENALTY, landDriveT);

		// Aerial never arrived: fall back to the land-then-drive route if it was valid
		return landDriveT;
	}

	// Optimistic ground progress (uu) toward a target by time t: the closed-form
	// continuous solution of timeToPos's drive ODE with instant facing and boost from
	// tick 0. The tick-simulated car can never beat it (Euler overshoots the concave
	// velocity ramp, and the real car also waits rotTime before boosting), so scans
	// can prune safely: if even this cover can't reach the gap by t, nothing real can
	inline float groundCoverProgress(float v0, float boost, float t) {
		using namespace DriveEstimator;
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
			if (tBrake >= tLeft)
				return progress - v * tLeft - 0.5f * aBrake * tLeft * tLeft;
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
		return progress;
	}

	// Arrival-time lower bound for TimeToBall-style scans: the earliest time the car
	// could possibly get within reachRadius of `target`, optimistic on every axis
	// (instant facing, boost from tick 0, no gravity, max speed cap). horizonT is a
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
			// Inverts timeToPos3D's optimistic aerial model (instant alignment, boost
			// straight along the line, no gravity) into an arrival-time lower bound:
			// the real aerial route can't beat it. Past the aerial horizon the model
			// can't cover the gap at all, matching the gate inside timeToPos3D
			float xy = toBall.Length2D(), z = toBall.z;
			float l3 = std::sqrt(xy * xy + z * z);
			float vxy = 0, vz = car.vel.z;
			if (xy > 1)
				vxy = Vec(toBall.x / xy, toBall.y / xy, 0).Dot(car.vel);
			float v0 = l3 > 1 ? RS_MAX((vxy * xy + vz * z) / l3, 0.f) : 0.f;
			float jumpAllowance = 2.f * JUMP_IMMEDIATE_VEL + JUMP_SUSTAIN_ACCEL * JUMP_SUSTAIN_TICKS / 120.f;
			float tau = RS_MIN(car.boost / BOOST_USED_PER_SEC, AERIAL_MAX_TIME);
			float vEnd = RS_MIN(MAX_SPEED, v0 + jumpAllowance + BOOST_ACCEL * tau);

			float target3 = l3 - reachRadius;
			float coverTau = (v0 + vEnd) * 0.5f * tau; // Covered by the time boost runs out
			if (target3 <= 0)
				bound = 0.f;
			else if (target3 > coverTau + vEnd * (AERIAL_MAX_TIME - tau))
				bound = 9999.f;
			else if (target3 <= coverTau) {
				// Still in the boost ramp: cover(t) = (v0 + vStart + BA*t)/2 * t
				float b = v0 + jumpAllowance * 0.5f;
				bound = (-b + std::sqrt(b * b + BOOST_ACCEL * target3)) / BOOST_ACCEL;
			} else {
				// Boost is out, constant vEnd for the rest of the horizon
				bound = tau + (target3 - coverTau) / vEnd;
			}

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
	template <class Pred>
	inline float timeToBallScan(const EstimateCar& car, Pred& pred, const int* sampleTicks, int numSamples, float cap, float reach = 150.f) {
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
