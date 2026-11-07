#pragma once

// Driving/aerial time estimators used by rewards (PossessionReward's TimeToBall).
// Simulate RocketSim's physics tick-by-tick at 120 Hz, so their predictions closely
// match actual Arena rollouts. tests/time_to_pos_test.cpp validates both against
// several hundred real rollouts (ground driving + scripted straight aerials).

#include "../rocketsim/MathTypes.h"

namespace RLGC {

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

		// Whether a forward dodge at this speed gains more than the airborne phase costs
		inline bool ShouldFlip(float vel) {
			return vel >= FLIP_MIN_SPEED && vel + FLIP_IMPULSE < MAX_SPEED;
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
	// Stops early (returning a time >= maxTime) when it can't arrive before maxTime
	inline float timeToPos(float dist, float vel, float rotTime, int boost, float maxTime = FLT_MAX) {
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

			// Decide whether to dodge based on the speed when the car faces the target
			if (hasRotated && !flipDecided) {
				flipDecided = true;
				flipPlanned = ShouldFlip(curVel);
			}

			// Engine force for this tick (none from the wheels while flipping in air)
			float accel;
			if (flipAirTime > 0) {
				accel = AIR_THROTTLE_ACCEL;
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

	// Time (seconds) for the car to reach a 3D position, picking the faster of the
	// ground route (driving to its floor projection) and an aerial route (drive, jump,
	// pitch up, boost along the line to it). Positions within `reachRadius` count as
	// reached (use ~150 for ball touches: ball radius + car nose).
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

		const float INV_L3 = 1.f / (toTarget.Length() + FLT_EPSILON);
		const float DT = TICK_INTERVAL;

		// ---------------- Ground route ----------------
		// Only valid while the position is low enough to touch without leaving the ground
		float groundT = UNREACHABLE;
		if (!car.airborne && height <= reachRadius + 60) {
			Vec flatDir = toTarget.To2D();
			float flatLen = flatDir.Length2D();
			float vel = 0, rotTime = 0;
			if (flatLen > 1) {
				flatDir /= flatLen;
				vel = car.vel.Dot(flatDir);
				// Time to yaw-face the target at the current speed's turn rate
				float fwdFlatLen = car.forward.To2D().Length2D();
				if (fwdFlatLen > FLT_EPSILON) {
					float cosAng = car.forward.To2D().Normalized().Dot(flatDir);
					float ang = std::abs(std::acos(std::clamp(cosAng, -1.f, 1.f)));
					rotTime = ang / (computeTurningRate(car.vel.Length()) + FLT_EPSILON);
				} else {
					rotTime = 1.5f; // pointing straight up/down: assume a slow turnaround
				}
			}
			// The car only needs to get within reachRadius of the target (nose contact
			// with the ball), not drive its center all the way to the target position
			groundT = timeToPos(RS_MAX(groundDist - reachRadius, 0.f), vel, rotTime, (int)car.boost, maxTime);
		}

		// Ground route wins whenever the target is touchable without leaving the ground:
		// a dodge off the ground model already covers it and jumping can't beat driving
		// there. This keeps rolling-ball estimates on the cheap path.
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
				return UNREACHABLE;
		}

		float prevL3 = std::sqrt(xy * xy + z * z);
		float l3dir = prevL3 + FLT_EPSILON;
		float dirX = xy / l3dir, dirZ = z / l3dir;
		float elevToTarget = std::atan2(dirZ, dirX);
		float cutoffSpeed = std::sqrt(2.f * GRAVITY * l3dir);
		for (int tick = 0; tick < 720 && t < AERIAL_MAX_TIME && t < maxTime; tick++) {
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

				if (t >= (float)AERIAL_JUMP_DELAY_TICKS * DT) {
					// Jump (the ground run doubles as the yaw-facing period)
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
				return std::min(t - DT + DT * frac, groundT);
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
			return std::min(tAtMin + AERIAL_GRAZE_PENALTY, groundT);

		// Aerial never arrived: fall back to the ground route if it was valid
		return groundT;
	}
}
