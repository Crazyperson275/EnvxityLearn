#pragma once

// 1-D driving time estimator used by rewards (PossessionReward's TimeToBall).
// Simulates RocketSim's grounded driving physics tick-by-tick at 120 Hz, so its
// predictions closely match actual Arena rollouts. tests/time_to_pos_test.cpp
// validates it against several hundred real rollouts.

namespace RLGC {

	// Matches RocketSim soccar defaults, see RocketSim/src/sim/consts.rs
	namespace DriveEstimator {
		constexpr float TICK_INTERVAL = 1 / 120.f;

		// Engine force follows DRIVE_SPEED_TORQUE_FACTOR ([(0, 1), (1400, 0.1), (1410, 0)]):
		// 1600 uu/s^2 at standstill, tapering linearly to 160 at 1400 uu/s and 0 at 1410 uu/s
		constexpr float THROTTLE_ACCEL = 1600;
		constexpr float THROTTLE_ACCEL_AT_1400 = 160;
		constexpr float THROTTLE_TAPER_START = 1400;
		constexpr float DRIVE_MAX_SPEED = 1410;

		constexpr float BRAKE_ACCEL = 3500;          // throttle opposing the motion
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
		// A dodge trades its +500 kick for a long, bouncy airborne phase with no wheel engine
		// force (measured ~1.8s vs 0.65s of clean flip time). Only worth it past the drive
		// speed cap, where throttling contributes nothing anyway - and only while the kick
		// actually adds speed (a dodge at 2000+ mostly clamps against MAX_SPEED, and the
		// landing scrape then loses more than it gained). Validated per-case against
		// rollouts, see tests/time_to_pos_test.cpp.
		constexpr float FLIP_MIN_SPEED = DRIVE_MAX_SPEED;

		// Whether a forward dodge at this speed gains more than the airborne phase costs
		inline bool ShouldFlip(float vel) {
			return vel >= FLIP_MIN_SPEED && vel + FLIP_IMPULSE < MAX_SPEED;
		}
	}

	// Time (seconds) for a grounded car to reach a position `dist` uu away.
	//   vel     = current speed toward it (uu/s, negative = moving away)
	//   rotTime = seconds until the car faces it (boost/flip wait for it, throttle doesn't)
	//   boost   = current boost amount (0-100)
	inline float timeToPos(float dist, float vel, float rotTime, int boost) {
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
		for (int tick = 0; tick < 60 * 120; tick++) {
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
}
